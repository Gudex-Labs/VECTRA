"""Causal VECTRA model. Inference owns no learned or per-dialogue mutable state."""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
from threading import RLock
from typing import Any

import numpy as np

from .accounting import record
from .backend import resolve_backend
from .config import VectraConfig
from .language.head import propose_output_update
from .language.sampling import _options, sample
from .language.tokenizer import BOS, EOS, PAD, ByteTokenizer
from .learning.codes import Codebook, SemanticUpdate
from .learning.local_credit import LocalRule
from .memory.apmu import _write
from .memory.protection import update_bank
from .network.block import Work, block_forward
from .network.group import Group, initialize_group
from .network.topology import Topology
from .numerics import clipnorm, floats, freeze, normalize
from .state import ModelState


@dataclass(frozen=True)
class StepTrace:
    owner: object
    version: int
    batch_size: int
    rows: Any
    tokens: Any
    embedding: Any
    layer_inputs: tuple
    blocks: tuple
    context: Any
    final: Any
    logits: Any
    work: dict


@dataclass(frozen=True)
class ModelUpdate:
    owner: object
    version: int
    parameters: tuple
    topology_statistics: tuple
    semantic: SemanticUpdate | None


class VectraModel:
    """Grouped recurrent language model with explicit state and manual update interfaces."""

    @classmethod
    def initialize(cls, config: VectraConfig, seed: int | None = None, backend: str = "numpy",
                   device: str = "cpu") -> "VectraModel":
        if not isinstance(config, VectraConfig):
            raise ValueError("Expected VectraConfig")
        config = (config if seed is None else replace(config, seed=seed)).validate()
        config.preflight(config.batch_size, device=device)
        return cls(config, resolve_backend(backend, device, config.dtype))

    def __init__(self, config, backend):
        self._config = config.validate()
        config.preflight(config.batch_size, device=backend.device)
        self.backend = backend
        self._lock = RLock()
        self._version = 0
        self._checkpoint_status = "initialized_untrained"
        self._topology = Topology(config)
        rng = np.random.default_rng(config.seed)
        dtype = np.dtype(config.dtype)
        with backend.guard():
            self._embedding = backend.array(rng.normal(scale=1/np.sqrt(config.width),
                size=(config.vocab_size, config.width)).astype(dtype))
            self._groups = tuple(tuple(initialize_group(config.d, len(neighbors), config.code_size, rng, backend)
                                for neighbors in layer) for layer in self._topology.neighbors)
            self._head = backend.array(rng.normal(scale=1/np.sqrt(config.width),
                size=(config.width, config.vocab_size)).astype(dtype))
            self._head_bias = backend.zeros((config.vocab_size,))
        self.codebook = Codebook(config, rng)
        self.local_rule = LocalRule(config.local_rule)

    @property
    def config(self):
        return self._config

    @property
    def neighbors(self):
        return self._topology.neighbors

    @property
    def version(self):
        return self._version

    @property
    def checkpoint_status(self):
        return self._checkpoint_status

    @property
    def topology_events(self):
        return self._topology.events

    def _state_shapes(self, batch):
        c, m = self.config, self.config.memory
        shapes = {"hidden": (batch, c.layers, c.width)}
        if c.usage_balance:
            shapes["routing_usage"] = (batch, c.layers, c.groups)
        if m.enabled:
            shapes["memory"] = (batch, m.value_size, m.key_size)
        if m.protection:
            shapes["protection"] = (batch, m.key_size, m.slots)
            shapes["protection_usage"] = (batch, m.slots)
        return shapes

    def initial_state(self, batch_size: int | None = None) -> ModelState:
        """Allocate separately owned zero state (routing usage starts at k/G)."""
        c, b = self.config, self.backend
        batch_size = c.batch_size if batch_size is None else batch_size
        c.preflight(batch_size, device=b.device)
        tensors = {name: b.zeros(shape) for name, shape in self._state_shapes(batch_size).items()}
        ratio = c.active_groups/c.groups
        if c.usage_balance:
            tensors["routing_usage"][:] = ratio
        return ModelState(b, *(tensors.get(name) for name in (
            "hidden", "routing_usage", "memory", "protection", "protection_usage")), ratio)

    def _check_state(self, state, batch):
        c, b = self.config, self.backend
        if (not isinstance(state, ModelState) or state.backend.name != b.name
                or state.backend.device != b.device or state.backend.dtype != b.dtype
                or state.initial_usage != c.active_groups/c.groups):
            raise ValueError("Incompatible state backend, dtype, device or routing configuration")
        arrays = state.arrays()
        shapes = self._state_shapes(batch)
        if arrays.keys() != shapes.keys():
            raise ValueError("Incompatible state components")
        for name, shape in shapes.items():
            value = arrays[name]
            if not b.owns(value) or tuple(value.shape) != shape or value.dtype != b.dtype or not b.finite(value):
                raise ValueError(f"Invalid state tensor: {name}")
        if state.routing_usage is not None:
            usage = state.routing_usage
            if bool(((usage < 0) | (usage > 1)).any()):
                raise ValueError("Invalid routing usage")
        if state.protection is not None:
            from .numerics import stable_norm
            columns = (state.protection.transpose(0, 2, 1) if b.name == "numpy"
                       else state.protection.transpose(1, 2))
            norms = stable_norm(columns, b)
            usage = state.protection_usage
            tolerance = 8*b.xp.finfo(b.dtype).eps
            absent = norms == 0
            if (bool((usage < 0).any()) or bool((absent & (usage != 0)).any())
                    or bool((~absent & (b.xp.abs(norms-1) > tolerance)).any())):
                raise ValueError("Invalid protection bank")

    def _tokens(self, values, ndim, *, all_logits=False, trace=False, extra_bytes=0):
        c, b = self.config, self.backend
        if b.owns(values):
            array = values
        else:
            array = np.asarray(values)
        if array.ndim != ndim:
            raise ValueError(f"Expected token array with {ndim} dimensions")
        batch = len(array)
        steps = array.shape[1] if ndim == 2 else 1
        c.preflight(batch, steps, all_logits, trace, b.device, extra_bytes=extra_bytes)
        if all(array.shape):
            name = str(array.dtype).split(".")[-1]
            # Torch's eager integer kernels do not support all unsigned widths.
            if name not in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
                raise ValueError("Token IDs must be integers")
            if (isinstance(array, np.ndarray)
                    and ((array < 0).any() or (array >= c.vocab_size).any())):
                raise ValueError("Token IDs out of range")
        array = b.array(array, b.int64)
        if bool(((array < 0) | (array >= c.vocab_size)).any()):
            raise ValueError("Token IDs out of range")
        return array

    def _mask(self, mask, tokens):
        b = self.backend
        valid = tokens != PAD
        if mask is None:
            return valid
        mask = b.array(mask)
        if tuple(mask.shape) != tuple(tokens.shape) or mask.dtype != b.boolean:
            raise ValueError("Valid mask must be boolean with the same shape as tokens")
        return mask & valid

    def _fixed(self, fixed_route):
        if fixed_route is None:
            return None
        values = tuple(fixed_route)
        if (len(values) != self.config.active_groups or len(set(values)) != len(values)
                or any(type(value) is not int or not 0 <= value < self.config.groups for value in values)):
            raise ValueError("Fixed route must contain k distinct valid group indices")
        return tuple(sorted(values))

    def _step(self, tokens, state, valid, trace=False, fixed=None, *, on_layer=None):
        c, b, m = self.config, self.backend, self.config.memory
        rows = b.indices(valid)
        logits = b.zeros((len(tokens), c.vocab_size))
        work = Work() if trace else None
        if not len(rows):
            if not trace:
                return logits, None
            empty = b.zeros((0, c.width))
            return logits, StepTrace(self, self.version, len(tokens), rows, tokens[rows], empty,
                                     (), (), empty, empty, logits[rows], asdict(work))
        x = self._embedding[tokens[rows]]
        embedding = x
        layer_inputs, traces = [], []
        for index, (groups, neighbors) in enumerate(zip(self._groups, self.neighbors)):
            layer_input = x if on_layer is not None else None
            if trace and on_layer is None:
                layer_inputs.append(x)
            usage = None if state.routing_usage is None else state.routing_usage[rows, index]
            x, hidden, usage, layer_trace = block_forward(
                x, state.hidden[rows, index], usage, groups, neighbors, c, b, fixed, trace, work)
            state.hidden[rows, index] = hidden
            if usage is not None:
                state.routing_usage[rows, index] = usage
            if on_layer is not None:
                on_layer(index, layer_input, layer_trace)
                del layer_trace, layer_input
            elif trace:
                traces.append(layer_trace)
        context = x
        if m.enabled:
            stop = m.key_size + m.value_size
            matrix = state.memory[rows]
            query = normalize(context[:, :m.key_size], b)
            recalled = (matrix @ query[..., None])[..., 0]
            if not b.finite(recalled):
                raise ValueError("Non-finite memory read")
            x = b.clone(context)
            x[:, m.key_size:stop] += m.gain*clipnorm(recalled, 2., b)
        result = x @ self._head + self._head_bias
        if not b.finite(result):
            raise ValueError("Non-finite output logits")
        logits[rows] = result
        if m.enabled:
            values = b.xp.tanh(context[:, m.key_size:stop])
            anchors = strength = None
            if m.protection:
                anchors = state.protection[rows]
                usage = state.protection_usage[rows]
                strength = m.strength*b.array((anchors != 0).any(axis=1), b.dtype)
            state.memory[rows] = _write(matrix, query, values, anchors, strength, m.beta, m.tau,
                                        m.gain_max, 0., m.mode, b)
            if m.protection:
                new_anchors, new_usage = update_bank(anchors, usage, query, b)
                state.protection[rows] = new_anchors
                state.protection_usage[rows] = new_usage
        if trace:
            work.logical_matmul_flops += 2*len(rows)*c.width*c.vocab_size
            return logits, StepTrace(self, self.version, len(tokens), rows, tokens[rows], embedding,
                                     tuple(layer_inputs), tuple(traces), context, x, result, asdict(work))
        return logits, None

    def forward_step(self, token_ids: Any, state: ModelState, valid_mask: Any = None,
                     return_trace: bool = False, *, fixed_route: tuple[int, ...] | None = None
                     ) -> tuple[Any, ModelState, StepTrace | None]:
        """Evaluate [B] token IDs, returning ([B,V] logits, new state, optional trace)."""
        if type(return_trace) is not bool:
            raise ValueError("return_trace must be boolean")
        b = self.backend
        with self._lock, b.guard():
            tokens = self._tokens(token_ids, 1, trace=return_trace)
            self._check_state(state, len(tokens))
            owned = state.clone()
            logits, trace = self._step(tokens, owned, self._mask(valid_mask, tokens),
                                       return_trace, self._fixed(fixed_route))
            return logits, owned, trace

    def forward_sequence(self, tokens: Any, state: ModelState, valid_mask: Any = None,
                         return_all_logits: bool = False, *, chunk_size: int | None = None,
                         fixed_route: tuple[int, ...] | None = None) -> tuple[Any, ModelState]:
        """Evaluate [B,T]. Return last physical step [B,V] or explicitly request [B,T,V]."""
        if type(return_all_logits) is not bool:
            raise ValueError("return_all_logits must be boolean")
        chunk_size = self.config.context_chunk if chunk_size is None else chunk_size
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("Chunk size must be a positive integer")
        b, c = self.backend, self.config
        with self._lock, b.guard():
            array = self._tokens(tokens, 2, all_logits=return_all_logits)
            self._check_state(state, len(array))
            mask, fixed = self._mask(valid_mask, array), self._fixed(fixed_route)
            owned = state.clone()
            batch, length = array.shape
            values = b.zeros((batch, length, c.vocab_size)) if return_all_logits else None
            last = b.zeros((batch, c.vocab_size))
            if not batch or not length:
                return (last if values is None else values), owned
            for start in range(0, length, chunk_size):
                for step in range(start, min(start+chunk_size, length)):
                    last, _ = self._step(array[:, step], owned, mask[:, step], fixed=fixed)
                    if values is not None:
                        values[:, step] = last
            return (last if values is None else values), owned

    def extract_features(self, tokens, state, valid_mask=None):
        """Extract pre-memory context for one step, with zeros for invalid rows."""
        with self._lock, self.backend.guard():
            _, next_state, trace = self.forward_step(tokens, state, valid_mask, return_trace=True)
            features = self.backend.zeros((trace.batch_size, self.config.width))
            features[trace.rows] = trace.context
            return features, next_state

    def generate(self, prompt_ids: Any, *, state: ModelState | None = None, max_new_tokens: int = 32,
                 temperature: float = 1., top_k: int = 0, top_p: float = 1.,
                 sampling_seed: int = 43) -> tuple[list[int], ModelState]:
        """Read-only generation. Returns (new IDs including any EOS, final state)."""
        c, b = self.config, self.backend
        if type(max_new_tokens) is not int or not 0 <= max_new_tokens <= 256:
            raise ValueError("Generation is limited to 256 new tokens")
        _options(temperature, top_k, top_p, c.vocab_size)
        if type(sampling_seed) is not int or not 0 <= sampling_seed < 2**64:
            raise ValueError("Invalid sampling seed")
        rng = np.random.default_rng(sampling_seed)
        with self._lock, b.guard():
            raw = prompt_ids if b.owns(prompt_ids) else np.asarray(prompt_ids)
            if raw.ndim != 1:
                raise ValueError("Generation prompt must be a single sequence")
            ids = self._tokens(raw[None, :], 2)
            if not ids.shape[1]:
                ids = b.array([[BOS]], b.int64)
            if bool((ids == PAD).any()):
                raise ValueError("Generation prompt cannot contain PAD")
            state = self.initial_state(1) if state is None else state
            logits, owned = self.forward_sequence(ids, state)
            valid = b.full((1,), True, b.boolean)
            generated = []
            for _ in range(max_new_tokens):
                token = sample(logits[0], rng, temperature, top_k, top_p, b)
                generated.append(token)
                logits, _ = self._step(b.array([token], b.int64), owned, valid)
                if token == EOS:
                    break
            return generated, owned

    def _named_arrays(self):
        arrays = {
            "embedding": ("trainable", self._embedding),
            "head.weight": ("trainable", self._head),
            "head.bias": ("trainable", self._head_bias),
        }
        for layer, groups in enumerate(self._groups):
            for j, group in enumerate(groups):
                prefix = f"group.{layer}.{j}."
                for attr in ("weight", "bias", "decoder", "decoder_bias"):
                    arrays[prefix + attr] = ("feedback" if attr.startswith("decoder") else "trainable",
                                              getattr(group, attr))
        return arrays

    def parameter_arrays(self, names=None):
        """Copy selected model arrays to NumPy for explicit offline inspection."""
        with self._lock:
            arrays = self._named_arrays()
            names = tuple(arrays) if names is None else tuple(names)
            total = sum(arrays[name][1].nbytes for name in names)
            self.config.preflight(self.config.batch_size, device=self.backend.device, extra_bytes=2*total)
            return {name: self.backend.to_numpy(arrays[name][1]).copy() for name in names}

    def parameter_inventory(self):
        with self._lock, self.codebook._lock:
            result = [record(name, category, array, self.backend.device)
                      for name, (category, array) in self._named_arrays().items()]
            for name, array in self.codebook._arrays().items():
                category = "semantic_state" if name in ("semantic", "counts") else "fixed"
                result.append(record(f"codebook.{name}", category, array, "cpu"))
            return result

    def state_inventory(self, state=None, *, batch_size=None):
        if state is not None:
            self._check_state(state, state.batch_size)
            return [record(name, "runtime_state", value, self.backend.device)
                    for name, value in state.arrays().items()]
        c = self.config
        batch_size = c.batch_size if batch_size is None else batch_size
        c.preflight(batch_size, device=self.backend.device)
        from math import prod
        return [dict(name=name, category="runtime_state", shape=shape, dtype=c.dtype,
                     device=self.backend.device, numel=prod(shape), bytes=prod(shape)*c.itemsize)
                for name, shape in self._state_shapes(batch_size).items()]

    def estimate_work(self, batch_size=None, *, tokens=1, return_all_logits=False,
                      trace=None):
        c = self.config
        batch = c.batch_size if batch_size is None else batch_size
        estimate = c.estimate(batch, tokens, return_all_logits, trace is not None)
        if trace is not None:
            if not isinstance(trace, StepTrace) or trace.owner is not self:
                raise ValueError("Foreign trace")
            estimate["step_executed"] = dict(trace.work)
        return estimate

    def _parameter_size(self):
        return sum(value.nbytes for _, value in self._named_arrays().values())

    def _snapshot_signature(self):
        contents = json.dumps({"config": self.config.to_dict(), "neighbors": self.neighbors},
                              sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(contents).hexdigest()

    def snapshot_weights(self, bank, name: str, names: tuple[str, ...]) -> None:
        """Snapshot an explicit subset and bind it to the current config and topology."""
        from .learning.continual import SnapshotBank
        with self._lock:
            arrays = self._named_arrays()
            if (not isinstance(bank, SnapshotBank) or not names or len(set(names)) != len(names)
                    or not set(names) <= arrays.keys()):
                raise ValueError("Select valid model parameter names and a SnapshotBank")
            if sum(arrays[key][1].nbytes for key in names) > bank.max_bytes:
                raise ValueError("Selected model parameters exceed snapshot budget")
            bank.put(name, self.parameter_arrays(names), self._snapshot_signature())

    def propose_snapshot_restore(self, bank, name: str) -> ModelUpdate:
        """Read a caller-created snapshot as a versioned model update proposal."""
        from .learning.continual import SnapshotBank
        with self._lock:
            if not isinstance(bank, SnapshotBank):
                raise ValueError("Expected SnapshotBank")
            signature, arrays = bank.get(name)
            expected = self._named_arrays()
            if signature != self._snapshot_signature() or arrays.keys() - expected.keys():
                raise ValueError("Snapshot does not match model configuration or topology")
            for key, array in arrays.items():
                floats(key, array, tuple(expected[key][1].shape), np.dtype(self.config.dtype))
            return ModelUpdate(self, self.version, tuple(arrays.items()), (), None)

    def _check_proposal_trace(self, trace):
        if not isinstance(trace, StepTrace) or trace.owner is not self or trace.version != self.version:
            raise ValueError("Foreign or stale forward trace")

    def propose_update(self, trace: StepTrace, targets, valid_mask=None, *, native=False) -> ModelUpdate:
        """Build an atomic one-step proposal from a trace; no execution through time or layers."""
        c, b = self.config, self.backend
        with self._lock, self.codebook._lock, b.guard():
            if native and b.name != "torch":
                raise ValueError("Native update requires Torch backend")
            self._check_proposal_trace(trace)
            size = self._parameter_size()
            native_extra = (c.estimate(trace.batch_size)["fixed_bytes"] + c.estimate(trace.batch_size)["semantic_bytes"]) if native else 0
            c.preflight(trace.batch_size, trace=True, device=b.device, extra_bytes=6*size+native_extra)
            target_ids = self._tokens(targets, 1)
            if len(target_ids) != trace.batch_size:
                raise ValueError("Expected one target per batch row")
            convert = (lambda value: value) if native else b.to_numpy
            valid = convert(self._mask(valid_mask, target_ids))
            rows = convert(trace.rows)
            selected = valid[rows]
            if not selected.any():
                return ModelUpdate(self, self.version, (), (), None)
            pending = self._make_accumulator(native, rows, selected, convert(target_ids)[rows], trace.embedding)
            for layer, layer_trace in enumerate(trace.blocks):
                pending[0](layer, trace.layer_inputs[layer], layer_trace)
            return pending[1](convert(trace.tokens), trace.context, trace.final, trace.logits)

    def _make_accumulator(self, native, rows, selected, y, embedding):
        if native:
            from .learning.native import accumulator
            return accumulator(self, rows, selected, y, embedding)
        return self._local_accumulator(rows, selected, y, embedding)

    def _local_accumulator(self, rows, selected, y, embedding):
        """Collect candidate parameter values, not a history of layer activations."""
        c, b = self.config, self.backend
        codes = np.zeros((len(y), c.code_size), dtype=c.dtype)
        x0 = b.to_numpy(embedding)
        codes[selected] = self.codebook.encode_targets(y[selected], x0[selected])
        parameters, statistics = {}, {}
        credit_x = np.zeros((len(rows), c.groups, c.d), dtype=c.dtype)

        def collect(layer, layer_input, layer_trace):
            layer_x = b.to_numpy(layer_input).reshape(len(rows), c.groups, c.d)
            for j, observation in enumerate(layer_trace.groups):
                if observation is None:
                    continue
                observed = b.to_numpy(observation.rows)
                wanted = selected[observed]
                joined = observed[wanted]
                if not len(joined):
                    continue
                group = self._groups[layer][j]
                w, bias, decoder, decoder_bias = (b.to_numpy(getattr(group, attr)) for attr in (
                    "weight", "bias", "decoder", "decoder_bias"))
                from .learning.fused_candidate import enabled
                fused = b.name == "numpy" and c.dtype == "float32" and enabled("cpu")
                local = self.local_rule._deltas(b.to_numpy(observation.inputs)[wanted],
                    b.to_numpy(observation.activation)[wanted], codes[joined], decoder, decoder_bias,
                    weight_base=w if fused else None)
                prefix = f"group.{layer}.{j}."
                parameters.update({prefix+"weight": local.weight if fused else w+local.weight, prefix+"bias": bias+local.bias,
                    prefix+"decoder": decoder+local.decoder, prefix+"decoder_bias": decoder_bias+local.decoder_bias})
                if layer == 0:
                    for i, source in enumerate(self.neighbors[layer][j]):
                        credit_x[joined, source] += local.delta @ w[:, i*c.d:(i+1)*c.d]
                if not c.frozen_topology:
                    statistics[(layer, j)] = self._topology.observe(layer, j, layer_x[joined], local.delta, w)

        def finish(token_ids, context, final, logits):
            # Sum paths for a row, then average its credit with like-token observations.
            previous = b.to_numpy(self._embedding)
            embedding = previous.copy()
            numpy_backend = resolve_backend("numpy", "cpu", c.dtype)
            for token in np.unique(token_ids[selected]):
                same = selected & (token_ids == token)
                credit = credit_x[same].reshape(int(same.sum()), c.width).mean(axis=0)
                embedding[token] += 0.01*clipnorm(credit, 1., numpy_backend)
            output = propose_output_update(b.to_numpy(final)[selected],
                                           b.to_numpy(logits)[selected], y[selected])
            parameters["embedding"] = embedding
            parameters["head.weight"] = b.to_numpy(self._head) + output.weight
            parameters["head.bias"] = b.to_numpy(self._head_bias) + output.bias
            for name, value in parameters.items():
                floats(name, value, dtype=np.dtype(c.dtype))
            semantic = (self.codebook.propose_semantic_update(y[selected], b.to_numpy(context)[selected])
                        if c.code_mode in ("binary_context_ema", "adaptive_semantic") else None)
            return ModelUpdate(self, self.version, tuple((name, freeze(value)) for name, value in parameters.items()),
                               tuple(statistics.items()), semantic)

        return collect, finish

    def propose_streaming_step(self, token_ids, state, targets, valid_mask=None, *,
                               target_mask=None, fixed_route=None, native=False, compact=False):
        """Return logits, owned next state and atomic update without retaining layer traces.

        Targets are known to the update collector only; forward uses unchanged weights.
        No mutation of model or caller state occurs until explicit apply_update.
        Recurrent state is still O(B*L*W); candidate parameters are still staged.
        """
        c, b = self.config, self.backend
        with self._lock, self.codebook._lock, b.guard():
            if not c.allow_updates:
                raise ValueError("Model is read-only")
            if native and b.name != "torch":
                raise ValueError("Native update requires Torch backend")
            convert = (lambda value: value) if native else b.to_numpy
            tokens = self._tokens(token_ids, 1)
            self._check_state(state, len(tokens))
            target_ids = self._tokens(targets, 1)
            if len(target_ids) != len(tokens):
                raise ValueError("Expected one target per batch row")
            valid = self._mask(valid_mask, tokens)
            target_valid = convert(self._mask(target_mask, target_ids))
            rows = convert(b.indices(valid))
            selected = target_valid[rows]
            fixed = self._fixed(fixed_route)
            if type(compact) is not bool or (compact and (b.name != "numpy" or native)):
                raise ValueError("Compact training requires NumPy CPU")
            # Keep the full recurrent state and atomic candidate budget, but
            # reserve only one layer of training trace.
            estimate = c.estimate(len(tokens), trace=True)
            base = c.estimate(len(tokens), trace=False)
            one_layer = (estimate["transient_bytes"] - base["transient_bytes"]) // c.layers
            c.preflight(len(tokens), device=b.device,
                        extra_bytes=(self._compact_extra_bytes() if compact else 6*self._parameter_size())+one_layer + (base["fixed_bytes"]+base["semantic_bytes"] if native else 0))
            owned = state.clone()
            if not selected.any():
                logits, _ = self._step(tokens, owned, valid, fixed=fixed)
                return logits, owned, ModelUpdate(self, self.version, (), (), None)
            y = convert(target_ids)[rows]
            pending = self._make_accumulator(native, rows, selected, y, self._embedding[tokens[rows]])
            logits, last = self._step(tokens, owned, valid, trace=True, fixed=fixed, on_layer=pending[0])
            proposal = pending[1](convert(last.tokens), last.context, last.final, last.logits)
            return logits, owned, proposal

    def _assemble_parameters(self, values):
        groups = tuple(tuple(Group(*(values.get(f"group.{layer}.{j}.{attr}", getattr(group, attr))
                          for attr in ("weight", "bias", "decoder", "decoder_bias")))
                          for j, group in enumerate(current)) for layer, current in enumerate(self._groups))
        return (values.get("embedding", self._embedding), groups, values.get("head.weight", self._head),
                values.get("head.bias", self._head_bias))

    def _compact_extra_bytes(self):
        # Existing base guard already reserves resident parameters plus twice their
        # size for initialization staging. In NumPy streaming, retain old arrays,
        # one candidate set, one defensive commit copy, and permit one previous
        # candidate set still referenced by the caller. Reserve extra whole-array
        # scratch for local deltas, validation, and topology products. This is an
        # analytical bound for the supported single-step loop, not OS RSS.
        arrays = self._named_arrays()
        size = sum(a.nbytes for _, a in arrays.values())
        largest = max(a.nbytes for _, a in arrays.values())
        return 2*size + 4*largest

    def apply_update(self, proposal: ModelUpdate, *, compact=False) -> None:
        """Commit a current proposal atomically under the model lock."""
        c, b = self.config, self.backend
        with self._lock, self.codebook._lock, b.guard():
            if (not c.allow_updates or not isinstance(proposal, ModelUpdate)
                    or proposal.owner is not self or proposal.version != self.version):
                raise ValueError("Disabled, foreign or stale model update")
            if not proposal.parameters and not proposal.topology_statistics and proposal.semantic is None:
                return
            if type(compact) is not bool or (compact and b.name != "numpy"):
                raise ValueError("Compact training requires NumPy CPU")
            c.preflight(c.batch_size, device=b.device,
                        extra_bytes=self._compact_extra_bytes() if compact else 6*self._parameter_size())
            parameters = dict(proposal.parameters)
            expected = self._named_arrays()
            if len(parameters) != len(proposal.parameters) or parameters.keys() - expected.keys():
                raise ValueError("Unexpected or duplicate parameter names")
            candidates = dict(self._topology.statistics)
            candidates.update(proposal.topology_statistics)
            self._topology._validate_statistics(candidates)
            if proposal.semantic is not None:
                self.codebook._check_semantic_update(proposal.semantic)
            values = {}
            for name, value in parameters.items():
                if b.name == "torch" and b.xp.is_tensor(value):
                    if (not b.owns(value) or value.dtype != b.dtype or value.requires_grad
                            or tuple(value.shape) != tuple(expected[name][1].shape) or not b.finite(value)):
                        raise ValueError(f"Invalid native parameter: {name}")
                    values[name] = b.clone(value)
                else:
                    floats(name, value, tuple(expected[name][1].shape), np.dtype(c.dtype))
                    values[name] = b.array(value.copy())
            arrays = self._assemble_parameters(values)
            if proposal.semantic is not None:
                self.codebook.apply_semantic_update(proposal.semantic)
            if proposal.topology_statistics:
                self._topology.statistics = candidates
                self._topology.epoch += 1
            self._embedding, self._groups, self._head, self._head_bias = arrays
            self._version += 1
            self._checkpoint_status = "unknown_external"

    def propose_rewire(self, layer, group, action="swap"):
        with self._lock:
            return self._topology.propose_rewire(layer, group, action)

    def apply_rewire(self, plan):
        """Commit a validated structured change. All new blocks start at zero."""
        with self._lock, self.backend.guard():
            if not self.config.allow_updates:
                raise ValueError("Model is read-only")
            new = self._topology._validate_plan(plan)
            previous = self.neighbors[plan.layer][plan.group]
            group = self._groups[plan.layer][plan.group]
            d, b = self.config.d, self.backend
            positions = {source: idx for idx, source in enumerate(previous)}
            weight = b.zeros((d, d*(len(new)+1)))
            for target, source in enumerate(new):
                if source in positions:
                    prior = positions[source]
                    weight[:, target*d:(target+1)*d] = group.weight[:, prior*d:(prior+1)*d]
            weight[:, -d:] = group.weight[:, -d:]
            groups = self._assemble_parameters({f"group.{plan.layer}.{plan.group}.weight": weight})[1]
            self._topology.apply_rewire(plan)
            self._groups = groups
            self._version += 1
            self._checkpoint_status = "unknown_external"

    def tokenizer_metadata(self):
        digest = self.config.external_tokenizer_sha256
        if digest is not None:
            return {"kind": "local_external", "vocab_size": self.config.vocab_size, "sha256": digest,
                    "special_tokens": {"PAD": 0, "BOS": 1, "EOS": 2, "UNK": 3}}
        return ByteTokenizer().metadata()

    def save_checkpoint(self, path: str | Path, include_state: bool = False,
                        *, state: ModelState | None = None) -> None:
        from .checkpoint import save_checkpoint
        save_checkpoint(self, path, include_state, state=state)

    @classmethod
    def load_checkpoint(cls, path: str | Path, strict: bool = True, *, backend: str = "numpy",
                        device: str = "cpu", return_state: bool = False):
        from .checkpoint import load_checkpoint
        return load_checkpoint(path, strict, backend=backend, device=device, return_state=return_state)

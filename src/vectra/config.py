"""Strict, versioned VECTRA configuration."""
from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path

MIB = 1 << 20
CPU_BYTES = 5 << 30
CUDA_BYTES = int(3.2 * (1 << 30))


def strict_json(raw):
    def object_pairs(pairs):
        values = dict(pairs)
        if len(pairs) != len(values):
            raise ValueError("Duplicate JSON key")
        return values

    def constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    def floating(value):
        number = float(value)
        if not math.isfinite(number):
            constant(value)
        return number

    return json.loads(raw, object_pairs_hook=object_pairs, parse_constant=constant,
                      parse_float=floating)


def _integer(name, value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def _boolean(name, value):
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean")


def _number(name, value, low, high, positive=False):
    if type(value) not in (float, int) or not low <= value <= high or (positive and value == 0):
        raise ValueError(f"{name} out of range")


def _build(cls, values):
    if not isinstance(values, dict) or set(values) - {item.name for item in fields(cls)}:
        raise ValueError(f"Invalid {cls.__name__} fields")
    return cls(**values)


@dataclass(frozen=True)
class MemoryConfig:
    enabled: bool = False
    mode: str = "apmu"
    key_size: int = 32
    value_size: int = 32
    slots: int = 4
    beta: float = 0.5
    tau: float = 0.1
    gain_max: float = 2.0
    protection: bool = False
    strength: float = 9.0
    gain: float = 0.25

    def validate(self, width):
        _boolean("memory.enabled", self.enabled)
        _boolean("memory.protection", self.protection)
        if self.mode not in ("apmu", "delta"):
            raise ValueError("Unknown memory mode")
        for key in ("key_size", "value_size", "slots"):
            _integer(f"memory.{key}", getattr(self, key), 1, 4096)
        if self.enabled and width < self.key_size + self.value_size:
            raise ValueError("Memory requires width >= key_size + value_size")
        if self.protection and (not self.enabled or self.mode != "apmu"):
            raise ValueError("Protection bank requires enabled APMU")
        _number("beta", self.beta, 0, 1)
        for key in ("tau", "gain_max", "strength", "gain"):
            _number(key, getattr(self, key), 0, 1e6, key in ("tau", "gain_max"))


@dataclass(frozen=True)
class VectraConfig:
    schema_version: int = 1
    vocab_size: int = 260
    external_tokenizer_sha256: str | None = None
    width: int = 128
    layers: int = 4
    groups: int = 4
    active_groups: int = 2
    max_reason_steps: int = 1
    context_chunk: int = 64
    batch_size: int = 1
    dtype: str = "float32"
    seed: int = 42
    local_rule: str = "code_sgd"
    code_mode: str = "binary"
    semantic_size: int = 8
    context_code_size: int = 0
    frozen_topology: bool = True
    usage_balance: bool = False
    allow_updates: bool = False
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    ram_budget_bytes: int = CPU_BYTES
    vram_budget_bytes: int = CUDA_BYTES

    @property
    def d(self):
        return self.width // self.groups

    @property
    def code_size(self):
        return (max(1, (self.vocab_size - 1).bit_length()) + self.context_code_size
                + (self.semantic_size if self.code_mode in ("binary_context_ema", "adaptive_semantic") else 0))

    @property
    def itemsize(self):
        return 4 if self.dtype == "float32" else 8

    def validate(self) -> "VectraConfig":
        _integer("schema_version", self.schema_version, 1, 1)
        _integer("vocab_size", self.vocab_size, 4, 1 << 24)
        digest = self.external_tokenizer_sha256
        if digest is None:
            if self.vocab_size != 260:
                raise ValueError("External vocabularies require their local SHA-256")
        elif (type(digest) is not str or len(digest) != 64
              or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("Invalid external tokenizer SHA-256")
        for key in ("width", "layers", "groups", "batch_size", "context_chunk"):
            _integer(key, getattr(self, key), 1, 1 << 20)
        if self.width % self.groups:
            raise ValueError("Width must be divisible by groups")
        _integer("active_groups", self.active_groups, 1, self.groups)
        _integer("max_reason_steps", self.max_reason_steps, 1, 8)
        _integer("seed", self.seed, 0, 2**64 - 1)
        _integer("semantic_size", self.semantic_size, 1, 4096)
        _integer("context_code_size", self.context_code_size, 0, 4096)
        for key in ("frozen_topology", "usage_balance", "allow_updates"):
            _boolean(key, getattr(self, key))
        if self.dtype not in ("float32", "float64") or self.local_rule not in ("code_sgd", "lce01", "lce02", "lce03"):
            raise ValueError("Unsupported dtype or local rule")
        if self.code_mode not in ("binary", "permuted_binary", "binary_context_ema", "adaptive_semantic"):
            raise ValueError("Unknown code mode")
        if self.context_code_size and self.code_mode in ("binary_context_ema", "adaptive_semantic"):
            raise ValueError("Historical context and proposed semantic EMA are alternative code tails")
        _integer("ram_budget_bytes", self.ram_budget_bytes, 1, CPU_BYTES)
        _integer("vram_budget_bytes", self.vram_budget_bytes, 1, CUDA_BYTES)
        if not isinstance(self.memory, MemoryConfig):
            raise ValueError("memory must be a MemoryConfig")
        self.memory.validate(self.width)
        self.preflight(self.batch_size)
        return self

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Configuration must be an object")
        values = dict(data)
        if "memory" in values:
            values["memory"] = _build(MemoryConfig, values["memory"])
        return _build(cls, values).validate()

    @classmethod
    def from_json(cls, path: str | Path) -> "VectraConfig":
        with open(path, "rb") as source:
            raw = source.read(128 * 1024 + 1)
        if len(raw) > 128 * 1024:
            raise ValueError("Configuration exceeds size limit")
        return cls.from_dict(strict_json(raw.decode("utf-8-sig")))

    @classmethod
    def profile(cls, name):
        profiles = {
            "small": {},
            "debug": dict(width=16, layers=2, groups=2, active_groups=1, context_chunk=4),
            "nano": dict(width=256, layers=6, groups=8, active_groups=4),
        }
        if name not in profiles:
            raise ValueError(f"Unknown profile: {name}")
        return cls(**profiles[name]).validate()

    def to_dict(self) -> dict:
        return asdict(self)

    def estimate(self, batch, tokens=0, all_logits=False, trace=False):
        _integer("batch", batch, 0, 1 << 24)
        _integer("tokens", tokens, 0, 1 << 31)
        d, g, l, w, v, r, f = (self.d, self.groups, self.layers, self.width,
                              self.vocab_size, self.code_size, self.itemsize)
        m = self.memory
        degree = min(2 if self.frozen_topology else 4, g)
        trainable = 2*w*v + v + l*g*(d*d*(degree+1) + d)
        feedback = l*g*(d*r + r)
        fixed = v*max(1, (v-1).bit_length()) + w*(self.context_code_size or
                    (self.semantic_size if self.code_mode in ("binary_context_ema", "adaptive_semantic") else 0))
        semantic = v*(self.semantic_size*f + 8) if self.code_mode in ("binary_context_ema", "adaptive_semantic") else 0
        state = batch*l*(w + g*self.usage_balance)
        memory = scratch_memory = 0
        if m.enabled:
            memory = m.key_size*m.value_size
            bank = m.slots if m.protection else 0
            memory += (m.key_size+1)*bank
            state += batch*memory
            scratch_memory = batch*(4*memory + bank**2 + m.key_size + m.value_size)
        logits = batch*tokens*v*f if all_logits else 0
        input_bytes = 9*batch*tokens
        per_step = batch*(5*w + 4*v + w*(degree+1))*f
        traces = batch*l*(4*w*(degree+5) + 16*g)*f if trace else 0
        topology = l*g*g*64 if not self.frozen_topology else l*g*(degree+1)*64
        init_staging = (trainable + feedback + fixed)*8
        runtime = ((trainable+feedback+fixed)*f + semantic + topology + 3*state*f
                   + scratch_memory*f + per_step + traces + logits + input_bytes)
        return dict(trainable_numel_upper=trainable, feedback_numel=feedback,
                    fixed_float_numel=fixed, parameter_bytes_upper=(trainable+feedback)*f,
                    fixed_bytes=fixed*f, semantic_bytes=semantic, topology_bytes_guard=topology,
                    runtime_state_bytes=state*f, full_logits_bytes=logits,
                    transient_bytes=2*state*f+scratch_memory*f+per_step+traces+logits+input_bytes,
                    init_staging_bytes=init_staging, budget_estimate_bytes=runtime+init_staging,
                    default_step_group_flops=2*batch*l*self.active_groups*d*d*(min(2,g)+1),
                    step_head_flops=2*batch*w*v)

    def preflight(self, batch, tokens=0, all_logits=False, trace=False, device="cpu", *, extra_bytes=0):
        estimate = self.estimate(batch, tokens, all_logits, trace)
        budget = self.ram_budget_bytes
        if device.startswith("cuda"):
            budget = min(budget, self.vram_budget_bytes)
        if estimate["budget_estimate_bytes"] + extra_bytes > budget:
            raise ValueError("Conservative analytical allocation budget exceeded")
        return estimate

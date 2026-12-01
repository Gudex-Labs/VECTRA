"""Fixed bit codes, contextual targets and optional classwise EMA."""
from dataclasses import dataclass
from threading import RLock

import numpy as np

from ..numerics import checked_ids, epsilon, finite, floats, freeze


@dataclass(frozen=True)
class SemanticUpdate:
    owner: object
    version: int
    ids: np.ndarray
    values: np.ndarray
    counts: np.ndarray


class Codebook:
    def __init__(self, config, rng=None):
        self.config = config.validate()
        self._lock = RLock()
        self.version = 0
        dtype = np.dtype(config.dtype)
        vocab = config.vocab_size
        bits = max(1, (vocab - 1).bit_length())
        # Bitwise broadcasting is per-column to avoid a full integer staging matrix.
        book = np.empty((vocab, bits), dtype=dtype)
        indices = np.arange(vocab, dtype=np.int64)
        if config.code_mode == "permuted_binary":
            indices = np.random.default_rng(43).permutation(indices)
        for bit in range(bits):
            book[:, bit] = 2*((indices >> bit) & 1)-1
        self._book = freeze(book)
        self._projection = self._semantic = self._counts = None
        size = config.context_code_size
        if config.code_mode in ("binary_context_ema", "adaptive_semantic"):
            size = config.semantic_size
            self._semantic = np.zeros((vocab, size), dtype=dtype)
            self._counts = np.zeros(vocab, dtype=np.int64)
        if size:
            rng = np.random.default_rng(config.seed) if rng is None else rng
            self._projection = freeze(rng.normal(
                scale=1/np.sqrt(config.width), size=(config.width, size)).astype(dtype))

    def arrays(self):
        """Return detached copies of all fixed and semantic arrays."""
        with self._lock:
            return {name: value.copy() for name, value in self._arrays().items()}

    def _arrays(self):
        return {name: value for name, value in (
            ("binary", self._book), ("projection", self._projection),
            ("semantic", self._semantic), ("counts", self._counts)) if value is not None}

    def encode_targets(self, ids, x0=None):
        targets = checked_ids(ids, self.config.vocab_size, 1, "targets")
        with self._lock:
            binary = self._book[targets]
            if self._semantic is not None:
                tail = self._semantic[targets]
                if self.config.code_mode == "adaptive_semantic":
                    n = self._counts[targets].astype(tail.dtype)[:, None]
                    tail = tail * (n / (n + 16.))
                return np.concatenate((binary, 0.5*tail), axis=-1)
            if self._projection is not None:
                floats("x0", x0, (len(targets), self.config.width), self._book.dtype)
                projection = x0 @ self._projection
                finite("context projection", projection)
                return np.concatenate((binary, 0.5*np.tanh(projection)), axis=-1)
            return binary

    def propose_semantic_update(self, ids, x_context):
        with self._lock:
            if self._semantic is None:
                raise ValueError("Semantic EMA is disabled")
            targets = checked_ids(ids, self.config.vocab_size, 1, "targets")
            floats("x_context", x_context, (len(targets), self.config.width), self._book.dtype)
            projection = x_context @ self._projection
            finite("semantic projection", projection)
            activation = np.tanh(projection)
            observed, counts = np.unique(targets, return_counts=True)
            values = np.empty((len(observed), self.config.semantic_size), dtype=self._book.dtype)
            if np.any(self._counts[observed] > np.iinfo(np.int64).max - counts):
                raise OverflowError("Semantic counts exceed int64")
            for row, token in enumerate(observed):
                mean = activation[targets == token].mean(axis=0)
                if self.config.code_mode == "adaptive_semantic":
                    rate = counts[row] / (int(self._counts[token]) + int(counts[row]))
                    values[row] = np.clip((1-rate)*self._semantic[token] + rate*mean, -1, 1)
                else:
                    values[row] = 0.95*self._semantic[token] + 0.05*mean
            counts = self._counts[observed] + counts
            return SemanticUpdate(self, self.version, freeze(observed), freeze(values), freeze(counts))

    def _check_semantic_update(self, proposal):
        if (not self.config.allow_updates or self._semantic is None
                or not isinstance(proposal, SemanticUpdate) or proposal.owner is not self
                or proposal.version != self.version):
            raise ValueError("Disabled, foreign or stale semantic update")
        ids = checked_ids(proposal.ids, self.config.vocab_size, 1)
        floats("semantic values", proposal.values, (len(ids), self.config.semantic_size), self._book.dtype)
        if (proposal.counts.dtype != np.int64 or proposal.counts.shape != ids.shape
                or np.any(ids[1:] <= ids[:-1]) or np.any(proposal.counts <= self._counts[ids])
                or np.any(np.abs(proposal.values) > 1)):
            raise ValueError("Invalid semantic update")
        return ids

    def apply_semantic_update(self, proposal):
        with self._lock:
            ids = self._check_semantic_update(proposal)
            self._semantic[ids] = proposal.values
            self._counts[ids] = proposal.counts
            if ids.size:
                self.version += 1


def cosine(a, b):
    """Cosine of equally shaped vectors, or 0 for a zero vector."""
    floats("a", a)
    floats("b", b, a.shape, a.dtype)
    if a.ndim != 1 or not a.size:
        raise ValueError("Expected nonempty vectors")
    from ..backend.numpy_backend import NumPyBackend
    from ..numerics import normalize
    backend = NumPyBackend("cpu", a.dtype)
    result = normalize(a, backend) @ normalize(b, backend)
    finite("cosine", result)
    return result

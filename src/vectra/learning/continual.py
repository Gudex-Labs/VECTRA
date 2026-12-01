"""Explicit anchor/importance state and bounded role-specific weight snapshots."""
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock

import numpy as np

from ..numerics import epsilon, finite, floats, freeze, real


@dataclass(frozen=True)
class AnchorUpdate:
    owner: object
    version: int
    delta: np.ndarray
    importance: np.ndarray


class StabilityAnchor:
    """Optional per-matrix regularization, independent of inference."""

    def __init__(self, weights):
        floats("anchor", weights)
        if weights.ndim != 2 or not all(weights.shape):
            raise ValueError("An anchor owns one nonempty matrix")
        self._reference = freeze(weights.copy())
        self._importance = freeze(np.zeros_like(weights))
        self._lock = RLock()
        self.version = 0

    def propose_update(self, weights, raw_gradient, eta):
        """Use pre-LR gradient, old importance and the old reference."""
        with self._lock:
            floats("weights", weights, self._reference.shape, self._reference.dtype)
            floats("gradient", raw_gradient, weights.shape, weights.dtype)
            real("eta", eta, 0)
            importance = 0.99*self._importance + 0.01*raw_gradient**2
            mean = self._importance.mean()
            finite("mean importance", mean)
            normalized = self._importance/(mean+epsilon(weights.dtype))
            change = eta*(raw_gradient-0.01*normalized*(weights-self._reference))/(1+0.1*normalized)
            finite("anchor update", change, importance)
            return AnchorUpdate(self, self.version, freeze(change), freeze(importance))

    def apply_update(self, proposal):
        """Commit importance after the caller has accepted the corresponding weight delta."""
        with self._lock:
            self._check(proposal)
            self._importance = freeze(proposal.importance.copy())
            self.version += 1

    def _check(self, proposal):
        if (not isinstance(proposal, AnchorUpdate) or proposal.owner is not self
                or proposal.version != self.version):
            raise ValueError("Foreign or stale anchor update")
        floats("importance", proposal.importance, self._importance.shape, self._importance.dtype)
        floats("anchor delta", proposal.delta, self._reference.shape, self._reference.dtype)
        if np.any(proposal.importance < 0):
            raise ValueError("Importance must be nonnegative")

    def consolidate(self, weights, *, reset_importance=True):
        with self._lock:
            floats("weights", weights, self._reference.shape, self._reference.dtype)
            if type(reset_importance) is not bool:
                raise ValueError("reset_importance must be boolean")
            reference = freeze(weights.copy())
            importance = freeze(np.zeros_like(weights)) if reset_importance else self._importance
            self._reference, self._importance = reference, importance
            self.version += 1

    def arrays(self):
        with self._lock:
            return self._reference.copy(), self._importance.copy()


class SnapshotBank:
    """Explicit immutable snapshots of a caller-selected parameter mapping."""

    def __init__(self, max_snapshots=2, max_bytes=16 << 20):
        if type(max_snapshots) is not int or not 1 <= max_snapshots <= 2:
            raise ValueError("Expected one or two snapshots")
        if type(max_bytes) is not int or not 1 <= max_bytes <= 16 << 20:
            raise ValueError("Invalid snapshot budget")
        self.max_snapshots = max_snapshots
        self.max_bytes = max_bytes
        self._items = OrderedDict()
        self._lock = RLock()
        self.nbytes = 0

    def put(self, name, arrays, config_hash):
        if (not name or not isinstance(name, str) or len(name) > 128
                or not isinstance(config_hash, str) or not config_hash or not arrays):
            raise ValueError("Snapshot requires name, selected arrays and config hash")
        size = sum(floats(key, value).nbytes for key, value in arrays.items())
        if size > self.max_bytes:
            raise ValueError("Snapshot exceeds byte limit")
        with self._lock:
            copies = {key: freeze(value.copy()) for key, value in arrays.items()}
            previous = self._items.pop(name, None)
            if previous is not None:
                self.nbytes -= previous[2]
            while len(self._items) >= self.max_snapshots or self.nbytes+size > self.max_bytes:
                _, (_, _, removed) = self._items.popitem(last=False)
                self.nbytes -= removed
            self._items[name] = (config_hash, copies, size)
            self.nbytes += size

    def get(self, name):
        with self._lock:
            config, arrays, _ = self._items[name]
            result = {key: freeze(array.copy()) for key, array in arrays.items()}
            self._items.move_to_end(name)
            return config, result

    def restore(self, name, destination, config_hash):
        """Validate and return replacement arrays for an explicit caller commit."""
        config, arrays = self.get(name)
        if config != config_hash or arrays.keys() != destination.keys():
            raise ValueError("Snapshot configuration or modules differ")
        for key, old in destination.items():
            floats(key, arrays[key], old.shape, old.dtype)
        return arrays

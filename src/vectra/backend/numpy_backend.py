"""Reference operations on CPU."""
from contextlib import nullcontext

import numpy as np

from .base import BackendUnavailable
from ..avx2_cpu import all_finite


class NumPyBackend:
    name = "numpy"
    device = "cpu"
    xp = np
    int64 = np.dtype("int64")
    boolean = np.dtype("bool")
    guard = staticmethod(nullcontext)
    clone = staticmethod(np.copy)
    squeeze = staticmethod(np.squeeze)
    ones_like = staticmethod(np.ones_like)
    concatenate = staticmethod(np.concatenate)
    stack = staticmethod(np.stack)
    to_numpy = staticmethod(np.asarray)

    def __init__(self, device, dtype):
        if device != "cpu":
            raise BackendUnavailable("NumPy requires CPU")
        self.dtype = np.dtype(dtype)

    def array(self, value, dtype=None):
        return np.asarray(value, dtype=dtype)

    def owns(self, value):
        return isinstance(value, np.ndarray)

    def zeros(self, shape, dtype=None):
        return np.zeros(shape, dtype=self.dtype if dtype is None else dtype)

    def full(self, shape, value, dtype=None):
        return np.full(shape, value, dtype=self.dtype if dtype is None else dtype)

    def eye(self, size):
        return np.eye(size, dtype=self.dtype)

    def indices(self, mask):
        return np.flatnonzero(mask)

    def stable_top_k(self, score, k):
        return np.argsort(-score, axis=-1, kind="stable")[..., :k]

    def finite(self, value):
        return all_finite(value)

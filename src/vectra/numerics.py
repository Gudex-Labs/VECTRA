"""Shared numerical conventions and validation."""
import math
from numbers import Real

import numpy as np

from .avx2_cpu import all_finite


def epsilon(dtype):
    return 1e-12 if str(dtype).endswith("float64") else 1e-8


def stable_norm(value, backend, axis=-1, keepdims=False):
    xp = backend.xp
    scale = xp.amax(xp.abs(value), axis=axis, keepdims=True)
    denominator = xp.where(scale == 0, backend.ones_like(scale), scale)
    scaled = value / denominator
    norm = scale * xp.sqrt((scaled * scaled).sum(axis=axis, keepdims=True))
    if not backend.finite(norm):
        raise ValueError("Non-finite norm")
    return norm if keepdims else backend.squeeze(norm, axis)


def normalize(value, backend):
    xp = backend.xp
    return value / xp.clip(stable_norm(value, backend, keepdims=True), epsilon(value.dtype), None)


def clipnorm(value, limit, backend):
    xp = backend.xp
    denominator = xp.clip(stable_norm(value, backend, keepdims=True), epsilon(value.dtype), None)
    return value * xp.clip(limit / denominator, None, 1)


def finite(name, *arrays):
    for array in arrays:
        if not all_finite(array):
            raise ValueError(f"{name} contains a non-finite value")


def real(name, value, minimum=None, maximum=None, *, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and real")
    if ((minimum is not None and value < minimum) or (maximum is not None and value > maximum)
            or (positive and value <= 0)):
        raise ValueError(f"{name} is out of range")
    return value


def floats(name, array, shape=None, dtype=None):
    if (not isinstance(array, np.ndarray) or array.dtype.name not in {"float32", "float64"}
            or (shape is not None and array.shape != shape)
            or (dtype is not None and array.dtype != dtype)):
        raise ValueError(f"{name} has an invalid shape or dtype")
    finite(name, array)
    return array


def freeze(value):
    value.flags.writeable = False
    return value


def checked_ids(values, vocab, ndim, name="IDs"):
    array = np.asarray(values)
    if array.ndim == ndim and not array.size:
        array = array.astype(np.int64)
    if (array.ndim != ndim or array.dtype.kind not in "iu"
            or (array < 0).any() or (array >= vocab).any()):
        raise ValueError(f"{name} must contain integer values in [0, {vocab})")
    return array.astype(np.int64, copy=False)

"""Associative write and read with a Woodbury solve on the protection bank."""
import numpy as np

from ..backend.numpy_backend import NumPyBackend
from ..numerics import epsilon, floats, normalize, real, stable_norm


def _direction(k, anchors, strength, release, backend):
    xp = backend.xp
    transposed = anchors.transpose(0, 2, 1) if backend.name == "numpy" else anchors.transpose(1, 2)
    similarity = xp.clip(xp.abs((transposed @ k[..., None])[..., 0]), 0, 1)
    coefficient = strength*(1-release*similarity)
    b = anchors*xp.sqrt(coefficient)[:, None, :]
    bt = b.transpose(0, 2, 1) if backend.name == "numpy" else b.transpose(1, 2)
    solved = xp.linalg.solve(backend.eye(b.shape[-1])+bt @ b, bt @ k[..., None])
    return k - (b @ solved)[..., 0]


def _write(matrix, k, value, anchors, strength, beta, tau, gain_max, release, mode, backend):
    xp = backend.xp
    error = value - (matrix @ k[..., None])[..., 0]
    if mode == "delta":
        adjusted = k
    else:
        u = k if anchors is None else _direction(k, anchors, strength, release, backend)
        denominator = xp.maximum(tau+(k*u).sum(axis=-1), stable_norm(u, backend)/gain_max)
        adjusted = u/denominator[:, None]
    updated = matrix + beta*(error[..., None]*adjusted[:, None, :])
    if not backend.finite(error) or not backend.finite(updated):
        raise ValueError("Non-finite APMU update")
    return updated


def _inputs(matrix, vector, columns=None):
    floats("matrix", matrix)
    if matrix.ndim != 2 or not all(matrix.shape):
        raise ValueError("matrix must have shape [d_v,d_k] with positive dimensions")
    floats("key", vector, (matrix.shape[1],), matrix.dtype)
    if columns is not None:
        floats("anchors", columns, dtype=matrix.dtype)
        if columns.ndim != 2 or columns.shape[0] != matrix.shape[1] or not columns.shape[1]:
            raise ValueError("anchors must have shape [d_k,r_p]")


def read(matrix, query):
    """Read S normalize(query) from one unbatched matrix."""
    _inputs(matrix, query)
    result = matrix @ normalize(query, NumPyBackend("cpu", query.dtype))
    if not np.isfinite(result).all():
        raise ValueError("Non-finite associative read")
    return result


def _anchors(matrix, anchors, strengths, backend):
    if anchors is None:
        if strengths is not None:
            raise ValueError("Strengths require anchors")
        return None
    norms = stable_norm(anchors.T, backend)
    absent = norms == 0
    if np.any(~absent & ~np.isclose(norms, 1, rtol=8*np.finfo(matrix.dtype).eps, atol=0)):
        raise ValueError("Occupied anchors must have unit norm")
    if strengths is None:
        strengths = np.where(absent, 0, 9).astype(matrix.dtype)
    else:
        floats("strengths", strengths, norms.shape, matrix.dtype)
    if np.any(strengths < 0) or np.any(absent & (strengths != 0)):
        raise ValueError("Invalid protection strength")
    return strengths


def direction(key, anchors, strengths=None, release=0.0):
    """Evaluate u for one unbatched already-normalized key (including zero)."""
    floats("key", key)
    if key.ndim != 1 or not len(key):
        raise ValueError("key must be a nonempty vector")
    _inputs(key[None, :], key, anchors)
    backend = NumPyBackend("cpu", key.dtype)
    real("release", release, 0, 1)
    if stable_norm(key, backend) > 1 + 8*np.finfo(key.dtype).eps:
        raise ValueError("key must be normalized")
    weights = _anchors(key[None, :], anchors, strengths, backend)
    if anchors is None:
        return key.copy()
    result = _direction(key[None, :], anchors[None, :], weights[None, :], release, backend)[0]
    if not backend.finite(result):
        raise ValueError("Non-finite direction")
    return result


def write(matrix, key, value, anchors=None, strengths=None, *, beta=0.5, tau=0.1,
          gain_max=2.0, release=0.0, mode="apmu"):
    """Compute a new associative runtime matrix. The old matrix is unchanged."""
    _inputs(matrix, key, anchors)
    floats("value", value, (matrix.shape[0],), matrix.dtype)
    real("beta", beta, 0, 1)
    real("tau", tau, positive=True)
    real("gain_max", gain_max, positive=True)
    real("release", release, 0, 1)
    if mode not in ("apmu", "delta") or (mode == "delta" and (anchors is not None or release)):
        raise ValueError("Invalid write mode")
    backend = NumPyBackend("cpu", matrix.dtype)
    strengths = _anchors(matrix, anchors, strengths, backend)
    key = normalize(key, backend)
    return _write(matrix[None, :], key[None, :], value[None, :],
                  None if anchors is None else anchors[None, :],
                  None if strengths is None else strengths[None, :],
                  beta, tau, gain_max, release, mode, backend)[0]

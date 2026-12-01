"""Deterministic filtering and seed-controlled categorical sampling."""
import numpy as np

from ..backend.numpy_backend import NumPyBackend
from ..numerics import floats, real
from .tokenizer import BOS, PAD


def _options(temperature, top_k, top_p, vocab):
    real("temperature", temperature, 0)
    real("top_p", top_p, 0, 1, positive=True)
    if type(top_k) is not int or not 0 <= top_k <= vocab:
        raise ValueError("Invalid top_k")


def _distribution(logits, temperature, top_k, top_p, backend):
    xp = backend.xp
    _options(temperature, top_k, top_p, len(logits))
    if logits.ndim != 1 or len(logits) <= 2 or not backend.finite(logits):
        raise ValueError("Expected finite logits [V] with at least one sampleable ID")
    work = backend.clone(logits)
    work[PAD] = work[BOS] = -float("inf")
    maximum = min(top_k or len(work), len(work)-2)
    order = backend.stable_top_k(work, 1 if temperature == 0 else maximum)
    if temperature == 0:
        return order, backend.full((1,), 1., xp.float64)
    selected = backend.array(work[order], xp.float64)
    if backend.name == "numpy":
        with np.errstate(over="ignore", under="ignore"):
            weights = xp.exp((selected - selected[0])/temperature)
    else:
        weights = xp.exp((selected - selected[0])/temperature)
    probability = weights/weights.sum()
    if top_p < 1:
        accumulated = xp.cumsum(probability, 0)
        keep = backend.full(probability.shape, True, backend.boolean)
        keep[1:] = accumulated[:-1] < top_p
        order, probability = order[keep], probability[keep]
        probability = probability/probability.sum()
    if not len(order) or not backend.finite(probability):
        raise ValueError("Sampling removed all usable tokens")
    return order, probability


def distribution(logits, temperature=1., top_k=0, top_p=1.):
    """Return descending token IDs and their filtered probabilities."""
    floats("logits", logits)
    return _distribution(logits, temperature, top_k, top_p, NumPyBackend("cpu", logits.dtype))


def sample(logits, rng, temperature, top_k, top_p, backend):
    order, probability = _distribution(logits, temperature, top_k, top_p, backend)
    if len(order) == 1:
        return int(order[0])
    values = backend.xp.cumsum(probability, 0)
    values[-1] = 1
    draw = backend.array(rng.random(), backend.xp.float64)
    position = backend.xp.searchsorted(values, draw, side="right")
    return int(order[position])

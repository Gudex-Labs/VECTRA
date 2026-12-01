"""Output projection and stable manual language-model objective."""
from dataclasses import dataclass

import numpy as np

from ..numerics import checked_ids, finite, floats, freeze, real


@dataclass(frozen=True)
class OutputDelta:
    weight: np.ndarray
    bias: np.ndarray


def ce_and_error(logits, targets):
    """Return per-row CE and onehot(y)-softmax for valid observations."""
    floats("logits", logits)
    if logits.ndim != 2 or not logits.shape[1]:
        raise ValueError("Expected logits [B,V]")
    targets = checked_ids(targets, logits.shape[1], 1, "targets")
    if len(targets) != len(logits):
        raise ValueError("Target rows must match logits")
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    normalizer = values.sum(axis=1, keepdims=True)
    rows = np.arange(len(targets))
    loss = np.log(normalizer[:, 0]) - shifted[rows, targets]
    error = -values/normalizer
    error[rows, targets] += 1
    finite("output loss and error", loss, error)
    return loss, error


def propose_output_update(x_final, logits, targets, eta=0.03):
    """Use a valid-observation mean. An empty batch yields zero deltas."""
    real("output eta", eta, 0)
    floats("x_final", x_final)
    floats("logits", logits, dtype=x_final.dtype)
    if x_final.ndim != 2 or not x_final.shape[1] or len(x_final) != len(logits):
        raise ValueError("Invalid output activation shape")
    _, error = ce_and_error(logits, targets)
    count = max(1, len(error))
    result = eta*(x_final.T @ error)/count, eta*error.sum(axis=0)/count
    finite("output update", *result)
    return OutputDelta(*(freeze(value) for value in result))

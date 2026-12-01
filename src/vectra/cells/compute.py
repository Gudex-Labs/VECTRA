"""Normalized local update for a single linear cell."""
from dataclasses import dataclass
from threading import RLock

from ..numerics import epsilon, finite, floats, freeze, real

import numpy as np


@dataclass(frozen=True)
class CellUpdate:
    version: int
    weights: np.ndarray
    owner: object


class ComputeCell:
    def __init__(self, weights, bias=0.0):
        floats("weights", weights)
        if weights.ndim != 1 or not weights.size:
            raise ValueError("weights must have shape [d] with d > 0")
        real("bias", bias)
        self._weights = freeze(weights.copy())
        self.bias = weights.dtype.type(bias)
        finite("bias", self.bias)
        self.version = 0
        self._lock = RLock()

    @property
    def weights(self):
        return self._weights.view()

    def predict(self, x):
        floats("x", x, self._weights.shape, self._weights.dtype)
        prediction = self._weights @ x + self.bias
        finite("prediction", prediction)
        return prediction

    def propose_update(self, x, y, eta=0.1, clip=2.0):
        """Propose a weight update with a fixed bias."""
        real("y", y)
        real("eta", eta, 0)
        real("clip", clip, positive=True)
        with self._lock:
            prediction = self.predict(x)
            squared_norm = x @ x
            error = self._weights.dtype.type(y)-prediction
            finite("linear update input", error, squared_norm)
            g = np.clip(error, -clip, clip)*x
            g /= epsilon(x.dtype) + squared_norm
            weights = self._weights + eta*g
            finite("linear update", weights)
            return CellUpdate(self.version, freeze(weights), self)

    def apply_update(self, proposal):
        with self._lock:
            if not isinstance(proposal, CellUpdate) or proposal.owner is not self or proposal.version != self.version:
                raise ValueError("Foreign or stale cell update")
            floats("weights", proposal.weights, self._weights.shape, self._weights.dtype)
            self._weights = freeze(proposal.weights.copy())
            self.version += 1

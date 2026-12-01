"""Code SGD, LCE 0.1, LCE 0.2 and LCE 0.3 on a group with explicit commits."""
from dataclasses import dataclass
from threading import RLock

import numpy as np

from ..backend.numpy_backend import NumPyBackend
from ..numerics import clipnorm, epsilon, finite, floats, freeze, real, stable_norm


@dataclass(frozen=True)
class LocalDelta:
    weight: np.ndarray
    bias: np.ndarray
    decoder: np.ndarray
    decoder_bias: np.ndarray
    delta: np.ndarray


@dataclass(frozen=True)
class LocalProposal:
    owner: object
    version: int
    delta: LocalDelta


class LocalRule:
    """Pure local derivatives plus an optional standalone owned group."""

    def __init__(self, mode="code_sgd", *, alpha=0.25, damping=0.5, eta=0.03,
                 mu=None, credit_clip=1.0, normalize_input=True, parameters=None):
        if mode not in ("code_sgd", "lce01", "lce02", "lce03"):
            raise ValueError("Unknown local rule")
        if type(normalize_input) is not bool:
            raise ValueError("normalize_input must be boolean")
        self.mode = mode
        self.alpha = real("alpha", alpha, 0, 1)
        self.damping = real("damping", damping, positive=True)
        self.eta = real("eta", eta, 0)
        self.mu = real("mu", (0.1 if mode == "lce02" else eta) if mu is None else mu, 0)
        self.credit_clip = None if credit_clip is None else real("credit clip", credit_clip, positive=True)
        self.normalize_input = normalize_input
        self._parameters = None
        self._lock = RLock()
        self.version = 0
        if parameters is not None:
            weight, bias, decoder, decoder_bias = parameters
            floats("weight", weight)
            if weight.ndim != 2 or not all(weight.shape):
                raise ValueError("weight must have shape [d,d_in]")
            d = weight.shape[0]
            floats("bias", bias, (d,), weight.dtype)
            floats("decoder", decoder, dtype=weight.dtype)
            if decoder.ndim != 2 or decoder.shape[0] != d or not decoder.shape[1]:
                raise ValueError("decoder must have shape [d,r]")
            floats("decoder bias", decoder_bias, (decoder.shape[1],), weight.dtype)
            self._parameters = tuple(freeze(value.copy()) for value in parameters)

    def credit(self, error, decoder, activation=None):
        """Return the [batch,d] direction before tanh and clipping."""
        floats("decoder", decoder)
        if decoder.ndim != 2 or not all(decoder.shape):
            raise ValueError("decoder must have shape [d,r]")
        floats("error", error, dtype=decoder.dtype)
        if error.ndim != 2 or error.shape[1] != decoder.shape[1]:
            raise ValueError("error and decoder do not agree")
        g = error @ decoder.T
        if self.mode == "code_sgd" or (self.mode == "lce02" and self.alpha == 0):
            finite("credit", g)
            return g
        if self.mode == "lce03":
            floats("activation", activation, (len(error), decoder.shape[0]), decoder.dtype)
            if np.any(np.abs(activation) > 1):
                raise ValueError("Expected tanh activations")
            slope = 1-activation*activation
            d = g*slope
            q = (d*slope) @ decoder
            # Scalar regularized line search in the linearized preactivation model.
            a = (d*d).sum(axis=1, keepdims=True)
            b = (q*q).sum(axis=1, keepdims=True) + self.damping*a
            finite("LCE03 curvature", a, b)
            scale = np.divide(a, b, out=np.zeros_like(a), where=b>0)
            result = g*np.minimum(scale, 4.)
            finite("credit", result)
            return result
        gram = decoder.T @ decoder + self.damping*np.eye(decoder.shape[1], dtype=decoder.dtype)
        finite("Gram matrix", gram)
        v = np.linalg.solve(gram, error.T).T @ decoder.T
        if self.mode == "lce01":
            finite("credit", v)
            return v
        backend = NumPyBackend("cpu", decoder.dtype)
        scaled = v * (stable_norm(g, backend, keepdims=True) /
                      (stable_norm(v, backend, keepdims=True) + epsilon(decoder.dtype)))
        result = (1-self.alpha)*g + self.alpha*scaled
        finite("credit", result)
        return result

    def deltas(self, x, h, target, decoder, decoder_bias):
        """Compute means over supplied active, valid rows. Empty rows give zero deltas."""
        return self._deltas(x, h, target, decoder, decoder_bias)

    def _deltas(self, x, h, target, decoder, decoder_bias, *, weight_base=None):
        """Internal: if supplied, weight field contains an owned candidate, not a delta."""
        floats("x", x)
        floats("h", h, dtype=x.dtype)
        if x.ndim != 2 or not x.shape[1] or h.ndim != 2 or len(h) != len(x) or not h.shape[1]:
            raise ValueError("Invalid local activation dimensions")
        floats("decoder", decoder, dtype=x.dtype)
        if decoder.ndim != 2 or decoder.shape[0] != h.shape[1] or not decoder.shape[1]:
            raise ValueError("Invalid decoder shape")
        floats("target", target, (len(x), decoder.shape[1]), x.dtype)
        floats("decoder bias", decoder_bias, (decoder.shape[1],), x.dtype)
        if np.any(np.abs(h) > 1):
            raise ValueError("Expected tanh activations")
        e = target - (h @ decoder + decoder_bias)
        u = self.credit(e, decoder, h)
        if self.mode in ("lce02", "lce03") and self.credit_clip is not None:
            u = clipnorm(u, self.credit_clip, NumPyBackend("cpu", x.dtype))
        delta = u*(1-h*h)
        effective = delta
        if self.mode in ("lce02", "lce03") and self.normalize_input:
            scale = (x*x).sum(axis=1, keepdims=True)/x.shape[1]
            finite("input norm", scale)
            effective = delta/np.maximum(1, scale)
        count = max(1, len(x))
        product = effective.T @ x
        if weight_base is not None:
            from .fused_candidate import candidate
            weight = candidate(weight_base, product, self.eta, count)
        else:
            weight = self.eta*product/count
        values = (weight, self.eta*effective.sum(axis=0)/count,
                  self.mu*(h.T @ e)/count, self.mu*e.sum(axis=0)/count, delta)
        finite("local deltas", *values)
        return LocalDelta(*(freeze(value) for value in values))

    def parameters(self):
        with self._lock:
            if self._parameters is None:
                raise ValueError("No standalone parameters bound")
            return tuple(value.view() for value in self._parameters)

    def propose_update(self, x, h, target):
        with self._lock:
            weight, _, decoder, decoder_bias = self.parameters()
            if x.ndim != 2 or x.shape[1] != weight.shape[1]:
                raise ValueError("Input does not match standalone group")
            return LocalProposal(self, self.version, self.deltas(x, h, target, decoder, decoder_bias))

    def apply_update(self, proposal):
        with self._lock:
            if (not isinstance(proposal, LocalProposal) or proposal.owner is not self
                    or proposal.version != self.version):
                raise ValueError("Foreign or stale local proposal")
            delta = proposal.delta
            pairs = zip(self.parameters(), (delta.weight, delta.bias, delta.decoder, delta.decoder_bias))
            updated = []
            for old, change in pairs:
                floats("delta", change, old.shape, old.dtype)
                updated.append(freeze(old + change))
            finite("updated local parameters", *updated)
            self._parameters = tuple(updated)
            self.version += 1

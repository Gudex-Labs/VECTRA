"""Explicitly owned per-sequence runtime tensors."""
from dataclasses import dataclass

import numpy as np

from .backend import resolve_backend


@dataclass
class ModelState:
    """Tensors with batch at axis 0. Reset mutates this owned state only."""
    backend: object
    hidden: object
    routing_usage: object | None
    memory: object | None
    protection: object | None
    protection_usage: object | None
    initial_usage: float

    @property
    def batch_size(self):
        return self.hidden.shape[0]

    def arrays(self):
        """Expose the owned runtime tensors by name."""
        return {name: getattr(self, name) for name in (
            "hidden", "routing_usage", "memory", "protection", "protection_usage")
            if getattr(self, name) is not None}

    def clone(self):
        tensors = {name: self.backend.clone(value) for name, value in self.arrays().items()}
        return self._replace(self.backend, tensors)

    def _replace(self, backend, tensors):
        return ModelState(backend, *(tensors.get(name) for name in
            ("hidden", "routing_usage", "memory", "protection", "protection_usage")), self.initial_usage)

    def reset(self, mask=None):
        backend = self.backend
        with backend.guard():
            if mask is None:
                mask = backend.full((self.batch_size,), True, backend.boolean)
            elif not backend.owns(mask):
                mask = backend.array(mask)
            if mask.shape != (self.batch_size,) or mask.dtype != backend.boolean:
                raise ValueError("Reset mask must be boolean [B]")
            for name, value in self.arrays().items():
                value[mask] = self.initial_usage if name == "routing_usage" else 0
        return self

    def to(self, device=None, dtype=None, *, backend=None):
        """Copy state explicitly, with a checked backend/device/dtype."""
        old = self.backend
        selected_device = old.device if device is None else device
        selected_type = str(old.dtype).split(".")[-1] if dtype is None else np.dtype(dtype).name
        selected_backend = (("torch" if selected_device.startswith("cuda") else old.name)
                            if backend is None else backend)
        target = resolve_backend(selected_backend, selected_device, selected_type)
        tensors = {}
        with target.guard():
            for name, value in self.arrays().items():
                if old.name == target.name == "torch":
                    converted = value.detach().to(device=target.device, dtype=target.dtype)
                else:
                    converted = target.array(old.to_numpy(value), target.dtype)
                if not target.finite(converted):
                    raise ValueError("State conversion produced non-finite values")
                tensors[name] = target.clone(converted)
        return self._replace(target, tensors)

    def nbytes(self):
        return sum(value.nbytes for value in self.arrays().values())

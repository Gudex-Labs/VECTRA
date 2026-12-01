"""Optional eager Torch CPU/CUDA backend."""
import re

from .base import BackendUnavailable


def torch_info():
    try:
        import torch
        available = torch.cuda.is_available()
        return {
            "available": True,
            "version": str(torch.__version__), "cuda_build": torch.version.cuda,
            "cuda_available": available,
            "cuda_arch_list": torch.cuda.get_arch_list() if available else [],
            "cuda_devices": [
                {"index": index, "name": info.name, "memory_bytes": info.total_memory,
                 "capability": [info.major, info.minor]}
                for index in range(torch.cuda.device_count() if available else 0)
                for info in (torch.cuda.get_device_properties(index),)
            ],
        }
    except (ImportError, OSError, RuntimeError) as error:
        return {"available": False, "reason": str(error)}


class TorchBackend:
    name = "torch"

    def __init__(self, device, dtype):
        try:
            import torch
        except (ImportError, OSError, RuntimeError) as error:
            raise BackendUnavailable(f"PyTorch unavailable: {error}") from error
        if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
            raise ValueError("Torch device must be cpu, cuda or cuda:<index>")
        if device.startswith("cuda"):
            index = int(device.partition(":")[2] or 0)
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                raise BackendUnavailable("Requested CUDA device is unavailable")
            major, minor = torch.cuda.get_device_capability(index)
            architectures = torch.cuda.get_arch_list()
            matching = {f"sm_{major}{revision}" for revision in range(minor + 1)}
            if architectures and not matching.intersection(architectures):
                raise BackendUnavailable(f"CUDA build omits compatible SM {major}.{minor} kernels")
            device = f"cuda:{index}"
        self.xp = torch
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.int64 = torch.int64
        self.boolean = torch.bool
        self.guard = torch.no_grad

    def owns(self, value):
        return isinstance(value, self.xp.Tensor) and str(value.device) == self.device

    def array(self, value, dtype=None):
        if not self.xp.is_tensor(value) and hasattr(value, "flags") and not value.flags.writeable:
            value = value.copy()
        return self.xp.as_tensor(value, dtype=dtype, device=self.device)

    def zeros(self, shape, dtype=None):
        return self.xp.zeros(shape, dtype=self.dtype if dtype is None else dtype, device=self.device)

    def full(self, shape, value, dtype=None):
        return self.xp.full(shape, value, dtype=self.dtype if dtype is None else dtype, device=self.device)

    def eye(self, size):
        return self.xp.eye(size, dtype=self.dtype, device=self.device)

    def clone(self, value):
        return value.detach().clone()

    def to_numpy(self, value):
        return value.detach().cpu().numpy()

    def squeeze(self, value, axis):
        return self.xp.squeeze(value, dim=axis)

    def ones_like(self, value):
        return self.xp.ones_like(value)

    def concatenate(self, values, axis=-1):
        return self.xp.cat(values, dim=axis)

    def stack(self, values, axis=0):
        return self.xp.stack(values, dim=axis)

    def indices(self, mask):
        return self.xp.nonzero(mask, as_tuple=True)[0]

    def stable_top_k(self, score, k):
        return self.xp.argsort(score, dim=-1, descending=True, stable=True)[..., :k]

    def finite(self, value):
        return bool(self.xp.isfinite(value).all().item())

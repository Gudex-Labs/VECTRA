"""Device selection. Backends own array creation and the inference guard."""


class BackendUnavailable(RuntimeError):
    """The requested backend or device cannot be used."""


def resolve_backend(name="numpy", device="cpu", dtype="float32"):
    if dtype not in ("float32", "float64"):
        raise ValueError("Unsupported floating dtype")
    if name == "numpy":
        from .numpy_backend import NumPyBackend
        return NumPyBackend(device, dtype)
    if name == "torch":
        from .torch_backend import TorchBackend
        return TorchBackend(device, dtype)
    raise ValueError(f"Unknown backend: {name}")

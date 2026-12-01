"""VECTRA Architecture Research SDK."""
from importlib import import_module

__version__ = "0.1.0a0"
__all__ = ["VectraConfig", "VectraModel", "ModelState", "ByteTokenizer"]
_exports = dict(zip(__all__, ("config", "model", "state", "language.tokenizer")))


def __getattr__(name):
    if name not in _exports:
        raise AttributeError(name)
    value = getattr(import_module(f".{_exports[name]}", __name__), name)
    globals()[name] = value
    return value

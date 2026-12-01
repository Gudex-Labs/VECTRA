"""Logical array inventory and exact executed matrix multiply counts."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class ArrayInfo:
    name: str
    category: str
    shape: tuple
    dtype: str
    device: str
    numel: int
    bytes: int


def record(name, category, array, device):
    shape = tuple(array.shape)
    return asdict(ArrayInfo(name, category, shape, str(array.dtype).split(".")[-1], device,
                            math.prod(shape), array.nbytes))

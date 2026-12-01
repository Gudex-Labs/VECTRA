"""Weight layout and initialization for recurrent groups."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Group:
    weight: object
    bias: object
    decoder: object
    decoder_bias: object


def initialize_group(d, degree, code_size, rng, backend):
    dtype = np.dtype(str(backend.dtype).split(".")[-1])
    fan_in = d*degree
    weight = np.empty((d, fan_in+d), dtype=dtype)
    weight[:, :fan_in] = rng.normal(scale=1/np.sqrt(fan_in), size=(d, fan_in))
    weight[:, fan_in:] = rng.normal(scale=0.5/np.sqrt(d), size=(d, d))
    decoder = rng.normal(scale=1/np.sqrt(d), size=(d, code_size)).astype(dtype)
    return Group(backend.array(weight), backend.zeros((d,)), backend.array(decoder),
                 backend.zeros((code_size,)))

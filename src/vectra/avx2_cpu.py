"""Optional AVX2 array scans and FP32 candidate arithmetic. No change to math or checks."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import numpy as np

LIBRARY_ENV = 'VECTRA_AVX2_CPU_LIB'
KEY = LIBRARY_ENV
MIN_ELEMENTS = 4096

@lru_cache(maxsize=8)
def load(path):
    lib = ctypes.CDLL(str(Path(path).resolve(strict=True)))
    lib.vectra_avx2_available.argtypes = []
    lib.vectra_avx2_available.restype = ctypes.c_int
    if lib.vectra_avx2_available() != 1:
        raise RuntimeError('AVX2 and OS support required by selected VECTRA library')
    for fn in (lib.vectra_finite32, lib.vectra_finite64):
        fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        fn.restype = ctypes.c_int
    lib.vectra_avx2_candidate.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_uint64, ctypes.c_float, ctypes.c_float]
    lib.vectra_avx2_candidate.restype = ctypes.c_int
    return lib

def all_finite(array):
    path = os.environ.get(LIBRARY_ENV)
    # NumPy remains authoritative for exotic dtypes, strides, subclasses and scalars.
    if (path and type(array) is np.ndarray and array.size >= MIN_ELEMENTS
            and array.dtype in (np.dtype('float32'), np.dtype('float64'))
            and array.flags.aligned and (array.flags.c_contiguous or array.flags.f_contiguous)):
        lib = load(path)
        fn = lib.vectra_finite32 if array.dtype == np.float32 else lib.vectra_finite64
        status = fn(array.ctypes.data, array.size)
        if status not in (0, 1):
            raise RuntimeError('Native finite check failed')
        return bool(status)
    return bool(np.isfinite(array).all())

def candidate_if_selected(old, product, eta, count):
    path = os.environ.get(LIBRARY_ENV)
    if not path or old.size < MIN_ELEMENTS or not old.flags.aligned or not product.flags.aligned:
        return None
    lib = load(path)
    out = np.empty_like(old)
    status = lib.vectra_avx2_candidate(old.ctypes.data, product.ctypes.data, out.ctypes.data, old.size, eta, count)
    if status:
        raise RuntimeError('AVX2 candidate failed')
    return out

"""Explicit opt-in CPU FP32 recurrent packing and residual kernels.
BLAS, tanh, routing and stopping use unchanged reference operations.
"""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import numpy as np

KEY='VECTRA_RECURRENT_CPU_LIB'

@lru_cache(maxsize=8)
def load(path):
    lib=ctypes.CDLL(str(Path(path).resolve(strict=True)))
    lib.vectra_gather.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int64]*6
    lib.vectra_gather.restype=ctypes.c_int
    lib.vectra_residual.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int64]*2
    lib.vectra_residual.restype=ctypes.c_int
    return lib

def selected(backend):
    path=os.environ.get(KEY)
    return load(path) if path and backend.name=='numpy' and backend.dtype==np.float32 else None

def gather(lib,x,h,rows,edges,group):
    if x.ndim!=3 or h.shape!=x.shape or x.dtype!=np.float32 or h.dtype!=np.float32:
        raise ValueError("Expected matching FP32 recurrent arrays")
    x=np.ascontiguousarray(x); h=np.ascontiguousarray(h)
    rows=np.ascontiguousarray(rows,dtype=np.int64)
    edges=np.ascontiguousarray(edges,dtype=np.int64)
    if rows.ndim!=1 or edges.ndim!=1 or not len(edges):
        raise ValueError("Invalid recurrent indices")
    batch,groups,d=x.shape
    q=np.empty((len(rows),(len(edges)+1)*d),dtype=np.float32)
    if not len(rows): return q
    status=lib.vectra_gather(x.ctypes.data,h.ctypes.data,rows.ctypes.data,edges.ctypes.data,q.ctypes.data,batch,groups,d,len(rows),len(edges),group)
    if status: raise RuntimeError(f'Native recurrent gather failed: {status}')
    return q

def residual(lib,x,h,active):
    if x.ndim!=3 or h.shape!=x.shape or x.dtype!=np.float32 or h.dtype!=np.float32 or active.shape!=x.shape[:2]:
        raise ValueError("Invalid recurrent residual arrays")
    x=np.ascontiguousarray(x); h=np.ascontiguousarray(h); active=np.ascontiguousarray(active,dtype=np.bool_)
    out=np.empty_like(x)
    status=lib.vectra_residual(x.ctypes.data,h.ctypes.data,active.ctypes.data,out.ctypes.data,active.size,x.shape[-1])
    if status: raise RuntimeError(f'Native recurrent residual failed: {status}')
    return out

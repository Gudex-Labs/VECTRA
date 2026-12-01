"""Opt-in compiled FP32 candidate update; all other operations remain reference SDK.
Explicit local library paths only. No auto-download, no silent fallback for an enabled FP32 kernel.
"""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import numpy as np


def enabled(kind):
    return bool(os.environ.get('VECTRA_FUSED_'+kind.upper()+'_LIB'))


@lru_cache(maxsize=8)
def _load(kind, path):
    library = ctypes.CDLL(str(Path(path).resolve(strict=True)))
    func = getattr(library, 'vectra_candidate_'+kind)
    func.argtypes = [ctypes.c_void_p]*3+[ctypes.c_uint64,ctypes.c_float,ctypes.c_float]
    if kind == 'cuda': func.argtypes += [ctypes.c_void_p]
    func.restype = ctypes.c_int
    return library, func


def candidate(old, product, eta, count):
    if isinstance(old,np.ndarray):
        if not isinstance(product,np.ndarray) or old.shape!=product.shape or old.dtype!=product.dtype:
            raise ValueError('Incompatible candidate arrays')
        if old.dtype!=np.float32 or not enabled('cpu'):
            return old+eta*product/count
        if not old.flags.c_contiguous or not product.flags.c_contiguous:
            raise ValueError('Compiled CPU kernel requires contiguous weights and product')
        from ..avx2_cpu import candidate_if_selected
        accelerated = candidate_if_selected(old, product, eta, count)
        if accelerated is not None:
            return accelerated
        out=np.empty_like(old)
        _,func=_load('cpu',os.environ['VECTRA_FUSED_CPU_LIB'])
        status=func(old.ctypes.data,product.ctypes.data,out.ctypes.data,old.size,eta,count)
    else:
        import torch
        if old.shape!=product.shape or old.dtype!=product.dtype or old.device!=product.device:
            raise ValueError('Incompatible candidate tensors')
        if old.dtype!=torch.float32 or not old.is_cuda or not enabled('cuda'):
            return old+eta*product/count
        if old.requires_grad or product.requires_grad or not old.is_contiguous() or not product.is_contiguous():
            raise ValueError('Compiled CUDA kernel requires contiguous no-grad tensors')
        _,func=_load('cuda',os.environ['VECTRA_FUSED_CUDA_LIB'])
        with torch.cuda.device(old.device):
            out=torch.empty_like(old)
            stream=torch.cuda.current_stream(old.device)
            status=func(old.data_ptr(),product.data_ptr(),out.data_ptr(),old.numel(),eta,count,stream.cuda_stream)
            # All temporaries produced by the current stream; record externally owned inputs too.
            old.record_stream(stream); product.record_stream(stream)
    if status:
        raise RuntimeError(f'Compiled candidate kernel failed: {status}')
    return out

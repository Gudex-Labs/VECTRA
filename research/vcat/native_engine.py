"""Experimental native CPU active-row recurrent kernel, Torch head, no autograd."""
import ctypes as ct
import os
from pathlib import Path
import torch
import numpy as np
from fast import Packed


def load_kernel():
    path=os.environ.get('VCAT_NATIVE_LIB')
    if not path: raise RuntimeError('Set VCAT_NATIVE_LIB to built native CPU library')
    lib=ct.CDLL(str(Path(path).resolve()))
    lib.vcat_abi.restype=ct.c_int
    if lib.vcat_abi()!=1: raise RuntimeError('Unsupported native ABI')
    lib.vcat_avx2.restype=ct.c_int
    lib.vcat_layer.argtypes=[ct.c_int]*7+[ct.c_float]*2+[ct.c_void_p]*12
    lib.vcat_layer.restype=ct.c_int
    return lib

class NativeCPU(Packed):
    engine_name='native-cpu-0.3b'
    def __init__(self,config,arrays,neighbors,device='cpu',eta=.03,mu=.03):
        if torch.device(device).type!='cpu': raise ValueError('NativeCPU requires CPU; use packed for CUDA')
        super().__init__(config,arrays,neighbors,device,eta,mu)
        self.lib=load_kernel()
        avx2=bool(self.lib.vcat_avx2())
        if avx2 and not np._core._multiarray_umath.__cpu_features__.get('AVX2',False):
            raise RuntimeError('AVX2 library requires AVX2-capable CPU; build portable variant')
        self.engine_name+='-avx2' if avx2 else '-portable'
        self.edges=[e.contiguous() for e in self.edges]
        if self.emb.shape!=(260,config.width) or self.head.shape!=(config.width,260) or self.hbias.shape!=(260,): raise ValueError('Invalid head/embedding shape')
        for edges,layer in zip(self.edges,self.layers):
            if edges.ndim!=2 or edges.shape[0]!=self.g or not 1<=edges.shape[1]<=self.g or (edges<0).any() or (edges>=self.g).any(): raise ValueError('Invalid native edge layout')
            shapes=[(self.g,self.d,(edges.shape[1]+1)*self.d),(self.g,self.d),(self.g,self.d,9),(self.g,9)]
            if any(tuple(a.shape)!=shape or not a.is_contiguous() for a,shape in zip(layer,shapes)): raise ValueError('Invalid native group shape')

    @torch.no_grad()
    def step(self,ids,y,valid,target,probs,soft,state,alpha,update):
        g,d=self.g,self.d; batch=len(ids)
        if any(v.device.type!='cpu' or tuple(v.shape)!=(batch,) or v.dtype!=dtype for v,dtype in zip((ids,y,valid,target),(torch.int64,torch.int64,torch.bool,torch.bool))): raise ValueError('Invalid native input layout')
        if len(state)!=len(self.layers) or any(v.device.type!='cpu' or v.dtype!=torch.float32 or tuple(v.shape)!=(g,batch,d) or not v.is_contiguous() for v in state): raise ValueError('Invalid native state layout')
        ids,y,valid,target=(v.contiguous() for v in (ids,y,valid,target))
        x=self.emb[ids].reshape(batch,g,d).transpose(0,1).contiguous()
        credit=torch.zeros_like(x); out=torch.empty_like(x)
        for l,(w,b,p,cb) in enumerate(self.layers):
            edges=self.edges[l]
            args=(x,out,state[l],w,b,p,cb,edges,y,valid,target,credit)
            status=self.lib.vcat_layer(g,batch,d,edges.shape[1],self.c.active_groups,int(update),int(l==0),self.eta,self.mu,*(v.data_ptr() for v in args))
            if status: raise RuntimeError(f'Native layer {l} failed ({status}); discard in-memory epoch')
            x,out=out,x
        features=x.transpose(0,1).reshape(batch,-1)
        logits=features@self.head+self.hbias
        logits=torch.where(valid[:,None],logits,0.)
        if update:
            desired=torch.zeros_like(logits).scatter_(1,y[:,None],1.)
            strength=(soft&target).float()[:,None]*alpha
            error=(desired*(1-strength)+probs*strength-logits.softmax(-1))*target[:,None]
            n=target.sum().clamp_min(1)
            dw=.03*(features.T@error)/n; db=.03*error.sum(0)/n
            rows=credit.transpose(0,1).reshape(batch,-1)*target[:,None]
            sums=torch.zeros_like(self.emb).index_add_(0,ids,rows)
            counts=torch.zeros(260,device=self.device).index_add_(0,ids,target.float())
            mean=sums/counts.clamp_min(1)[:,None]
            mean=mean/mean.norm(dim=1,keepdim=True).clamp_min(1.)
            self.emb.add_(.01*mean); self.head.add_(dw); self.hbias.add_(db); self.updates+=1
        return logits,state

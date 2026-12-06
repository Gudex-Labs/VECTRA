"""Native CUDA sparse recurrent layers; Torch output head; same FP32 local Code SGD."""
import ctypes as ct
import os
from pathlib import Path
import torch
from fast import Packed


def load_cuda_kernel():
    path=os.environ.get('VCAT_CUDA_LIB')
    if not path: raise RuntimeError('Set VCAT_CUDA_LIB to the built CUDA library')
    lib=ct.CDLL(str(Path(path).resolve()))
    lib.vcat_cuda_abi.restype=ct.c_int
    if lib.vcat_cuda_abi()!=1: raise RuntimeError('Unsupported native CUDA ABI')
    lib.vcat_cuda_layer.argtypes=[ct.c_int]*7+[ct.c_float]*2+[ct.c_void_p]*21
    lib.vcat_cuda_layer.restype=ct.c_int
    return lib


class NativeCUDA(Packed):
    engine_name='native-cuda-0.3c-preview'
    def __init__(self,config,arrays,neighbors,device='cuda',eta=.03,mu=.03):
        dev=torch.device(device)
        if dev.type!='cuda': raise ValueError('NativeCUDA requires CUDA')
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        if dev.index is None: dev=torch.device('cuda',torch.cuda.current_device())
        g,d=config.groups,config.width//config.groups
        if not 1<=g<=256 or not 1<=d<=512: raise ValueError('Native CUDA prototype dimension limit')
        if any(not 1<=len(e)<=min(8,g) or len(set(e))!=len(e) or any(not 0<=i<g for i in e) for l in neighbors for e in l): raise ValueError('Invalid CUDA topology')
        super().__init__(config,arrays,neighbors,dev,eta,mu)
        self.lib=load_cuda_kernel()
        self.reverse=[]
        for edges,layer in zip(neighbors,self.layers):
            E=len(edges[0]); grouped=[[] for _ in range(g)]
            for j,e in enumerate(edges):
                for k,src in enumerate(e): grouped[src].append((j,k))
            rg=[];rs=[];offset=[0]
            for items in grouped:
                rg.extend(j for j,k in items);rs.extend(k for j,k in items);offset.append(len(rg))
            self.reverse.append(tuple(torch.tensor(a,device=dev,dtype=torch.int32) for a in (rg,rs,offset)))
            shapes=((g,d,(E+1)*d),(g,d),(g,d,9),(g,9))
            if any(tuple(a.shape)!=shape or not a.is_contiguous() for a,shape in zip(layer,shapes)): raise ValueError('Invalid CUDA group shape')
            if g*d*(E+1)*d>100000000: raise ValueError('CUDA weight indexing limit')
        if self.emb.shape!=(260,config.width) or self.head.shape!=(config.width,260) or self.hbias.shape!=(260,): raise ValueError('Invalid head/embedding shape')
        self.bad=torch.zeros((),device=dev,dtype=torch.int32)
        self.stream_id=torch.cuda.current_stream(dev).cuda_stream
        self.workspace={}
        self.last_state=None
        self.last_logits=None

    def buffers(self,batch):
        if not 1<=batch<=512: raise ValueError('Native CUDA batch must be 1..512')
        g,d=self.g,self.d; E=self.edges[0].shape[1]
        if g*batch*(E+1)*d>100000000: raise ValueError('Native CUDA workspace indexing limit')
        # Keep one reusable scratch allocation for the current batch shape.
        if batch not in self.workspace:
            self.workspace.clear()
            scratch=g*batch*(2*d+(E+1)*d+9+d)*4+g*batch
            if scratch>torch.cuda.mem_get_info(self.device)[0]: raise MemoryError("Insufficient free VRAM for CUDA scratch")
            def buf(shape,dtype=torch.float32): return torch.empty(shape,device=self.device,dtype=dtype)
            self.workspace[batch]=(buf((g,batch,d)),buf((g,batch,d)),buf((g,batch),torch.uint8),buf((g,batch,(E+1)*d)),buf((g,batch,9)),buf((g,batch,d)))
        return self.workspace[batch]

    @torch.no_grad()
    def step(self,ids,y,valid,target,probs,soft,state,alpha,update):
        g,d=self.g,self.d;batch=len(ids)
        for a,shape,dtype in zip((ids,y,valid,target,probs,soft),((batch,),)*4+((batch,260),(batch,)),(torch.int64,torch.int64,torch.bool,torch.bool,torch.float32,torch.bool)):
            if a.device!=self.device or tuple(a.shape)!=shape or a.dtype!=dtype: raise ValueError('Invalid CUDA input layout')
        if len(state)!=len(self.layers) or any(a.device!=self.device or a.dtype!=torch.float32 or tuple(a.shape)!=(g,batch,d) or not a.is_contiguous() for a in state): raise ValueError('Invalid CUDA state layout')
        with torch.cuda.device(self.device):
            stream=torch.cuda.current_stream(self.device)
            if stream.cuda_stream!=self.stream_id: raise RuntimeError("NativeCUDA engine is bound to its creation stream")
            ids,y,valid,target=(v.contiguous() for v in (ids,y,valid,target))
            out,credit,active,q,err,delta=self.buffers(batch)
            x=self.emb[ids].reshape(batch,g,d).transpose(0,1).contiguous()
            # External calls are queued on the current Torch stream; keep allocations
            # alive on that stream even if a different stream created them.
            for v in (ids,y,valid,target,x,out,credit,active,q,err,delta,*state):v.record_stream(stream)
            for l,(w,b,p,cb) in enumerate(self.layers):
                edges=self.edges[l]; reverse=self.reverse[l]
                args=(x,out,state[l],w,b,p,cb,edges,y,valid,target,credit,active,q,err,delta,*reverse,self.bad)
                for v in args:v.record_stream(stream)
                status=self.lib.vcat_cuda_layer(g,batch,d,edges.shape[1],self.c.active_groups,int(update),int(l==0),self.eta,self.mu,*(v.data_ptr() for v in args),stream.cuda_stream)
                if status: raise RuntimeError(f'Native CUDA layer {l} launch failed ({status}); discard in-memory epoch')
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
            self.last_state=state;self.last_logits=logits
            return logits,state

    def check(self):
        # Torch's final finite reduction synchronizes the same device.
        super().check()
        if self.bad.item(): raise FloatingPointError("Native CUDA detected nonfinite recurrent computation")
        if self.last_state is not None and not torch.stack([torch.isfinite(v).all() for v in (*self.last_state,self.last_logits)]).all().item(): raise FloatingPointError('Nonfinite CUDA state/logits; previous checkpoint preserved')

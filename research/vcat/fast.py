"""VCAT 0.2: packed eager Torch execution, fixed-topology binary Code SGD only.
No autograd, no Transformer student. Canonical SDK checkpoint interchange.
Dense batched group kernels compute inactive rows too, but mask all effects.
"""
import argparse
from dataclasses import replace
import math
import os
import time
import numpy as np
import torch
import vcat

PROGRESS = None


class Packed:
    def __init__(self, config, arrays, neighbors, device='cpu', eta=.03, mu=.03):
        c=self.c=config
        if not (c.vocab_size==260 and c.external_tokenizer_sha256 is None and c.dtype=='float32' and c.local_rule=='code_sgd' and c.code_mode=='binary' and c.context_code_size==0 and c.max_reason_steps==1 and c.frozen_topology and not c.usage_balance and not c.memory.enabled):
            raise ValueError('Packed path requires fixed topology, FP32 binary Code SGD, one reasoning step, no APMU or usage balance')
        self.device=torch.device(device); self.eta=eta; self.mu=mu
        self.updates=0
        self.g=c.groups; self.d=c.width//c.groups
        if len(neighbors)!=c.layers or any(len(layer)!=self.g or any(len(e)!=len(neighbors[0][0]) for e in layer) for layer in neighbors):
            raise ValueError('Uniform topology required')
        self.edges=[torch.tensor(layer,device=self.device,dtype=torch.long) for layer in neighbors]
        def tensor(x): return torch.as_tensor(x,device=self.device,dtype=torch.float32).clone()
        self.emb=tensor(arrays['embedding']); self.head=tensor(arrays['head.weight']); self.hbias=tensor(arrays['head.bias'])
        self.layers=[]
        for l in range(c.layers):
            self.layers.append([torch.stack([tensor(arrays[f'group.{l}.{j}.{name}']) for j in range(self.g)]) for name in ('weight','bias','decoder','decoder_bias')])
        ids=torch.arange(260,device=self.device,dtype=torch.long)
        shifts=torch.arange(9,device=self.device,dtype=torch.long)
        self.codes=(2*((ids[:,None]>>shifts)&1)-1).float()

    def state(self,b):
        return [torch.zeros((self.g,b,self.d),device=self.device) for _ in self.layers]

    @torch.no_grad()
    def step(self, ids, y, valid, target, probs, soft, state, alpha, update):
        # x and recurrent state [G,B,D], local q [G,B,(degree+1)*D].
        g,d=self.g,self.d; batch=len(ids)
        x=self.emb[ids].reshape(batch,g,d).transpose(0,1)
        mask=target[None,:,None]; vmask=valid[None,:,None]
        codes=self.codes[y][None,:,:]
        credit=None; changes=[]; n=target.sum().clamp_min(1)
        for l,(w,b,p,cb) in enumerate(self.layers):
            old=state[l]
            score=(x.square().mean(-1)+1e-8).sqrt()+.25*((x-old).square().mean(-1)+1e-8).sqrt()
            if self.c.active_groups==g:
                active=torch.ones_like(score,dtype=torch.bool)
            else:
                chosen=score.argsort(dim=0,descending=True,stable=True)[:self.c.active_groups]
                active=torch.zeros_like(score,dtype=torch.bool).scatter_(0,chosen,True)
            active=active[:,:,None]&vmask
            eidx=self.edges[l]
            incoming=x[eidx].permute(0,2,1,3).reshape(g,batch,-1)
            q=torch.cat((incoming,old),dim=-1)
            h=(torch.bmm(q,w.transpose(1,2))+b[:,None,:]).tanh()
            state[l]=torch.where(active,h,old)
            x=x+torch.where(active,.5*h,0.)
            if update:
                m=(active&mask).to(h.dtype)
                count=m.sum(dim=1,keepdim=True).clamp_min(1)
                err=(codes-torch.bmm(h,p)-cb[:,None,:])*m
                delta=torch.bmm(err,p.transpose(1,2))*(1-h.square())
                if l==0:
                    # Original first-layer embedding credit, using old group weights.
                    raw=torch.bmm(delta,w[:,:,:incoming.shape[-1]]).reshape(g,batch,-1,d)
                    credit=torch.zeros((g,batch,d),device=self.device)
                    for k in range(eidx.shape[1]):
                        credit.index_add_(0,eidx[:,k],raw[:,:,k,:])
                changes.append((self.eta*torch.bmm(delta.transpose(1,2),q)/count,
                                self.eta*delta.sum(1)/count[:,0,:],
                                self.mu*torch.bmm(h.transpose(1,2),err)/count,
                                self.mu*err.sum(1)/count[:,0,:]))
        features=x.transpose(0,1).reshape(batch,-1)
        logits=features@self.head+self.hbias
        logits=torch.where(valid[:,None],logits,0.)
        if update:
            desired=torch.zeros_like(logits).scatter_(1,y[:,None],1.)
            strength=(soft&target).float()[:,None]*alpha
            desired=desired*(1-strength)+probs*strength
            error=(desired-logits.softmax(-1))*target[:,None]
            dw=.03*(features.T@error)/n; db=.03*error.sum(0)/n
            rows=credit.transpose(0,1).reshape(batch,-1)*target[:,None]
            sums=torch.zeros_like(self.emb).index_add_(0,ids,rows)
            counts=torch.zeros(260,device=self.device).index_add_(0,ids,target.float())
            mean=sums/counts.clamp_min(1)[:,None]
            mean=mean/mean.norm(dim=1,keepdim=True).clamp_min(1.)
            for layer,delta in zip(self.layers,changes):
                for p,dp in zip(layer,delta): p.add_(dp)
            self.emb.add_(.01*mean); self.head.add_(dw); self.hbias.add_(db)
            self.updates+=1
        return logits,state

    def arrays(self):
        result={'embedding':self.emb,'head.weight':self.head,'head.bias':self.hbias}
        for l,layer in enumerate(self.layers):
            for name,packed in zip(('weight','bias','decoder','decoder_bias'),layer):
                for j in range(self.g): result[f'group.{l}.{j}.{name}']=packed[j]
        return result

    def check(self):
        flags=[torch.isfinite(p).all() for p in [self.emb,self.head,self.hbias]+[p for layer in self.layers for p in layer]]
        if not torch.stack(flags).all().item(): raise FloatingPointError('Nonfinite packed weights; previous checkpoint remains intact')


def run_packed(engine,rows,batch,alpha,training,log_every=100):
    started=time.perf_counter(); total=soft_count=ticks=0
    expected=sum(len(ids)-1-start for ids,_,start in rows)
    last_emit=started
    if PROGRESS: PROGRESS(engine, training, 0, expected, 0, 0., 0., 0.)
    loss=torch.zeros((),device=engine.device,dtype=torch.float64); correct=torch.zeros((),device=engine.device,dtype=torch.long)
    for start in range(0,len(rows),batch):
        # One H2D transfer per field per batch, not per byte.
        seq=list(vcat.batch_steps(rows[start:start+batch],batch))
        if not seq: continue
        fields=[np.stack([s[i] for s in seq]) for i in range(1,7)]
        xs,ys,vs,ts,ps,ss=[torch.from_numpy(a).to(engine.device) for a in fields]
        state=engine.state(xs.shape[1])
        for t in range(len(seq)):
            target=fields[3][t]; count=int(target.sum()); soft_count+=int((fields[5][t]&target).sum()); total+=count
            logits,state=engine.step(xs[t],ys[t],vs[t],ts[t],ps[t],ss[t],state,alpha,training and count>0)
            if count:
                logp=logits.log_softmax(-1).gather(1,ys[t,:,None]).squeeze(1)
                loss-= (logp*ts[t]).sum().double(); correct+=((logits.argmax(-1)==ys[t])&ts[t]).sum()
            ticks+=1
            if PROGRESS and time.perf_counter()-last_emit>=.5:
                last_emit=time.perf_counter()
                PROGRESS(engine,training,total,expected,ticks,loss.item(),correct.item(),last_emit-started)
            elif not PROGRESS and training and log_every and count and ticks%log_every==0:
                print(f'packed updates={engine.updates} bytes={total} CE={loss.item()/max(total,1):.4f}',flush=True)
    if not total: raise ValueError('No answer-byte transitions')
    engine.check(); ce=loss.item()/total; acc=correct.item()/total
    if not math.isfinite(ce): raise FloatingPointError('Nonfinite loss')
    seconds=time.perf_counter()-started
    if PROGRESS: PROGRESS(engine,training,total,expected,ticks,ce*total,acc*total,seconds)
    return dict(bytes=total,ce_nats=ce,perplexity=math.exp(ce),accuracy=acc,soft_boundaries=soft_count,seconds=seconds,bytes_per_second=total/max(seconds,1e-9),engine=getattr(engine,'engine_name','sparse-torch-0.3-preview' if engine.__class__.__name__=='Sparse' else 'packed-torch-0.2'),runtime_batch=batch,updates=engine.updates)


def from_sdk(model):
    kind=os.environ.get('VCAT_ENGINE','packed')
    if kind not in ('packed','sparse','native','native_cuda'): raise ValueError('VCAT_ENGINE must be packed, sparse, native or native_cuda')
    cls=Packed
    if kind=='sparse':
        from sparse import Sparse
        cls=Sparse
    elif kind=='native':
        from native_engine import NativeCPU
        cls=NativeCPU
    elif kind=='native_cuda':
        from cuda_engine import NativeCUDA
        cls=NativeCUDA
    return cls(model.config,model.parameter_arrays(),model.neighbors,model.backend.device,model.local_rule.eta,model.local_rule.mu)


def export_sdk(model,engine,version):
    from vectra.model import ModelUpdate
    if not engine.updates: return
    engine.check()
    with model._lock:
        if model.version!=version: raise RuntimeError('SDK model changed during packed run')
        # Commit through original validation; version counts logical byte steps.
        params=tuple((k,p.detach().contiguous()) for k,p in engine.arrays().items())
        model.apply_update(ModelUpdate(model,version,params,(),None))
        model._version=version+engine.updates


def fast_epoch(model,rows,batch,alpha,training,log_every=100):
    if model.backend.name!='torch': raise ValueError('Packed engine requires Torch backend')
    actual=int(os.environ.get('VCAT_RUNTIME_BATCH',batch))
    if actual<1: raise ValueError('runtime batch must be positive')
    model.config.preflight(actual,device=model.backend.device)
    version=model.version; engine=from_sdk(model)
    metrics=run_packed(engine,rows,actual,alpha,training,log_every)
    if training: export_sdk(model,engine,version)
    return metrics


def main():
    # v0.1 report/config retained exactly for checkpoint resume. Separate runtime batch.
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='train':
        if '--backend' in sys.argv and sys.argv[sys.argv.index('--backend')+1]!='torch': raise ValueError('Fast engine requires Torch')
        torch.set_num_threads(int(os.environ.get('VCAT_CPU_THREADS','2')))
        torch.backends.cuda.matmul.allow_tf32=False
        vcat.run_epoch=fast_epoch
    vcat.main()

if __name__=='__main__': main()

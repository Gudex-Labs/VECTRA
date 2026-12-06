"""VCAT 0.3f experimental variable vocabulary. Derived from VCAT 0.3c Packed; no autograd. Existing fast/native engines unchanged."""
import torch

class UnitPacked:
    def __init__(self, config, arrays, neighbors, device='cpu', eta=.03, mu=.03):
        c=self.c=config
        if not (4<=c.vocab_size<=2048 and c.dtype=='float32' and c.local_rule=='code_sgd' and c.code_mode=='binary' and c.context_code_size==0 and c.max_reason_steps==1 and c.frozen_topology and not c.usage_balance and not c.memory.enabled):
            raise ValueError('Packed path requires fixed topology, FP32 binary Code SGD, one reasoning step, no APMU or usage balance')
        self.device=torch.device(device); self.eta=eta; self.mu=mu
        self.updates=0
        self.context_head=None
        self.context=None
        self.head_lr=.03
        self.g=c.groups; self.d=c.width//c.groups
        if len(neighbors)!=c.layers or any(len(layer)!=self.g or any(len(e)!=len(neighbors[0][0]) for e in layer) for layer in neighbors):
            raise ValueError('Uniform topology required')
        self.edges=[torch.tensor(layer,device=self.device,dtype=torch.long) for layer in neighbors]
        def tensor(x): return torch.as_tensor(x,device=self.device,dtype=torch.float32).clone()
        self.emb=tensor(arrays['embedding']); self.head=tensor(arrays['head.weight']); self.hbias=tensor(arrays['head.bias'])
        self.layers=[]
        for l in range(c.layers):
            self.layers.append([torch.stack([tensor(arrays[f'group.{l}.{j}.{name}']) for j in range(self.g)]) for name in ('weight','bias','decoder','decoder_bias')])
        ids=torch.arange(c.vocab_size,device=self.device,dtype=torch.long)
        shifts=torch.arange((c.vocab_size-1).bit_length(),device=self.device,dtype=torch.long)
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
        if self.context_head is not None:
            logits=logits+self.context@self.context_head
        logits=torch.where(valid[:,None],logits,0.)
        if update:
            desired=torch.zeros_like(logits).scatter_(1,y[:,None],1.)
            strength=(soft&target).float()[:,None]*alpha
            desired=desired*(1-strength)+probs*strength
            error=(desired-logits.softmax(-1))*target[:,None]
            dw=self.head_lr*(features.T@error)/n; db=self.head_lr*error.sum(0)/n
            if self.context_head is not None: self.context_head.add_(self.head_lr*(self.context.T@error)/n)
            rows=credit.transpose(0,1).reshape(batch,-1)*target[:,None]
            sums=torch.zeros_like(self.emb).index_add_(0,ids,rows)
            counts=torch.zeros(self.c.vocab_size,device=self.device).index_add_(0,ids,target.float())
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
        if self.context_head is not None: flags.append(torch.isfinite(self.context_head).all())
        if not torch.stack(flags).all().item(): raise FloatingPointError('Nonfinite packed weights; previous checkpoint remains intact')


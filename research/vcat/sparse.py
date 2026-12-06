"""VCAT 0.3 experimental active-row Torch path (not fused CUDA)."""
import torch
from fast import Packed

class Sparse(Packed):
    @torch.no_grad()
    def step(self, ids,y,valid,target,probs,soft,state,alpha,update):
        g,d=self.g,self.d; batch=len(ids)
        x=self.emb[ids].reshape(batch,g,d).transpose(0,1)
        codes=self.codes[y]; credit=torch.zeros_like(x); changes=[]
        for l,(w,b,p,cb) in enumerate(self.layers):
            old=state[l]; score=(x.square().mean(-1)+1e-8).sqrt()+.25*((x-old).square().mean(-1)+1e-8).sqrt()
            chosen=score.argsort(dim=0,descending=True,stable=True)[:self.c.active_groups]
            active=torch.zeros_like(score,dtype=torch.bool).scatter_(0,chosen,True)&valid[None,:]
            out=x.clone(); next_state=old.clone(); pending=[]
            for j in range(g):
                rows=active[j].nonzero(as_tuple=True)[0]
                if not rows.numel(): continue
                edges=self.edges[l][j]
                incoming=x[edges[:,None],rows[None,:]].transpose(0,1).reshape(len(rows),-1)
                q=torch.cat((incoming,old[j,rows]),dim=-1)
                h=(q@w[j].T+b[j]).tanh()
                next_state[j,rows]=h; out[j,rows]+=.5*h
                if not update: continue
                mask=target[rows]; rows=rows[mask]; q=q[mask]; h=h[mask]
                if not rows.numel(): continue
                err=codes[rows]-h@p[j]-cb[j]; delta=(err@p[j].T)*(1-h.square()); n=len(rows)
                if l==0:
                    raw=(delta@w[j,:,:incoming.shape[-1]]).reshape(n,-1,d)
                    for k in range(edges.numel()):
                        # index_add avoids host scalar conversion on CUDA.
                        credit.index_put_((edges[k].expand_as(rows),rows),raw[:,k,:],accumulate=True)
                pending.append((j,self.eta*(delta.T@q)/n,self.eta*delta.mean(0),self.mu*(h.T@err)/n,self.mu*err.mean(0)))
            state[l]=next_state; x=out; changes.append(pending)
        features=x.transpose(0,1).reshape(batch,-1); logits=features@self.head+self.hbias
        logits=torch.where(valid[:,None],logits,0.)
        if update:
            desired=torch.zeros_like(logits).scatter_(1,y[:,None],1.); strength=(soft&target).float()[:,None]*alpha
            error=(desired*(1-strength)+probs*strength-logits.softmax(-1))*target[:,None]; n=target.sum().clamp_min(1)
            dw=.03*(features.T@error)/n; db=.03*error.sum(0)/n
            sums=torch.zeros_like(self.emb).index_add_(0,ids,credit.transpose(0,1).reshape(batch,-1)*target[:,None])
            counts=torch.zeros(260,device=self.device).index_add_(0,ids,target.float())
            mean=sums/counts.clamp_min(1)[:,None]; mean=mean/mean.norm(dim=1,keepdim=True).clamp_min(1.)
            for layer,pending in zip(self.layers,changes):
                for j,*deltas in pending:
                    for param,delta in zip(layer,deltas): param[j].add_(delta)
            self.emb.add_(.01*mean); self.head.add_(dw); self.hbias.add_(db); self.updates+=1
        return logits,state

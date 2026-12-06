"""VCAT 0.3e: trainable diagonal recurrent sidecar, forward eligibility traces.
Frozen VECTRA core, local readout error, no autograd/BPTT. Experimental FP32 CPU.
"""
import argparse,json,time,math
from pathlib import Path
import numpy as np
import context_memory as cm
import vcat
V=260
FORMAT='vcat-recurrent-credit-0.3e'

class Recurrent:
    def __init__(self,dim=128,seed=43):
        if not 16<=dim<=512: raise ValueError('dim must be 16..512')
        self.dim=dim; self.seed=seed
        rng=np.random.default_rng(seed)
        self.table=rng.choice(np.array([-1.,1.],np.float32),size=(V,dim))
        self.a=np.tile(np.array([.12,.45,.75,.94],np.float32),int(np.ceil(dim/4)))[:dim].copy()
        self.g=np.ones(dim,np.float32)
        self.w=np.zeros((2,dim,V),np.float32)
        self.b=np.zeros(V,np.float32)
        self.scale=np.float32(1/np.sqrt(dim))
    def state(self,n): return tuple(np.zeros((n,self.dim),np.float32) for _ in range(3))
    def step(self,ids,state,mask=None):
        h,ea,eg=state; x=self.table[ids]; a=self.a; g=self.g
        # h'=a*h+(1-a)*g*x, exact forward derivatives w.r.t. own a,g.
        result=(a*h+(1-a)*g*x, a*ea+h-g*x, a*eg+(1-a)*x)
        if mask is not None: result=tuple(np.where(mask[:,None],new,old) for new,old in zip(result,state))
        return result
    def encode(self,prompts):
        # Raw prompt, no answer or label-derived feature; no formatting suffix to erase query.
        seq=[[4+b for b in p.encode('utf-8')] for p in prompts]; state=self.state(len(seq))
        for t in range(max(map(len,seq),default=0)):
            ids=np.array([s[t] if t<len(s) else 0 for s in seq]); mask=np.array([t<len(s) for s in seq]); state=self.step(ids,state,mask)
        return state
    def logits(self,z,p,h): return z+(p*self.scale)@self.w[0]+(h*self.scale)@self.w[1]+self.b
    def check(self):
        if not all(np.isfinite(x).all() for x in (self.a,self.g,self.w,self.b)): raise FloatingPointError('Nonfinite recurrent sidecar')
        if (self.a<.01).any() or (self.a>.995).any() or (self.g<.1).any() or (self.g>3).any(): raise ValueError('Invalid recurrence')
    def save(self,path,base_hash):
        self.check(); path=Path(path);tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f: np.savez_compressed(f,format=FORMAT,base_sha256=base_hash,seed=self.seed,a=self.a,g=self.g,w=self.w,b=self.b)
        tmp.replace(path)
    @classmethod
    def load(cls,path,base_hash):
        with np.load(path,allow_pickle=False) as f:
            if str(f['format'])!=FORMAT or str(f['base_sha256'])!=base_hash:raise ValueError('Sidecar/base mismatch')
            m=cls(len(f['a']),int(f['seed']))
            for k in ('a','g','w','b'):
                a=f[k]; dest=getattr(m,k)
                if a.shape!=dest.shape or a.dtype!=dest.dtype:raise ValueError('Invalid weight layout')
                dest[:]=a
            m.check();return m

def cache(core,rows):
    if any(len(r['prompt'].encode('utf-8'))>4096 or len(r['answer'].encode('utf-8'))>4096 for r in rows):raise ValueError('Preview supports at most 4096 bytes per prompt/answer')
    size=sum(len(r['answer'].encode('utf-8'))+1 for r in rows)*(V*4+8)
    if size>128*1024**2:raise ValueError('Frozen logits cache exceeds 128 MiB')
    out=[]
    for i,r in enumerate(rows):
        z,y=cm.record_logits(core,r['prompt'],r['answer'],r.get('terminated',True));out.append((r['prompt'],z,y))
        if (i+1)%32==0:print(f'Cache {i+1}/{len(rows)}',flush=True)
    return out

def batch_run(m,items,lr=0.,credit_lr=0.):
    # Frozen parameters within mini-batch; traces propagated forward only.
    n=len(items); p,pa,pg=m.encode([x[0] for x in items]); state=m.state(n)
    dw=np.zeros_like(m.w); db=np.zeros_like(m.b); da=np.zeros_like(m.a); dg=np.zeros_like(m.g)
    pc=np.zeros_like(p); total=correct=first=0; loss=fl=0.
    for t in range(max(len(x[2]) for x in items)):
        idx=np.array([i for i,x in enumerate(items) if t<len(x[2])]); z=np.stack([items[i][1][t] for i in idx]); y=np.array([items[i][2][t] for i in idx]); h,ea,eg=state
        logits=m.logits(z,p[idx],h[idx]); lp=cm.logp(logits); err=np.exp(lp); err[np.arange(len(y)),y]-=1
        loss-=float(lp[np.arange(len(y)),y].sum()); good=int((logits.argmax(1)==y).sum());correct+=good;total+=len(y)
        if t==0: first=good;fl=loss
        if lr:
            dw[0]+=(p[idx]*m.scale).T@err; dw[1]+=(h[idx]*m.scale).T@err; db+=err.sum(0)
            # Error is local to sidecar readout; exact eligibility for diagonal recurrence.
            pc[idx]+=(err@m.w[0].T)*m.scale
            hc=(err@m.w[1].T)*m.scale
            da+=(hc*ea[idx]).sum(0);dg+=(hc*eg[idx]).sum(0)
        ids=np.zeros(n,np.int64);ids[idx]=y; mask=np.zeros(n,bool);mask[idx]=True
        state=m.step(ids,state,mask)
    if lr:
        da+=(pc*pa).sum(0);dg+=(pc*pg).sum(0)
        m.w-=lr*dw/total;m.b-=lr*db/total
        m.a[:]=np.clip(m.a-credit_lr*np.clip(da/total,-1,1),.01,.995)
        m.g[:]=np.clip(m.g-credit_lr*np.clip(dg/total,-1,1),.1,3.)
        m.check()
    return loss,total,correct,first,fl

def epoch(m,items,batch,lr=0.,credit_lr=0.,rng=None):
    order=np.arange(len(items)) if rng is None else rng.permutation(len(items)); loss=total=correct=first=fl=0
    for i in range(0,len(order),batch):
        a,b,c,d,e=batch_run(m,[items[j] for j in order[i:i+batch]],lr,credit_lr);loss+=a;total+=b;correct+=c;first+=d;fl+=e
    return dict(ce=loss/total,accuracy=correct/total,first_byte_accuracy=first/len(items),first_byte_ce=fl/len(items),bytes=total)

def fit(core,rows,dim,seed,epochs,batch,lr,credit_lr,out=None,base_hash='fixture'):
    if len({r['prompt'] for r in rows})!=len(rows) or any(r['split'] not in ('train','val','test') or not r['answer'] for r in rows):raise ValueError('Invalid rows')
    tr=cache(core,[r for r in rows if r['split']=='train']); va=cache(core,[r for r in rows if r['split']=='val'])
    if not tr or not va:raise ValueError('Need train and val')
    m=Recurrent(dim,seed);rng=np.random.default_rng(seed);best=epoch(m,va,batch)['ce']; hist=[]; best_epoch=0
    if out: m.save(out/'best.recurrent.npz',base_hash)
    snapshot=[x.copy() for x in (m.a,m.g,m.w,m.b)]
    for i in range(1,epochs+1):
        t=time.perf_counter(); train=epoch(m,tr,batch,lr,credit_lr,rng);val=epoch(m,va,batch);hist.append(dict(epoch=i,train=train,validation=val))
        if val['ce']<best:
            best=val['ce'];best_epoch=i;snapshot=[x.copy() for x in (m.a,m.g,m.w,m.b)]
            if out:m.save(out/'best.recurrent.npz',base_hash)
        print(f'Epoch {i}/{epochs} | train CE {train["ce"]:.4f} | val CE {val["ce"]:.4f} | first {val["first_byte_accuracy"]:.1%} | best {best_epoch} | {time.perf_counter()-t:.2f}s',flush=True)
    if out:m.save(out/'last.recurrent.npz',base_hash)
    for x,s in zip((m.a,m.g,m.w,m.b),snapshot):x[:]=s
    return m,dict(best_epoch=best_epoch,history=hist,decay_change=float(np.max(np.abs(m.a-Recurrent(dim,seed).a))))

def generate(core,m,prompt,max_new=120):
    if not 1<=max_new<=4096:raise ValueError('max-new must be 1..4096')
    z,s=cm.prompt_state(core,prompt);p=m.encode([prompt])[0];h=m.state(1);raw=bytearray()
    for _ in range(max_new):
        logits=m.logits(z[None,:],p,h[0])[0];logits[[0,1,3]]=-np.inf;y=int(logits.argmax())
        if y==2:break
        raw.append(y-4);h=m.step(np.array([y]),h);z,s=core.step(y,s)
    return raw.decode('utf-8',errors='replace')

def evaluate(core,m,rows,batch=8):
    if len(rows)<2:raise ValueError('Need at least two rows')
    zero=Recurrent(m.dim,m.seed);report={}
    for name,prompts in [('correct',[r['prompt'] for r in rows]),('shuffled',[rows[(i+1)%len(rows)]['prompt'] for i in range(len(rows))]),('empty',['']*len(rows))]:
        items=cache(core,[dict(r,prompt=p) for r,p in zip(rows,prompts)])
        report[name]={'baseline':epoch(zero,items,batch),'recurrent':epoch(m,items,batch)}
    if all('counterfactual_prompt' in r for r in rows):
        items=cache(core,[dict(r,prompt=r['counterfactual_prompt']) for r in rows]); alt=cache(core,[dict(r,prompt=r['counterfactual_prompt'],answer=r['counterfactual_answer']) for r in rows])
        report['reversed_original_target']={'baseline':epoch(zero,items,batch),'recurrent':epoch(m,items,batch)}
        report['reversed_correct_target']={'baseline':epoch(zero,alt,batch),'recurrent':epoch(m,alt,batch)}
        both=0
        for r in rows:
            a=generate(core,m,r['prompt']);b=generate(core,m,r['counterfactual_prompt']);both+=int(a==r['answer'] and b==r['counterfactual_answer'])
        report['both_exact_sequence_accuracy']=both/len(rows)
    report['samples']=[dict(prompt=r['prompt'],reference=r['answer'],baseline=generate(core,zero,r['prompt']),recurrent=generate(core,m,r['prompt'])) for r in rows[:5]]
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    for cmd in ('train','evaluate','chat'):
        q=s.add_parser(cmd);q.add_argument('--checkpoint',required=True)
        if cmd=='train':
            q.add_argument('--data',required=True);q.add_argument('--out',required=True);q.add_argument('--epochs',type=int,default=60);q.add_argument('--batch',type=int,default=8);q.add_argument('--dim',type=int,default=128);q.add_argument('--seed',type=int,default=43);q.add_argument('--lr',type=float,default=2.);q.add_argument('--credit-lr',type=float,default=.1)
        else:
            q.add_argument('--memory',required=True)
            if cmd=='evaluate':q.add_argument('--data',required=True);q.add_argument('--split',choices=['val','test'],default='test');q.add_argument('--out',required=True)
            else:q.add_argument('--prompt',required=True);q.add_argument('--max-new',type=int,default=120)
    a=p.parse_args();core=cm.SDKCore(a.checkpoint);h=cm.digest(a.checkpoint)
    if a.command=='train':
        if not 1<=a.epochs<=1000 or not 1<=a.batch<=64 or not 0<a.lr<=10 or not 0<=a.credit_lr<=2:raise ValueError('Invalid settings')
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        if (out/'best.recurrent.npz').exists():raise FileExistsError('Choose new run directory')
        m,r=fit(core,vcat.read_jsonl(a.data),a.dim,a.seed,a.epochs,a.batch,a.lr,a.credit_lr,out,h);vcat.save_report(out/'report.json',dict(r,base_sha256=h,dataset_sha256=cm.digest(a.data),dim=a.dim,seed=a.seed,lr=a.lr,credit_lr=a.credit_lr,batch=a.batch))
    else:
        m=Recurrent.load(a.memory,h)
        if a.command=='chat': print(generate(core,m,a.prompt,a.max_new))
        else:
            rows=[r for r in vcat.read_jsonl(a.data) if r['split']==a.split];r=evaluate(core,m,rows);vcat.save_report(Path(a.out),r);print(json.dumps(r,ensure_ascii=False,indent=2))
if __name__=='__main__':main()

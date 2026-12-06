"""VCAT 0.3d: frozen recurrent core + persistent prompt memory, local readout.
No autograd, no retrieval, no special handling of probe labels. Experimental sidecar.
"""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import vcat

VOCAB=260
FORMAT='vcat-context-memory-0.3d'

def sketch(prompt,dim=512):
    """Fixed byte histogram + signed hashed byte 2/3-grams, independent of answers."""
    if not 512<=dim<=4096: raise ValueError('memory dimension must be 512..4096')
    raw=prompt.encode('utf-8'); x=np.zeros(dim,np.float32)
    for b in raw: x[b]+=1
    # Preserve rare discriminative bytes, don't let repeated formatting dominate.
    x[:256]=np.sqrt(x[:256]); n=np.linalg.norm(x[:256])
    if n: x[:256]/=n
    for k in (2,3):
        for i in range(len(raw)-k+1):
            h=int.from_bytes(hashlib.blake2s(raw[i:i+k],digest_size=4).digest(),'little')
            x[256+h%(dim-256)]+=(1 if h&0x80000000 else -1)
    x[256:]=np.sign(x[256:])*np.sqrt(np.abs(x[256:])); n=np.linalg.norm(x[256:])
    if n:x[256:]*=.35/n
    return x

def logp(z):
    z=z-z.max(-1,keepdims=True); return z-np.log(np.exp(z).sum(-1,keepdims=True))

class Memory:
    def __init__(self,dim=512):
        if not 512<=dim<=4096: raise ValueError('memory dimension must be 512..4096')
        self.w=np.zeros((2,dim,VOCAB),np.float32)
    def logits(self,z,x,phase):
        return z+x@self.w[phase]
    def update(self,z,x,phase,y,lr):
        # Local delta rule at readout; no differentiation through recurrent core.
        p=np.exp(logp(self.logits(z,x,phase))); p[np.arange(len(y)),y]-=1
        self.w[phase]-=lr*(x.T@p)/len(y)
    def save(self,path,base_hash):
        if not np.isfinite(self.w).all():raise FloatingPointError('nonfinite memory')
        path=Path(path); tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,w=self.w,format=FORMAT,base_sha256=base_hash)
        tmp.replace(path)
    @classmethod
    def load(cls,path,base_hash):
        with np.load(path,allow_pickle=False) as f:
            if str(f['format'])!=FORMAT or str(f['base_sha256'])!=base_hash:raise ValueError('Sidecar format or base checkpoint hash mismatch')
            w=f['w'];
            if w.ndim!=3 or w.shape[0]!=2 or not 512<=w.shape[1]<=4096 or w.shape[2]!=VOCAB or w.dtype!=np.float32 or not np.isfinite(w).all():raise ValueError('Invalid memory weights')
            obj=cls(w.shape[1]); obj.w[:]=w; return obj

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

class SDKCore:
    def __init__(self,path):
        from vectra import VectraModel
        self.model=VectraModel.load_checkpoint(path,backend='numpy')
        if self.model.config.vocab_size!=VOCAB or self.model.config.external_tokenizer_sha256 is not None:raise ValueError('byte vocabulary required')
    def initial(self):return self.model.initial_state(1)
    def step(self,token,state):
        z,s,_=self.model.forward_step([int(token)],state);return np.asarray(z[0],np.float32),s

def prompt_state(core,prompt):
    state=core.initial(); z=None
    for token in [1]+[4+b for b in vcat.prefix(prompt).encode('utf-8')]: z,state=core.step(token,state)
    return z,state

def record_logits(core,prompt,answer,terminated=True):
    z,s=prompt_state(core,prompt); labels=[4+b for b in answer.encode('utf-8')]+([2] if terminated else [])
    logits=[]
    for i,y in enumerate(labels):
        logits.append(z.copy())
        if i+1<len(labels):z,s=core.step(y,s)
    return np.stack(logits),np.array(labels,np.int64)

def prepare(core,rows,dim):
    items=[]
    for i,r in enumerate(rows):
        z,y=record_logits(core,r['prompt'],r['answer'],r.get('terminated',True));items.append((sketch(r['prompt'],dim),z,y))
        if (i+1)%32==0: print(f'Cache {i+1}/{len(rows)}',flush=True)
    return items

def metrics(memory,items):
    loss=correct=n=first=0; firstloss=0.
    for x,z,y in items:
        zz=z.copy();zz[0]+=x@memory.w[0];zz[1:]+=x@memory.w[1];p=logp(zz)
        loss-=float(p[np.arange(len(y)),y].sum());correct+=int((zz.argmax(1)==y).sum());n+=len(y);first+=int(zz[0].argmax()==y[0]);firstloss-=float(p[0,y[0]])
    return dict(ce=loss/n,accuracy=correct/n,first_byte_accuracy=first/len(items),first_byte_ce=firstloss/len(items),bytes=n)

def fit_epoch(memory,items,rng,lr,batch):
    # First and continuation heads trained separately so EOS doesn't dominate first-byte learning.
    # No answer information in memory; continuation features use teacher-forced base logits only.
    order=rng.permutation(len(items))
    for start in range(0,len(order),batch):
        group=[items[i] for i in order[start:start+batch]]
        for phase in (0,1):
            xs=[];errors=[];count=0
            for x,z,y in group:
                sl=slice(0,1) if phase==0 else slice(1,None)
                yy=y[sl]
                if len(yy):
                    p=np.exp(logp(z[sl]+x@memory.w[phase]));p[np.arange(len(yy)),yy]-=1
                    xs.append(x);errors.append(p.sum(axis=0));count+=len(yy)
            if count:memory.w[phase]-=lr*(np.stack(xs).T@np.stack(errors))/count

def train(a):
    rows=vcat.read_jsonl(a.data)
    if len({r['prompt'] for r in rows})!=len(rows) or any(r['split'] not in ('train','val') or not r['answer'] for r in rows):raise ValueError('Invalid dataset')
    if not 1<=a.epochs<=10000 or not 1<=a.batch<=256 or not 0<a.lr<=10:raise ValueError('Invalid training settings')
    dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'report.json').exists():raise FileExistsError('Choose new run directory')
    base_hash=digest(a.checkpoint);core=SDKCore(a.checkpoint);mem=Memory(a.dim)
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val']
    if not tr or not va:raise ValueError('Need training and validation rows')
    # Bound the experiment cache (float32 logits + int64 targets); no unbounded large-corpus allocation.
    size=sum(len(r['answer'].encode('utf-8'))+1 for r in rows)*(VOCAB*4+8)+len(rows)*a.dim*4
    if size>256*1024**2:raise ValueError('Cache exceeds 256 MiB; split corpus for this preview')
    print('Caching frozen core logits',flush=True); tr=prepare(core,tr,a.dim);va=prepare(core,va,a.dim)
    hist=[dict(epoch=0,validation=metrics(mem,va))];best=hist[0]['validation']['ce'];best_epoch=0
    mem.save(dest/'best.memory.npz',base_hash);rng=np.random.default_rng(a.seed)
    for i in range(1,a.epochs+1):
        t=time.perf_counter();fit_epoch(mem,tr,rng,a.lr,a.batch);m=metrics(mem,va);hist.append(dict(epoch=i,validation=m))
        if m['ce']<best:best=m['ce'];best_epoch=i;mem.save(dest/'best.memory.npz',base_hash)
        print(f'Epoch {i}/{a.epochs} CE {m["ce"]:.5f} | first CE {m["first_byte_ce"]:.5f} | first acc {m["first_byte_accuracy"]:.1%} | best {best_epoch} | {time.perf_counter()-t:.2f}s',flush=True)
        vcat.save_report(dest/'report.json',dict(format=FORMAT,base_sha256=base_hash,dataset_sha256=digest(a.data),dimension=a.dim,lr=a.lr,batch=a.batch,seed=a.seed,best_epoch=best_epoch,history=hist))
    mem.save(dest/'last.memory.npz',base_hash)

def probe_metrics(core,mem,rows):
    import context_probe as cp
    keys=list(cp.MAP); digits=[4+ord(v) for v in cp.MAP.values()]; sums={mode:dict(ce=0.,correct=0,restricted=0) for mode in ('correct','counterfactual','empty')};changed=both=0
    for r in rows:
        k=r['probe_key'];other=keys[(keys.index(k)+1)%len(keys)];y=4+ord(r['answer']);other_y=4+ord(cp.MAP[other]);guesses={}
        for mode,prompt in [('correct',r['prompt']),('counterfactual',r['template'].format(other)),('empty','')]:
            z,_=prompt_state(core,prompt);z=mem.logits(z,sketch(prompt,mem.w.shape[1]),0);p=logp(z);g=digits[int(z[digits].argmax())];guesses[mode]=g
            sums[mode]['ce']-=float(p[y]);sums[mode]['correct']+=int(z.argmax()==y);sums[mode]['restricted']+=int(g==y)
        changed+=guesses['correct']!=guesses['counterfactual'];both+=guesses['correct']==y and guesses['counterfactual']==other_y
    n=len(rows);m={k:dict(first_byte_ce=v['ce']/n,full_vocab_accuracy=v['correct']/n,restricted_accuracy=v['restricted']/n) for k,v in sums.items()}
    return dict(records=n,metrics=m,condition_gap=m['counterfactual']['first_byte_ce']-m['correct']['first_byte_ce'],prediction_change=changed/n,both_counterfactual_correct=both/n)

def stress_rows():
    import context_probe as cp
    templates=['Введён знак {}. Верни число.','Укажи число для обозначения {}.','Получена метка {}. Какой результат?','Сопоставь символу {} его цифру.']
    return [dict(prompt=t.format(k),answer=v,probe_key=k,template=t) for t in templates for k,v in cp.MAP.items()]

def probe(a):
    import context_probe as cp
    rows=vcat.read_jsonl(a.data);cp.check_data(rows);rows=[r for r in rows if r['split']=='val'];core=SDKCore(a.checkpoint);mem=Memory.load(a.memory,digest(a.checkpoint));zero=Memory(mem.w.shape[1]);report=dict(baseline=probe_metrics(core,zero,rows),memory=probe_metrics(core,mem,rows),stress_baseline=probe_metrics(core,zero,stress_rows()),stress_memory=probe_metrics(core,mem,stress_rows()));vcat.save_report(Path(a.out),report);print(json.dumps(report,ensure_ascii=False,indent=2))

def generate(core,mem,prompt,max_new=100,temperature=0.,seed=43):
    x=sketch(prompt,mem.w.shape[1]);z,state=prompt_state(core,prompt);rng=np.random.default_rng(seed);raw=bytearray()
    if not 1<=max_new<=4096 or not 0<=temperature<=5:raise ValueError('Invalid generation settings')
    for i in range(max_new):
        logits=mem.logits(z,x,int(i>0));logits[[0,1,3]]=-np.inf
        if temperature==0:token=int(logits.argmax())
        else:token=int(rng.choice(VOCAB,p=np.exp(logp(logits.astype(np.float64)/temperature))))
        if token==2:break
        raw.append(token-4);z,state=core.step(token,state)
    return raw.decode('utf-8',errors='replace')

def chat(a):
    core=SDKCore(a.checkpoint);mem=Memory.load(a.memory,digest(a.checkpoint));print(generate(core,mem,a.prompt,a.max_new,a.temperature,a.seed))

def language_eval(a):
    core=SDKCore(a.checkpoint);mem=Memory.load(a.memory,digest(a.checkpoint));zero=Memory(mem.w.shape[1]);rows=[r for r in vcat.read_jsonl(a.data) if r['split']=='val']
    if len(rows)<2:raise ValueError('Need >=2 validation records')
    items={k:[] for k in ('correct','shuffled','empty')}
    for i,r in enumerate(rows):
        for k,prompt in [('correct',r['prompt']),('shuffled',rows[(i+1)%len(rows)]['prompt']),('empty','')]:
            z,y=record_logits(core,prompt,r['answer'],r.get('terminated',True));items[k].append((sketch(prompt,mem.w.shape[1]),z,y))
        print(f'Language conditioning {i+1}/{len(rows)}',flush=True)
    report=dict(records=len(rows),baseline={k:metrics(zero,v) for k,v in items.items()},memory={k:metrics(mem,v) for k,v in items.items()},samples=[dict(prompt=r['prompt'],reference=r['answer'],baseline=generate(core,zero,r['prompt'],a.max_new),memory=generate(core,mem,r['prompt'],a.max_new)) for r in rows[:a.samples]])
    vcat.save_report(Path(a.out),report);print(json.dumps(report,ensure_ascii=False,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    for cmd in ('train','probe','chat','language_eval'):
        q=s.add_parser(cmd);q.add_argument('--checkpoint',required=True)
        if cmd=='train':
            q.add_argument('--data',required=True);q.add_argument('--out',required=True);q.add_argument('--epochs',type=int,default=100);q.add_argument('--batch',type=int,default=8);q.add_argument('--lr',type=float,default=2.);q.add_argument('--dim',type=int,default=512);q.add_argument('--seed',type=int,default=43)
        else:
            q.add_argument('--memory',required=True)
            if cmd=='language_eval':
                q.add_argument('--data',required=True);q.add_argument('--out',required=True);q.add_argument('--samples',type=int,default=5);q.add_argument('--max-new',type=int,default=100)
            elif cmd=='probe':q.add_argument('--data',default='vcat_data/context_probe_v01.jsonl');q.add_argument('--out',required=True)
            else:q.add_argument('--prompt',required=True);q.add_argument('--max-new',type=int,default=100);q.add_argument('--temperature',type=float,default=0);q.add_argument('--seed',type=int,default=43)
    a=p.parse_args();globals()[a.command](a)
if __name__=='__main__':main()

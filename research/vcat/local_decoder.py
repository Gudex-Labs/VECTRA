"""VCAT 0.3g: frozen VECTRA core + causal nonlinear local readout; manual Adam, no autograd/BPTT."""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
import language_units as lu

FORMAT='vcat-local-decoder-0.3g'
DIM=256
POS=256

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def atomic_json(path,data):
    path=Path(path); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)

class Decoder:
    def __init__(self,vocab,width=128,seed=42,device='cpu'):
        if not 260<=vocab<=2048 or not 8<=width<=512:raise ValueError('Unsupported dimensions')
        self.vocab=vocab;self.width=width;self.device=torch.device(device);self.seed=seed
        rng=np.random.default_rng(seed)
        def rand(shape,scale):return torch.from_numpy(rng.normal(0,scale,shape).astype(np.float32)).to(self.device)
        self.p=dict(prompt=rand((DIM,width),.12),prev=rand((vocab,width),.12),prev2=rand((vocab,width),.08),pos=rand((POS,width),.12),out=rand((width,vocab),.01),bias=torch.zeros(vocab,device=device))
        self.m={k:torch.zeros_like(v) for k,v in self.p.items()};self.v={k:torch.zeros_like(v) for k,v in self.p.items()};self.steps=0
    def forward(self,base,q,prev,prev2,pos):
        p=self.p;h=(q@p['prompt']+p['prev'][prev]+p['prev2'][prev2]+p['pos'][pos.clamp(max=POS-1)]).tanh()
        return base+h@p['out']+p['bias'],h
    @torch.no_grad()
    def gradients(self,base,q,prev,prev2,pos,y):
        z,h=self.forward(base,q,prev,prev2,pos); n=len(y)
        err=z.softmax(-1);err[torch.arange(n,device=self.device),y]-=1;err/=n
        dh=(err@self.p['out'].T)*(1-h.square())
        g=dict(out=h.T@err,bias=err.sum(0),prompt=q.T@dh)
        for k,idx in [('prev',prev),('prev2',prev2),('pos',pos.clamp(max=POS-1))]:g[k]=torch.zeros_like(self.p[k]).index_add_(0,idx,dh)
        return g,z
    @torch.no_grad()
    def update(self,base,q,prev,prev2,pos,y,lr):
        g,z=self.gradients(base,q,prev,prev2,pos,y);self.steps+=1;t=self.steps
        for k,w in self.p.items():
            self.m[k].mul_(.9).add_(g[k],alpha=.1);self.v[k].mul_(.999).addcmul_(g[k],g[k],value=.001)
            w.addcdiv_(self.m[k]/(1-.9**t),(self.v[k]/(1-.999**t)).sqrt()+1e-8,value=-lr)
        return z
    def check(self):
        if not all(torch.isfinite(v).all().item() for v in self.p.values()):raise FloatingPointError('Nonfinite local decoder')
    def save(self,path,base_hash,tok_hash):
        self.check();path=Path(path);tmp=path.with_suffix('.tmp');meta=dict(format=FORMAT,vocab=self.vocab,width=self.width,seed=self.seed,base_sha256=base_hash,tokenizer_sha256=tok_hash)
        with tmp.open('wb') as f:np.savez_compressed(f,meta=json.dumps(meta),**{k:v.cpu().numpy() for k,v in self.p.items()})
        tmp.replace(path)
    @classmethod
    def load(cls,path,base_hash,tok_hash,device):
        with np.load(path,allow_pickle=False) as f:
            m=json.loads(str(f['meta']));
            if m['format']!=FORMAT or m['base_sha256']!=base_hash or m['tokenizer_sha256']!=tok_hash:raise ValueError('Decoder/base mismatch')
            d=cls(m['vocab'],m['width'],m['seed'],device)
            if set(f.files)!=set(d.p)|{'meta'}:raise ValueError('Unexpected fields')
            for k,v in d.p.items():
                a=f[k]
                if a.shape!=tuple(v.shape) or a.dtype!=np.float32 or not np.isfinite(a).all():raise ValueError('Invalid decoder tensor '+k)
                v.copy_(torch.from_numpy(a).to(device))
            return d

@torch.no_grad()
def cache(eng,tok,rows,batch=16,budget_mib=160):
    """Only frozen teacher-forced logits, no recurrent activation history. Bound storage before allocating."""
    ctx=0 if eng.context_head is None else eng.context_head.shape[0]
    seqs=lu.encode_rows(tok,rows,ctx);total=sum(len(seq)-bound-1 for seq,bound,_,_ in seqs)
    # One logits tensor per answer target + per-target metadata, prompt features per record.
    needed=total*(tok.vocab*4+5*8)+len(rows)*DIM*4
    if needed>budget_mib*(1<<20):raise MemoryError(f'Frozen logit cache {needed/2**20:.1f} MiB exceeds budget; reduce data or use streaming in a future revision')
    dev=eng.device;base=torch.empty(total,tok.vocab,dtype=torch.float32);meta=torch.empty(total,5,dtype=torch.long);q=torch.from_numpy(np.stack([lu.features(r['prompt'],DIM) for r in rows]));offset=0
    for k in range(0,len(rows),batch):
        items=seqs[k:k+batch];n=len(items);length=max(len(x[0])-1 for x in items)
        x=np.zeros((length,n),np.int64);valid=np.zeros((length,n),bool)
        for j,(seq,bound,_,_) in enumerate(items):x[:len(seq)-1,j]=seq[:-1];valid[:len(seq)-1,j]=True
        xt=torch.from_numpy(x).to(dev);vt=torch.from_numpy(valid).to(dev);state=eng.state(n);no=torch.zeros(n,dtype=torch.bool,device=dev);y=torch.zeros(n,dtype=torch.long,device=dev);p=torch.zeros(n,tok.vocab,device=dev)
        if ctx:eng.context=torch.from_numpy(np.stack([i[2] for i in items])).to(dev)
        for t in range(length):
            z,state=eng.step(xt[t],y,vt[t],no,p,no,state,0.,False)
            ix=[j for j,(seq,bound,_,_) in enumerate(items) if bound<=t<len(seq)-1]
            if not ix:continue
            z=z[ix].detach().cpu();size=len(ix);base[offset:offset+size]=z
            for i,j in enumerate(ix):
                seq,bound,_,_=items[j];pos=t-bound
                # previous-2 token is BOS at answer start, SEP for the second answer token, never prompt suffix.
                prev2=lu.BOS if pos==0 else seq[t-1]
                meta[offset+i]=torch.tensor([k+j,seq[t],prev2,pos,seq[t+1]])
            offset+=size
        if (k//batch)%8==0 or k+batch>=len(rows):print(f'Cache {min(k+batch,len(rows))}/{len(rows)} | {offset}/{total} targets',flush=True)
    assert offset==total
    return dict(base=base,meta=meta,q=q,bytes=sum(s[3] for s in seqs),allocated_bytes=needed)

def gather(c,ix,device,zero_prompt=False):
    m=c['meta'][ix];q=c['q'][m[:,0]].to(device)
    if zero_prompt:q=torch.zeros_like(q)
    return c['base'][ix].to(device),q,*[m[:,j].to(device) for j in (1,2,3,4)]

@torch.no_grad()
def score(d,c,batch=512,training=False,lr=.003,rng=None,baseline=False,zero_prompt=False):
    n=len(c['meta']);order=torch.arange(n) if rng is None else torch.from_numpy(rng.permutation(n));ce=acc=first=firstn=0;start=time.perf_counter()
    for i in range(0,n,batch):
        b,q,p,p2,pos,y=gather(c,order[i:i+batch],d.device,zero_prompt)
        if baseline:z=b
        elif training:z=d.update(b,q,p,p2,pos,y,lr)
        else:z=d.forward(b,q,p,p2,pos)[0]
        ce+=torch.nn.functional.cross_entropy(z,y,reduction='sum').item();g=z.argmax(1)==y;acc+=g.sum().item();first+=(g&(pos==0)).sum().item();firstn+=(pos==0).sum().item()
    d.check();secs=time.perf_counter()-start
    return dict(ce=ce/n,bits_per_byte=ce/(math.log(2)*c['bytes']),accuracy=acc/n,first_token_accuracy=first/firstn,targets=n,seconds=secs)

@torch.no_grad()
def generate(eng,tok,d,prompt,max_new=80,baseline=False,zero_prompt=False):
    dev=eng.device;state=eng.state(1);yes=torch.ones(1,dtype=torch.bool,device=dev);no=~yes;y=torch.zeros(1,dtype=torch.long,device=dev);p=torch.zeros(1,tok.vocab,device=dev)
    if eng.context_head is not None:eng.context=torch.from_numpy(lu.features(prompt,eng.context_head.shape[0])[None]).to(dev)
    q=torch.from_numpy(lu.features(prompt,DIM)[None]).to(d.device)
    if zero_prompt:q.zero_()
    def step(i):return eng.step(torch.tensor([i],device=dev),y,yes,no,p,no,state,0.,False)[0]
    for i in [lu.BOS]+tok.encode(prompt)+[lu.SEP]:base=step(i)
    prev=lu.SEP;prev2=lu.BOS;ids=[];eos=False
    for pos in range(max_new):
        if baseline:z=base[0].clone()
        else:
            z=d.forward(base.to(d.device),q,torch.tensor([prev],device=d.device),torch.tensor([prev2],device=d.device),torch.tensor([pos],device=d.device))[0][0]
        z[[lu.PAD,lu.BOS,lu.SEP]]=-torch.inf;i=int(z.argmax().item())
        if i==lu.EOS:eos=True;break
        ids.append(i);prev2,prev=prev,i;base=step(i)
    text=tok.decode(ids);return dict(text=text,eos=eos,tokens=len(ids),valid_utf8='\ufffd' not in text)

def generation_metrics(eng,tok,d,rows,baseline=False,max_new=80):
    samples=[]
    for r in rows:
        g=generate(eng,tok,d,r['prompt'],max_new,baseline);samples.append(dict(prompt=r['prompt'],reference=r['answer'],**g,exact=g['eos'] and g['text']==r['answer']))
    n=len(samples);return dict(exact_match=sum(s['exact'] for s in samples)/n,eos_rate=sum(s['eos'] for s in samples)/n,valid_utf8_rate=sum(s['valid_utf8'] for s in samples)/n,samples=samples)

def train(a,eng,tok,bh,rows):
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val'];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if any(out.glob('*.npz')):raise FileExistsError('Choose a fresh run directory')
    if a.micro:
        # Deliberate train-on-train memorization sanity check. Never label as generalization.
        tr=tr[:a.micro];va=tr
    d=Decoder(tok.vocab,a.width,a.seed,a.device);x=cache(eng,tok,tr,budget_mib=a.cache_mib);v=x if a.micro else cache(eng,tok,va,budget_mib=a.cache_mib)
    baseline=score(d,v,baseline=True);best=float('inf');hist=[];rng=np.random.default_rng(a.seed)
    print(f'VCAT 0.3g | {len(tr)} train | {len(va)} {"train sanity" if a.micro else "val"} | params {sum(p.numel() for p in d.p.values()):,} | cache {(x["allocated_bytes"]+(0 if a.micro else v["allocated_bytes"]))/2**20:.1f} MiB | base BPB {baseline["bits_per_byte"]:.4f}',flush=True)
    for i in range(1,a.epochs+1):
        t=score(d,x,a.batch,True,a.lr,rng);ev=score(d,v,a.batch);hist.append(dict(epoch=i,train=t,validation=ev));print(f'Epoch {i}/{a.epochs} | train BPB {t["bits_per_byte"]:.4f} | val BPB {ev["bits_per_byte"]:.4f} | acc {ev["accuracy"]:.1%} | {t["seconds"]+ev["seconds"]:.2f}s',flush=True)
        if ev['bits_per_byte']<best:best=ev['bits_per_byte'];best_epoch=i;d.save(out/'best.decoder.npz',bh,tok.digest())
        d.save(out/'last.decoder.npz',bh,tok.digest());atomic_json(out/'history.json',dict(best_epoch=best_epoch,history=hist))
    d=Decoder.load(out/'best.decoder.npz',bh,tok.digest(),a.device);g=generation_metrics(eng,tok,d,va);report=dict(format=FORMAT,micro_sanity=bool(a.micro),base_sha256=bh,data_sha256=sha(a.data),best_epoch=best_epoch,baseline=baseline,validation=score(d,v),zero_prompt=score(d,v,zero_prompt=True),generation=g,history=hist);atomic_json(out/'report.json',report)
    print(f'Best {best_epoch} | BPB {best:.4f} | exact {g["exact_match"]:.1%} | EOS {g["eos_rate"]:.1%}',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=4);p.add_argument('--base',required=True);sub=p.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('train');t.add_argument('--data',required=True);t.add_argument('--out',required=True);t.add_argument('--epochs',type=int,default=20);t.add_argument('--batch',type=int,default=256);t.add_argument('--width',type=int,default=128);t.add_argument('--lr',type=float,default=.003);t.add_argument('--seed',type=int,default=42);t.add_argument('--micro',type=int,default=0);t.add_argument('--cache-mib',type=int,default=160)
    e=sub.add_parser('evaluate');e.add_argument('--decoder',required=True);e.add_argument('--data',required=True);e.add_argument('--split',choices=['val','test'],default='test');e.add_argument('--out',required=True)
    c=sub.add_parser('chat');c.add_argument('--decoder',required=True);c.add_argument('--prompt',required=True);c.add_argument('--max-new',type=int,default=80)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.backends.cuda.matmul.allow_tf32=False;bh=sha(a.base);eng,tok,_=lu.load(a.base,a.device)
    if a.cmd=='train':
        if not 1<=a.epochs<=1000 or not 1<=a.batch<=2048 or not 0<a.lr<=.1 or not 0<=a.micro<=128 or not 1<=a.cache_mib<=512:raise ValueError('Invalid training options')
        train(a,eng,tok,bh,lu.load_rows(a.data));return
    d=Decoder.load(a.decoder,bh,tok.digest(),a.device)
    if a.cmd=='chat':print(json.dumps(generate(eng,tok,d,a.prompt,a.max_new),ensure_ascii=False));return
    rows=[r for r in lu.load_rows(a.data) if r['split']==a.split];alt=[dict(r,prompt=rows[(i+1)%len(rows)]['prompt']) for i,r in enumerate(rows)];x=cache(eng,tok,rows);correct=score(d,x);baseline=score(d,x,baseline=True);zero=score(d,x,zero_prompt=True);del x;shuffled=score(d,cache(eng,tok,alt));g=generation_metrics(eng,tok,d,rows);b=generation_metrics(eng,tok,d,rows,True);report=dict(correct=correct,baseline=baseline,zero_prompt=zero,shuffled=shuffled,conditioning_gap_bpb=shuffled['bits_per_byte']-correct['bits_per_byte'],generation=g,baseline_generation=b);atomic_json(a.out,report);print(json.dumps({**{k:v for k,v in report.items() if k not in ('generation','baseline_generation')},'generation':{k:v for k,v in g.items() if k!='samples'},'baseline_generation':{k:v for k,v in b.items() if k!='samples'}},ensure_ascii=False,indent=2))
if __name__=='__main__':main()

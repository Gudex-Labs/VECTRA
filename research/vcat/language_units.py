"""VCAT 0.3f: byte BPE with local-code group learning, independent checkpoint format."""
import argparse, collections, hashlib, json, math, os, re, time
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from unit_packed import UnitPacked

FORMAT='vcat-language-0.3f'
PAD,BOS,EOS,SEP=range(4)
# Split by character class; merges never cross word boundaries. Whitespace retained exactly.
PART=re.compile(r'\s+|\w+|[^\w\s]+',re.UNICODE)
def merge(s,pair,new):
    out=[]; i=0
    while i<len(s):
        if i+1<len(s) and (s[i],s[i+1])==pair: out.append(new); i+=2
        else: out.append(s[i]); i+=1
    return out
class Tokenizer:
    def __init__(self,merges=()):
        self.merges=[tuple(p) for p in merges];self.pieces=[b'']*4+[bytes([i]) for i in range(256)]
        for a,b in self.merges:
            if not 4<=a<len(self.pieces) or not 4<=b<len(self.pieces):raise ValueError('Bad merge')
            self.pieces.append(self.pieces[a]+self.pieces[b])
    @property
    def vocab(self):return len(self.pieces)
    @classmethod
    def fit(cls,texts,vocab):
        if not 260<=vocab<=2048:raise ValueError('vocab 260..2048')
        words=collections.Counter(tuple(b+4 for b in p.encode('utf8')) for t in texts for p in PART.findall(t)); merges=[]
        for new in range(260,vocab):
            pairs=collections.Counter()
            for s,n in words.items():
                for p in zip(s,s[1:]):pairs[p]+=n
            if not pairs:break
            pair=min(pairs,key=lambda p:(-pairs[p],p))
            if pairs[pair]<2:break
            merges.append(pair); nxt=collections.Counter()
            for s,n in words.items():nxt[tuple(merge(s,pair,new))]+=n
            words=nxt
        return cls(merges)
    def encode(self,text):
        out=[]
        for p in PART.findall(text):
            s=[b+4 for b in p.encode('utf8')]
            for i,pair in enumerate(self.merges,260):s=merge(s,pair,i)
            out.extend(s)
        return out
    def decode(self,ids):return b''.join(self.pieces[i] for i in ids if i>=4).decode('utf8',errors='replace')
    def spec(self):return {'format':FORMAT,'merges':self.merges}
    def digest(self):return hashlib.sha256(json.dumps(self.spec(),sort_keys=True).encode()).hexdigest()

def load_rows(path):
    rows=[json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if not rows or len({r['prompt'] for r in rows})!=len(rows) or any(r['split'] not in ('train','val','test') or not r['answer'] or not r['prompt'] or len(r['prompt'].encode())+len(r['answer'].encode())>4096 for r in rows):raise ValueError('Invalid dataset')
    if not all(any(r['split']==s for r in rows) for s in ('train','val')):raise ValueError('Need train and val')
    return rows

def features(text,dim):
    if not dim:return np.zeros(0,np.float32)
    # Deterministic character n-grams, no answer-derived features or lookup table.
    text=' '+text.casefold()+' '; x=np.zeros(dim,np.float32)
    for k in (2,3,4):
        for i in range(len(text)-k+1):
            h=int.from_bytes(hashlib.blake2b(text[i:i+k].encode(),digest_size=8).digest(),'little');x[h%dim]+=1 if h>>63 else -1
    return x/max(float(np.linalg.norm(x)),1.)

def make_engine(tok,profile,seed,device,context,fixture=False):
    if not fixture:
        from vectra import VectraConfig,VectraModel
        c=replace(VectraConfig.profile(profile),vocab_size=tok.vocab,external_tokenizer_sha256=None if tok.vocab==260 else tok.digest(),seed=seed,allow_updates=True).validate()
        m=VectraModel.initialize(c,backend='torch',device=device)
        eng=UnitPacked(c,m.parameter_arrays(),m.neighbors,device,m.local_rule.eta,m.local_rule.mu)
    else:
        # Explicitly standalone local fixture, never advertised as SDK integration.
        from types import SimpleNamespace as S
        w,l,g={'debug':(16,2,2),'small':(128,4,4),'nano':(256,6,8)}[profile];d=w//g;v=tok.vocab;r=(v-1).bit_length();rng=np.random.default_rng(seed)
        c=S(vocab_size=v,dtype='float32',local_rule='code_sgd',code_mode='binary',context_code_size=0,max_reason_steps=1,frozen_topology=True,usage_balance=False,memory=S(enabled=False),width=w,layers=l,groups=g,active_groups=g//2)
        def normal(shape,scale):return rng.normal(0,scale,shape).astype(np.float32)
        a={'embedding':normal((v,w),.1),'head.weight':normal((w,v),1/math.sqrt(w)),'head.bias':np.zeros(v,np.float32)}; edges=[]
        for i in range(l):
            edges.append([(j,(j-1)%g) for j in range(g)])
            for j in range(g):
                q=f'group.{i}.{j}.';a[q+'weight']=np.concatenate((normal((d,2*d),1/math.sqrt(2*d)),normal((d,d),.5/math.sqrt(d))),1);a[q+'bias']=np.zeros(d,np.float32);a[q+'decoder']=normal((d,r),1/math.sqrt(d));a[q+'decoder_bias']=np.zeros(r,np.float32)
        eng=UnitPacked(c,a,edges,device)
    if context:eng.context_head=torch.zeros(context,tok.vocab,device=device)
    return eng

def encode_rows(tok,rows,dim):
    out=[]
    for r in rows:
        p=[BOS]+tok.encode(r['prompt'])+[SEP];a=tok.encode(r['answer'])+[EOS]
        out.append((p+a,len(p)-1,features(r['prompt'],dim),len(r['answer'].encode('utf8'))+1))
    return out

@torch.no_grad()
def epoch(engine,rows,batch,training,rng=None):
    order=np.arange(len(rows)) if rng is None else rng.permutation(len(rows));start=time.perf_counter(); loss=correct=count=byte_count=first_good=first_n=0; dev=engine.device;last=start
    for k in range(0,len(order),batch):
        items=[rows[j] for j in order[k:k+batch]]; n=len(items);t=max(len(x[0])-1 for x in items)
        x=np.zeros((t,n),np.int64); y=x.copy(); valid=np.zeros((t,n),bool); target=valid.copy(); first=valid.copy()
        for j,(seq,bound,_,nb) in enumerate(items):
            length=len(seq)-1;x[:length,j]=seq[:-1];y[:length,j]=seq[1:];valid[:length,j]=True;target[bound:length,j]=True;first[bound,j]=True;byte_count+=nb
        x,y,v,m,f=[torch.from_numpy(a).to(dev) for a in (x,y,valid,target,first)]; state=engine.state(n)
        if engine.context_head is not None:engine.context=torch.from_numpy(np.stack([i[2] for i in items])).to(dev)
        probs=torch.zeros(n,engine.c.vocab_size,device=dev);soft=torch.zeros(n,dtype=torch.bool,device=dev)
        ml=torch.zeros((),device=dev,dtype=torch.float64);mc=torch.zeros((),device=dev,dtype=torch.long);mf=mc.clone()
        for i in range(t):
            logits,state=engine.step(x[i],y[i],v[i],m[i],probs,soft,state,0.,training and bool(target[i].any()))
            lp=logits.log_softmax(-1).gather(1,y[i,:,None]).squeeze(1);ml-=(lp*m[i]).sum().double();good=logits.argmax(-1)==y[i];mc+=(good&m[i]).sum();mf+=(good&f[i]).sum()
        loss+=ml.item();correct+=mc.item();first_good+=mf.item();count+=int(target.sum());first_n+=n
        if training and time.perf_counter()-last>2:
            last=time.perf_counter();done=min(k+batch,len(rows));eta=(last-start)*(len(rows)-done)/done;print(f'  {done}/{len(rows)} records ({done/len(rows):.1%}) | {count/(last-start):.0f} targets/s | CE {loss/count:.3f} | ETA ~{eta:.0f}s',flush=True)
    engine.check(); secs=time.perf_counter()-start
    return dict(ce=loss/count,bits_per_byte=loss/(math.log(2)*byte_count),accuracy=correct/count,first_token_accuracy=first_good/first_n,tokens=count,reference_bytes_with_eos=byte_count,seconds=secs,bytes_per_second=byte_count/secs)

def save(path,engine,tok,meta):
    arr={k:v.detach().cpu().numpy() for k,v in engine.arrays().items()}
    if engine.context_head is not None:arr['context_head']=engine.context_head.cpu().numpy()
    path=Path(path);tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arr,meta=json.dumps(dict(meta,format=FORMAT,tokenizer=tok.spec(),tokenizer_sha256=tok.digest())))
    tmp.replace(path)

def load(path,device):
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f['meta']));tok=Tokenizer(meta['tokenizer']['merges'])
        if meta['format']!=FORMAT or tok.digest()!=meta['tokenizer_sha256']:raise ValueError('Checkpoint mismatch')
        eng=make_engine(tok,meta['profile'],meta['seed'],device,meta['context'],meta['fixture']);dest=eng.arrays()
        if eng.context_head is not None:dest['context_head']=eng.context_head
        if set(f.files)!=(set(dest)|{'meta'}):raise ValueError('Wrong checkpoint fields')
        for k,p in dest.items():
            a=f[k]
            if a.shape!=tuple(p.shape) or a.dtype!=np.float32 or not np.isfinite(a).all():raise ValueError('Bad weights '+k)
            p.copy_(torch.from_numpy(a).to(device))
        return eng,tok,meta

@torch.no_grad()
def generate(eng,tok,prompt,max_new=80):
    state=eng.state(1);dev=eng.device;mask=torch.ones(1,dtype=torch.bool,device=dev);no=~mask; y=torch.zeros(1,dtype=torch.long,device=dev);prob=torch.zeros(1,tok.vocab,device=dev)
    if eng.context_head is not None:eng.context=torch.from_numpy(features(prompt,eng.context_head.shape[0])[None]).to(dev)
    def step(i):return eng.step(torch.tensor([i],device=dev),y,mask,no,prob,no,state,0.,False)[0][0]
    for i in [BOS]+tok.encode(prompt)+[SEP]:z=step(i)
    ids=[]; stopped=False
    for _ in range(max_new):
        z[[PAD,BOS,SEP]]=-torch.inf;i=int(z.argmax().item())
        if i==EOS:stopped=True;break
        ids.append(i);z=step(i)
    return dict(text=tok.decode(ids),eos=stopped,tokens=len(ids))

def evaluate(eng,tok,rows,batch,context):
    if not rows:raise ValueError('Empty evaluation split')
    # Same reference answer, different prompt; no selection on test.
    alt=[dict(r,prompt=rows[(i+1)%len(rows)]['prompt']) for i,r in enumerate(rows)]
    correct=epoch(eng,encode_rows(tok,rows,context),batch,False);shuffled=epoch(eng,encode_rows(tok,alt,context),batch,False)
    samples=[]
    for r in rows:
        g=generate(eng,tok,r['prompt']);samples.append(dict(prompt=r['prompt'],reference=r['answer'],**g,exact=g['text']==r['answer'] and g['eos']))
    return dict(correct=correct,shuffled=shuffled,conditioning_gap_bpb=shuffled['bits_per_byte']-correct['bits_per_byte'],exact_match=sum(x['exact'] for x in samples)/len(samples),eos_rate=sum(x['eos'] for x in samples)/len(samples),samples=samples)

def train(a):
    rows=load_rows(a.data);tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val'];tok=Tokenizer.fit((r[k] for r in tr for k in ('prompt','answer')),a.vocab);eng=make_engine(tok,a.profile,a.seed,a.device,a.context,a.fixture);eng.head_lr=a.head_lr
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'best.units.npz').exists():raise FileExistsError('Run already exists; choose a new --out')
    meta=dict(profile=a.profile,seed=a.seed,context=a.context,fixture=a.fixture);rng=np.random.default_rng(a.seed);x=encode_rows(tok,tr,a.context);y=encode_rows(tok,va,a.context);initial=epoch(eng,y,a.batch,False);best=initial['bits_per_byte'];best_epoch=0;hist=[];save(out/'best.units.npz',eng,tok,meta)
    print(f'VECTRA 0.3f | vocab {tok.vocab} | train {len(tr)} | val {len(va)} | context {a.context} | fixture {a.fixture} | initial BPB {best:.4f}',flush=True)
    for i in range(1,a.epochs+1):
        t=epoch(eng,x,a.batch,True,rng);v=epoch(eng,y,a.batch,False);hist.append(dict(epoch=i,train=t,validation=v));print(f'Epoch {i}/{a.epochs} | {t["bytes_per_second"]:.0f} B/s | train BPB {t["bits_per_byte"]:.4f} | val BPB {v["bits_per_byte"]:.4f}',flush=True)
        if v['bits_per_byte']<best:best=v['bits_per_byte'];best_epoch=i;save(out/'best.units.npz',eng,tok,meta)
        save(out/'last.units.npz',eng,tok,meta)
        tmp=out/'history.tmp';tmp.write_text(json.dumps(dict(best_epoch=best_epoch,history=hist),indent=2),encoding='utf8');tmp.replace(out/'history.json')
    save(out/'last.units.npz',eng,tok,meta);eng,tok,_=load(out/'best.units.npz',a.device)
    report=dict(meta,vocab=tok.vocab,params=sum(p.numel() for p in eng.arrays().values())+(eng.context_head.numel() if eng.context_head is not None else 0),train_targets=sum(len(i[0])-i[1]-1 for i in x),train_reference_bytes=sum(i[3] for i in x),initial=initial,best_epoch=best_epoch,history=hist,validation=evaluate(eng,tok,va,a.batch,a.context));(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(f'Best epoch {best_epoch}, validation BPB {best:.4f}, exact {report["validation"]["exact_match"]:.1%}',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    q=s.add_parser('train');q.add_argument('--data',required=True);q.add_argument('--out',required=True);q.add_argument('--vocab',type=int,default=768);q.add_argument('--profile',choices=['debug','small','nano'],default='nano');q.add_argument('--epochs',type=int,default=8);q.add_argument('--batch',type=int,default=16);q.add_argument('--context',type=int,choices=[0,128,256],default=0);q.add_argument('--head-lr',type=float,default=.03);q.add_argument('--seed',type=int,default=42);q.add_argument('--fixture',action='store_true')
    for cmd in ('evaluate','chat'):
        q=s.add_parser(cmd);q.add_argument('--checkpoint',required=True)
        if cmd=='chat':q.add_argument('--prompt',required=True);q.add_argument('--max-new',type=int,default=80)
        else:q.add_argument('--data',required=True);q.add_argument('--split',choices=['val','test'],default='test');q.add_argument('--out',required=True);q.add_argument('--batch',type=int,default=16)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=4);a=p.parse_args();torch.set_num_threads(a.threads);torch.backends.cuda.matmul.allow_tf32=False
    if a.cmd=='train':
        if a.epochs<1 or not 1<=a.batch<=64 or not 0<a.head_lr<=1:raise ValueError('Invalid training parameters')
        train(a)
    else:
        eng,tok,meta=load(a.checkpoint,a.device)
        if a.cmd=='chat':print(json.dumps(generate(eng,tok,a.prompt,a.max_new),ensure_ascii=False))
        else:
            report=evaluate(eng,tok,[r for r in load_rows(a.data) if r['split']==a.split],a.batch,meta['context']);Path(a.out).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps({k:v for k,v in report.items() if k!='samples'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()

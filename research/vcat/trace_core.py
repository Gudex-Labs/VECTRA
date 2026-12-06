"""VCAT 0.3j experimental grouped recurrent core. Manual local output credit,
forward eligibility for first-layer embeddings and a trainable temporal decay.
No external language decoder, autograd, attention or BPTT. FP32 prototype.
"""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
from language_units import Tokenizer, make_engine, load_rows, PAD, BOS, EOS, SEP

FORMAT = 'vcat-trace-core-0.3j'
MODES = ('instant', 'trace', 'trace_frozen')

class TraceCore:
    def __init__(self, tok, profile='nano', seed=42, device='cpu', mode='trace', fixture=False):
        if mode not in MODES: raise ValueError('Unknown core mode')
        self.mode, self.device, self.tok = mode, torch.device(device), tok
        self.meta = dict(format=FORMAT, profile=profile, seed=seed, mode=mode, fixture=fixture, tokenizer=tok.spec(), tokenizer_sha256=tok.digest())
        source = make_engine(tok,profile,seed,device,0,fixture)
        self.g,self.d,self.c = source.g,source.d,source.c
        self.edges = source.edges
        self.meta['topology']=[e.cpu().tolist() for e in self.edges]
        self.degree = self.edges[0].shape[1]; self.qdim=self.degree*self.d
        self.p = {'emb':source.emb.clone(), 'head':source.head.clone(), 'hbias':source.hbias.clone()}
        rng=np.random.default_rng(seed+917)
        for l,(w,b,_,__) in enumerate(source.layers):
            # Preserve group topology and incoming weights; add three local trace inputs.
            extra = rng.normal(0, .35/math.sqrt(self.qdim), (self.g,self.d,3*self.qdim)).astype(np.float32)
            self.p[f'w{l}']=torch.cat([w[:,:,:self.qdim],torch.from_numpy(extra).to(self.device)],-1)*.5
            self.p[f'b{l}']=b.clone()
            self.p[f'a{l}']=torch.tensor(math.log(.85/.15),device=self.device,dtype=torch.float32)
        self.trainable = ['head','hbias'] if mode=='trace_frozen' else [k for k in self.p if not (mode=='instant' and k.startswith('a'))]
        self.m={k:torch.zeros_like(self.p[k]) for k in self.trainable}; self.v={k:torch.zeros_like(self.p[k]) for k in self.trainable};self.updates=0
        self.grad=None

    def state(self,B,training=False):
        dev=self.device; g,d,q=self.g,self.d,self.qdim
        z=lambda *s:torch.zeros(s,device=dev,dtype=torch.float32)
        # [G,B,Q] traces and [B,1] prefix normalization. No history of activations.
        layers=[dict(last=z(g,B,d), recent=z(g,B,q), derivative=z(g,B,q), total=z(g,B,q), prefix_recent=z(g,B,q)) for _ in self.edges]
        s=dict(layers=layers, count=z(B,1), mass=z(B,1), in_prompt=torch.ones(B,device=dev,dtype=torch.bool))
        if training and self.mode=='trace':
            # First layer's trace is a linear mixture of input embeddings. Forward
            # token eligibility expresses this mixture exactly for fixed weights.
            s.update(hist_recent=z(B,self.tok.vocab), hist_total=z(B,self.tok.vocab),hist_prefix=z(B,self.tok.vocab))
        return s

    def reset_grad(self): self.grad={k:torch.zeros_like(self.p[k]) for k in self.trainable}

    @torch.no_grad()
    def forward(self,ids,valid,s,training=False):
        B=len(ids);g,d=self.g,self.d;dev=self.device; p=self.p
        v=valid[None,:,None]; prefix=valid & s['in_prompt'] & (ids!=BOS) & (ids!=SEP)
        s['in_prompt'] &= ~(valid & (ids==SEP)); pre=prefix[None,:,None]
        trace=self.mode!='instant'; cache=[]
        if trace:
            s['count'].add_(prefix[:,None].float()); s['mass']=torch.where(prefix[:,None],.9*s['mass']+.1,s['mass'])
            if training and self.mode=='trace':
                # Exact forward input eligibility for layer 0; no reverse time pass.
                hot=torch.zeros(B,self.tok.vocab,device=dev).scatter_(1,ids[:,None],1.)
                a=p['a0'].sigmoid(); vv=valid[:,None];pp=prefix[:,None]
                s['hist_recent']=torch.where(vv,a*s['hist_recent']+(1-a)*hot,s['hist_recent'])
                s['hist_total'].add_(hot*pp);s['hist_prefix']=torch.where(pp,.9*s['hist_prefix']+.1*hot,s['hist_prefix'])
        x=p['emb'][ids].reshape(B,g,d).transpose(0,1)
        for l,e in enumerate(self.edges):
            st=s['layers'][l]; w,b=p[f'w{l}'],p[f'b{l}']; old=st['last']
            score=(x.square().mean(-1)+1e-8).sqrt()+.25*((x-old).square().mean(-1)+1e-8).sqrt()
            chosen=score.argsort(dim=0,descending=True,stable=True)[:self.c.active_groups]
            active=torch.zeros_like(score,dtype=torch.bool).scatter_(0,chosen,True)[:,:,None]&v
            incoming=x[e].permute(0,2,1,3).reshape(g,B,-1)
            if trace:
                a=p[f'a{l}'].sigmoid(); prev=st['recent']
                if training and self.mode=='trace':st['derivative']=torch.where(v,a*st['derivative']+a*(1-a)*(prev-incoming),st['derivative'])
                st['recent']=torch.where(v,a*prev+(1-a)*incoming,prev)
                st['total'].add_(incoming*pre)
                st['prefix_recent']=torch.where(pre,.9*st['prefix_recent']+.1*incoming,st['prefix_recent'])
                q=torch.cat((incoming,st['recent'],st['total']/s['count'].clamp_min(1)[None],st['prefix_recent']/s['mass'].clamp_min(1e-6)[None]),-1)
            else:q=torch.cat((incoming,incoming,incoming,incoming),-1)
            h=(torch.bmm(q,w.transpose(1,2))+b[:,None]).tanh()
            st['last']=torch.where(active,h,old)
            x=x+torch.where(active,.5*h,0.)
            if training and self.mode!='trace_frozen':cache.append((q,h,active,st['derivative']))
        feat=x.transpose(0,1).reshape(B,-1)
        logits=feat@p['head']+p['hbias']
        return logits,feat,cache

    @torch.no_grad()
    def accumulate(self,ids,y,target,logits,feat,cache,s):
        """Direct credit from the shared output head to each residual group.
        No derivative through a subsequent layer or discrete router. With fixed
        routing and fixed layer inputs, the local derivatives are analytical.
        """
        p=self.p; grad=self.grad; B=len(ids);g,d=self.g,self.d; dev=self.device
        error=logits.softmax(-1);error.scatter_add_(1,y[:,None],-torch.ones(B,1,device=dev));error*=target[:,None]
        grad['head'].add_(feat.T@error);grad['hbias'].add_(error.sum(0))
        if self.mode=='trace_frozen':return
        direct=(error@p['head'].T).reshape(B,g,d).transpose(0,1)
        # Embedding has a direct residual path to the output.
        grad['emb'].index_add_(0,ids,direct.transpose(0,1).reshape(B,-1))
        for l,(q,h,active,deriv) in enumerate(cache):
            w=p[f'w{l}'];delta=.5*direct*(1-h.square())*active
            grad[f'w{l}'].add_(torch.bmm(delta.transpose(1,2),q));grad[f'b{l}'].add_(delta.sum(1))
            if self.mode=='trace':
                rcredit=torch.bmm(delta,w[:,:,self.qdim:2*self.qdim]);grad[f'a{l}'].add_((rcredit*deriv).sum())
            if l==0:
                # Local first-layer input credit, including earlier prompt tokens.
                raw=torch.bmm(delta,w).reshape(g,B,4,self.degree,d)
                mapped=torch.zeros(4,g,B,d,device=dev)
                for c in range(4):
                    for k in range(self.degree):mapped[c].index_add_(0,self.edges[l][:,k],raw[:,:,c,k,:])
                mapped=mapped.transpose(1,2).reshape(4,B,-1)
                if self.mode=='instant':grad['emb'].index_add_(0,ids,mapped.sum(0))
                else:
                    grad['emb'].index_add_(0,ids,mapped[0])
                    grad['emb'].add_(s['hist_recent'].T@mapped[1])
                    grad['emb'].add_((s['hist_total']/s['count'].clamp_min(1)).T@mapped[2])
                    grad['emb'].add_((s['hist_prefix']/s['mass'].clamp_min(1e-6)).T@mapped[3])

    @torch.no_grad()
    def apply(self,count,lr):
        if count<1:raise ValueError('Empty target batch')
        # Adam applied to local derivatives, not autograd. One update per batch,
        # so all forward eligibility traces refer to unchanged weights.
        grads=[x/count for x in self.grad.values()]
        norm=torch.stack([x.square().sum() for x in grads]).sum().sqrt();scale=1./norm.clamp_min(1.)
        self.updates+=1;t=self.updates
        for k,x in zip(self.grad,grads):
            x=x*scale;self.m[k].mul_(.9).add_(x,alpha=.1);self.v[k].mul_(.999).addcmul_(x,x,value=.001)
            rate=lr*(.1 if k.startswith('a') else 1.)
            self.p[k].addcdiv_(self.m[k]/(1-.9**t),(self.v[k]/(1-.999**t)).sqrt().add_(1e-8),value=-rate)
            if k.startswith('a'):self.p[k].clamp_(-5.,7.)
        self.grad=None

    def check(self):
        if not all(torch.isfinite(p).all().item() for p in self.p.values()):raise FloatingPointError('Nonfinite core weights')

    def save(self,path,extra=None):
        self.check();path=Path(path);tmp=path.with_suffix('.tmp');meta=dict(self.meta,extra=extra or {})
        with tmp.open('wb') as f:np.savez_compressed(f,meta=json.dumps(meta),**{k:v.cpu().numpy() for k,v in self.p.items()})
        tmp.replace(path)

    @classmethod
    def load(cls,path,device='cpu'):
        with np.load(path,allow_pickle=False) as f:
            m=json.loads(str(f['meta']));tok=Tokenizer(m['tokenizer']['merges'])
            if m['format']!=FORMAT or tok.digest()!=m['tokenizer_sha256']:raise ValueError('Bad checkpoint metadata')
            core=cls(tok,m['profile'],m['seed'],device,m['mode'],m['fixture'])
            if core.meta['topology']!=m.get('topology'):raise ValueError('Checkpoint topology differs from current SDK')
            if set(f.files)!=set(core.p)|{'meta'}:raise ValueError('Invalid checkpoint arrays')
            for k,p in core.p.items():
                x=f[k]
                if x.shape!=tuple(p.shape) or x.dtype!=np.float32 or not np.isfinite(x).all():raise ValueError('Invalid weight '+k)
                p.copy_(torch.from_numpy(x).to(device))
            return core

def encode(tok,rows):
    return [([BOS]+tok.encode(r['prompt'])+[SEP],tok.encode(r['answer'])+[EOS],len(r['answer'].encode('utf8'))+1) for r in rows]

@torch.no_grad()
def epoch(core,rows,batch,lr=None,rng=None):
    training=lr is not None; order=np.arange(len(rows)) if rng is None else rng.permutation(len(rows));start=time.perf_counter(); loss=correct=firstgood=n=nb=0;last=start
    dev=core.device
    for k in range(0,len(order),batch):
        items=[rows[i] for i in order[k:k+batch]];B=len(items);T=max(len(p)+len(a)-1 for p,a,_ in items)
        x=np.zeros((T,B),np.int64);y=x.copy();valid=np.zeros((T,B),bool);target=valid.copy();first=valid.copy()
        for j,(p,a,bytes_) in enumerate(items):
            seq=p+a;t=len(seq)-1;x[:t,j]=seq[:-1];y[:t,j]=seq[1:];valid[:t,j]=True;target[len(p)-1:t,j]=True;first[len(p)-1,j]=True;nb+=bytes_
        X,Y,V,M,F=[torch.from_numpy(z).to(dev) for z in (x,y,valid,target,first)];s=core.state(B,training);count=int(target.sum());n+=count
        if training:core.reset_grad()
        ml=torch.zeros((),device=dev);mc=ml.clone();mf=ml.clone()
        for t in range(T):
            z,feat,cache=core.forward(X[t],V[t],s,training)
            if target[t].any():
                ml-=(z.log_softmax(-1).gather(1,Y[t,:,None]).squeeze(1)*M[t]).sum();good=z.argmax(-1)==Y[t];mc+=(good&M[t]).sum();mf+=(good&F[t]).sum()
                if training:core.accumulate(X[t],Y[t],M[t],z,feat,cache,s)
        if training:core.apply(count,lr)
        loss+=ml.item();correct+=mc.item();firstgood+=mf.item()
        if training and time.perf_counter()-last>=3:
            last=time.perf_counter();print(f'  {min(k+batch,len(rows))}/{len(rows)} | {nb/(last-start):.0f} B/s | CE {loss/n:.3f}',flush=True)
    core.check();seconds=time.perf_counter()-start
    return dict(ce=loss/n,bpb=loss/(math.log(2)*nb),accuracy=correct/n,first_accuracy=firstgood/len(rows),targets=n,reference_bytes_with_eos=nb,seconds=seconds,bytes_per_second=nb/seconds)

@torch.no_grad()
def generate_batch(core,prompts,max_new=80):
    # Left-align prefix steps per row; masked rows keep state. Capture logits at
    # each row's own SEP rather than padding or consuming the reference answer.
    tok=core.tok;dev=core.device;B=len(prompts);seqs=[[BOS]+tok.encode(p)+[SEP] for p in prompts];s=core.state(B);z=torch.zeros(B,tok.vocab,device=dev)
    for t in range(max(map(len,seqs))):
        ids=torch.tensor([p[t] if t<len(p) else PAD for p in seqs],device=dev);valid=torch.tensor([t<len(p) for p in seqs],device=dev)
        zz,_,_=core.forward(ids,valid,s);z=torch.where(valid[:,None],zz,z)
    alive=torch.ones(B,dtype=torch.bool,device=dev);out=[[] for _ in prompts];eos=[False]*B
    for _ in range(max_new):
        if not torch.isfinite(z).all().item():raise FloatingPointError('Nonfinite generation logits')
        z[:,[PAD,BOS,SEP]]=-torch.inf;ids=z.argmax(-1);a=alive.cpu().tolist();values=ids.cpu().tolist()
        for j,(live,i) in enumerate(zip(a,values)):
            if live:
                if i==EOS:eos[j]=True
                else:out[j].append(i)
        alive &= ids!=EOS
        if not alive.any().item():break
        z,_,_=core.forward(ids,alive,s)
    result=[]
    for ids,stop in zip(out,eos):
        raw=b''.join(tok.pieces[i] for i in ids);valid=True
        try:text=raw.decode('utf8')
        except UnicodeDecodeError:text=raw.decode('utf8',errors='replace');valid=False
        result.append(dict(text=text,eos=stop,valid_utf8=valid,tokens=len(ids)))
    return result

def generation(core,rows,batch,max_new):
    samples=[]
    for k in range(0,len(rows),batch):
        items=rows[k:k+batch]
        for r,g in zip(items,generate_batch(core,[r['prompt'] for r in items],max_new)):
            samples.append(dict(prompt=r['prompt'],reference=r['answer'],**g,exact=g['text']==r['answer'] and g['eos']))
    n=len(samples)
    return dict(exact=sum(r['exact'] for r in samples)/n,eos=sum(r['eos'] for r in samples)/n,valid_utf8=sum(r['valid_utf8'] for r in samples)/n,samples=samples)

def evaluate(core,rows,batch,max_new):
    tok=core.tok;shuffled=[]
    for i,r in enumerate(rows):
        other=next((rows[(i+j)%len(rows)] for j in range(1,len(rows)) if rows[(i+j)%len(rows)]['answer']!=r['answer']),None)
        if other is None:raise ValueError('Conditioning test requires distinct answers')
        shuffled.append(dict(r,prompt=other['prompt']))
    correct=epoch(core,encode(tok,rows),batch);alt=epoch(core,encode(tok,shuffled),batch)
    return dict(correct=correct,shuffled=alt,conditioning_gap_bpb=alt['bpb']-correct['bpb'],generation=generation(core,rows,batch,max_new))

def dump(path,obj):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(path)

def experiment(a):
    rows=load_rows(a.data);tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val'];te=[r for r in rows if r['split']=='test']
    if not te:raise ValueError('Need test split')
    tok=Tokenizer.fit((r[k] for r in tr for k in ('prompt','answer')),a.vocab);x=encode(tok,tr);y=encode(tok,va)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);digest=hashlib.sha256(Path(a.data).read_bytes()).hexdigest();result={}
    report=dict(format=FORMAT,fixture=a.fixture,profile=a.profile,device=a.device,seed=a.seed,vocab=tok.vocab,data_sha256=digest,tokenizer_sha256=tok.digest(),split_audit={s:dict(records=len(rr),answer_seen_in_train=sum(r['answer'] in {t['answer'] for t in tr} for r in rr)) for s,rr in [('train',tr),('val',va),('test',te)]},selection='max validation exact, then min BPB; test after all checkpoints fixed',results=result)
    for mode in MODES:
        core=TraceCore(tok,a.profile,a.seed,a.device,mode,a.fixture);folder=out/mode;folder.mkdir();hist=[];best=(-1.,-math.inf);best_epoch=0;rng=np.random.default_rng(a.seed)
        print(f'=== {mode} | {a.profile} | vocab {tok.vocab} | params {sum(p.numel() for p in core.p.values()):,} | trainable {sum(core.p[k].numel() for k in core.trainable):,} ===',flush=True)
        for i in range(1,a.epochs+1):
            t=epoch(core,x,a.batch,a.lr,rng);v=epoch(core,y,a.batch);g=None
            if i==1 or i%a.eval_every==0 or i==a.epochs:
                g=generation(core,va,a.batch,a.max_new);key=(g['exact'],-v['bpb'])
                if key>best:best=key;best_epoch=i;core.save(folder/'best.core.npz',dict(data_sha256=digest,epoch=i))
            hist.append(dict(epoch=i,train=t,validation=v,validation_exact=None if g is None else g['exact'],decays=[float(core.p[f'a{l}'].sigmoid()) for l in range(core.c.layers)]));dump(folder/'history.json',hist)
            print(f'{mode} {i}/{a.epochs} | train BPB {t["bpb"]:.4f} | val BPB {v["bpb"]:.4f} | exact {"-" if g is None else format(g["exact"],".1%")}',flush=True)
        core.save(folder/'last.core.npz',dict(data_sha256=digest,epoch=a.epochs));result[mode]=dict(best_epoch=best_epoch,validation_exact=best[0],validation_bpb=-best[1],params=sum(p.numel() for p in core.p.values()),trainable=sum(core.p[k].numel() for k in core.trainable));del core
    for mode in MODES:
        core=TraceCore.load(out/mode/'best.core.npz',a.device);result[mode]['test']=evaluate(core,te,a.batch,a.max_new)
        unseen=[r for r in va if r['answer'] not in {t['answer'] for t in tr}]
        if unseen:result[mode]['unseen_answer_validation']=generation(core,unseen,a.batch,a.max_new)
        result[mode]['decays']=[float(core.p[f'a{l}'].sigmoid()) for l in range(core.c.layers)]
        initial=TraceCore(tok,a.profile,a.seed,a.device,mode,a.fixture)
        result[mode]['max_weight_change']={k:float((core.p[k]-initial.p[k]).abs().max()) for k in core.p};del initial,core
        dump(out/'core_report.json',report)
    print(json.dumps({k:dict(best_epoch=v['best_epoch'],validation_exact=v['validation_exact'],test_exact=v['test']['generation']['exact'],test_bpb=v['test']['correct']['bpb'],conditioning_gap=v['test']['conditioning_gap_bpb'],eos=v['test']['generation']['eos']) for k,v in result.items()},indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=4);s=p.add_subparsers(dest='cmd',required=True)
    q=s.add_parser('experiment');q.add_argument('--data',required=True);q.add_argument('--out',required=True);q.add_argument('--profile',choices=['debug','small','nano'],default='nano');q.add_argument('--fixture',action='store_true');q.add_argument('--seed',type=int,default=42);q.add_argument('--vocab',type=int,default=768);q.add_argument('--epochs',type=int,default=12);q.add_argument('--batch',type=int,default=16);q.add_argument('--lr',type=float,default=.003);q.add_argument('--eval-every',type=int,default=4);q.add_argument('--max-new',type=int,default=80)
    q=s.add_parser('chat');q.add_argument('--checkpoint',required=True);q.add_argument('--prompt',required=True);q.add_argument('--max-new',type=int,default=80)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.backends.cuda.matmul.allow_tf32=False
    if a.cmd=='chat':print(json.dumps(generate_batch(TraceCore.load(a.checkpoint,a.device),[a.prompt],a.max_new)[0],ensure_ascii=False))
    else:
        if not (1<=a.batch<=64 and 1<=a.epochs<=1000 and 0<a.lr<=.1 and a.eval_every>0 and 1<=a.max_new<=512):p.error('Invalid experiment arguments')
        experiment(a)
if __name__=='__main__':main()

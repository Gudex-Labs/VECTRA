"""0.3h: matched frozen-core prompt feature ablation, no answer retrieval or global BP."""
import argparse, collections, hashlib, json, math, re
from pathlib import Path
import numpy as np
import torch
import local_decoder as ld
import language_units as lu

WORD=re.compile(r'\w+',re.UNICODE)

def terms(s):
    return WORD.findall(s.casefold())

def fit(rows):
    if not rows or any(r['split']!='train' for r in rows):raise ValueError('Fit on training prompts only')
    df=collections.Counter(w for r in rows for w in set(terms(r['prompt'])))
    return {'n':len(rows),'df':dict(sorted(df.items()))}

def feature(s,mode,stats):
    if mode=='original':return lu.features(s,ld.DIM)
    if mode!='idf':raise ValueError('Unknown feature mode')
    x=np.zeros(ld.DIM,np.float32);n=stats['n'];df=stats['df']
    def add(t,v):
        h=int.from_bytes(hashlib.blake2b(t.encode(),digest_size=8).digest(),'little');x[h%ld.DIM]+=v if h>>63 else -v
    for w in terms(s):
        # Rare words carry the topic; frequent scaffolding carries less weight.
        wt=math.log((n+1)/(df[w]+1))**2 if w in df else .05
        wt=max(.05,wt)
        add('w:'+w,wt)
        z='^'+w+'$';ng=[z[i:i+k] for k in (3,4) for i in range(len(z)-k+1)]
        for g in ng:add('g:'+g,wt/max(1,len(ng))**.5)
    return x/max(float(np.linalg.norm(x)),1.)

def recache(c,rows,mode,stats):
    return dict(c,q=torch.from_numpy(np.stack([feature(r['prompt'],mode,stats) for r in rows])))

@torch.no_grad()
def generate(eng,tok,d,rows,mode,stats,max_new=80,batch=16,feature_fn=feature):
    result=[];dev=eng.device
    for start in range(0,len(rows),batch):
        items=rows[start:start+batch];n=len(items);seq=[[lu.BOS]+tok.encode(r['prompt'])+[lu.SEP] for r in items];state=eng.state(n)
        q=torch.from_numpy(np.stack([feature_fn(r['prompt'],mode,stats) for r in items])).to(d.device)
        if eng.context_head is not None:eng.context=torch.from_numpy(np.stack([lu.features(r['prompt'],eng.context_head.shape[0]) for r in items])).to(dev)
        y=torch.zeros(n,dtype=torch.long,device=dev);no=torch.zeros(n,dtype=torch.bool,device=dev);probs=torch.zeros(n,tok.vocab,device=dev)
        base=torch.zeros(n,tok.vocab,device=dev)
        for t in range(max(map(len,seq))):
            valid=torch.tensor([t<len(s) for s in seq],device=dev);ids=torch.tensor([s[t] if t<len(s) else lu.PAD for s in seq],device=dev)
            z,state=eng.step(ids,y,valid,no,probs,no,state,0.,False);base=torch.where(valid[:,None],z,base)
        prev=torch.full((n,),lu.SEP,device=d.device);prev2=torch.full_like(prev,lu.BOS);finished=torch.zeros(n,dtype=torch.bool,device=d.device);out=[[] for _ in items]
        for pos in range(max_new):
            z=d.forward(base.to(d.device),q,prev,prev2,torch.full_like(prev,pos))[0];z[:,[lu.PAD,lu.BOS,lu.SEP]]=-torch.inf;ids=z.argmax(1)
            for j,i in enumerate(ids.tolist()):
                if not finished[j].item() and i!=lu.EOS:out[j].append(i)
            finished|=ids==lu.EOS
            if finished.all().item():break
            prev2,prev=prev,ids
            base,state=eng.step(ids.to(dev),y,(~finished).to(dev),no,probs,no,state,0.,False)
        for r,s,eos in zip(items,out,finished.tolist()):
            text=tok.decode(s);result.append(dict(prompt=r['prompt'],reference=r['answer'],text=text,eos=eos,exact=eos and text==r['answer'],valid_utf8='\ufffd' not in text))
    return result

def metrics(samples):
    n=len(samples);return {k:sum(s[k] for s in samples)/n for k in ('exact','eos','valid_utf8')}

def split_audit(rows):
    tr={r['answer'] for r in rows if r['split']=='train'}
    return {s:{'records':sum(r['split']==s for r in rows),'answer_seen_in_train':sum(r['split']==s and r['answer'] in tr for r in rows)} for s in ('train','val','test')}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',required=True);p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--epochs',type=int,default=20);p.add_argument('--seed',type=int,default=42);p.add_argument('--batch',type=int,default=256);p.add_argument('--eval-every',type=int,default=4);a=p.parse_args()
    if not 1<=a.epochs<=100 or not 1<=a.eval_every<=100 or not 1<=a.batch<=2048 or not 1<=a.threads<=32:p.error('Invalid options')
    torch.set_num_threads(a.threads);rows=lu.load_rows(a.data);tr,va,te=([r for r in rows if r['split']==s] for s in ('train','val','test'))
    if not te:raise ValueError('Need test split')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);stats=fit(tr);eng,tok,meta=lu.load(a.base,'cpu');bh=ld.sha(a.base);dh=ld.sha(a.data)
    report={'base_sha256':bh,'data_sha256':dh,'fixture':meta['fixture'],'seed':a.seed,'split_audit':split_audit(rows),'selection':'max validation exact then min validation BPB; evaluate test after selection','results':{}}
    print('Building frozen train/validation caches',flush=True);x=ld.cache(eng,tok,tr);v=ld.cache(eng,tok,va);ld.atomic_json(out/'idf.json',stats)
    chosen={}
    for mode in ('original','idf'):
        print('===',mode,'===',flush=True);d=ld.Decoder(tok.vocab,128,a.seed,'cpu');rng=np.random.default_rng(a.seed);xc=recache(x,tr,mode,stats);vc=recache(v,va,mode,stats);best=None;hist=[]
        for ep in range(1,a.epochs+1):
            t=ld.score(d,xc,a.batch,True,.003,rng);e=ld.score(d,vc,a.batch);h={'epoch':ep,'train':t,'validation':e}
            if ep==1 or ep%a.eval_every==0 or ep==a.epochs:
                g=metrics(generate(eng,tok,d,va,mode,stats));h['generation']=g;key=(g['exact'],-e['bits_per_byte']);
                if best is None or key>best:best=key;best_ep=ep;d.save(out/(mode+'.decoder.npz'),bh,tok.digest())
            hist.append(h);print(f'{mode} {ep}/{a.epochs} BPB {e["bits_per_byte"]:.4f} exact '+(f'{h["generation"]["exact"]:.1%}' if 'generation' in h else '-'),flush=True);ld.atomic_json(out/(mode+'.history.json'),hist)
        chosen[mode]=ld.Decoder.load(out/(mode+'.decoder.npz'),bh,tok.digest(),'cpu');report['results'][mode]={'best_epoch':best_ep,'validation_exact':best[0],'validation_bpb':-best[1]}
    del x,v,xc,vc
    # No test evaluation before both checkpoints are fixed.
    z=ld.cache(eng,tok,te);alt=[dict(r,prompt=te[(i+1)%len(te)]['prompt']) for i,r in enumerate(te)];zz=ld.cache(eng,tok,alt)
    for mode,d in chosen.items():
        c=ld.score(d,recache(z,te,mode,stats));s=ld.score(d,recache(zz,alt,mode,stats));g=generate(eng,tok,d,te,mode,stats);report['results'][mode].update(test=c,shuffled=s,conditioning_gap_bpb=s['bits_per_byte']-c['bits_per_byte'],generation=metrics(g),samples=g,checkpoint_sha256=ld.sha(out/(mode+'.decoder.npz')))
    groups={}
    for r in tr:
        if r.get('group','').startswith('paraphrase:'):groups.setdefault(r['group'].split(':',1)[1],r['answer'])
    stress=[dict(prompt=f'Мне нужно понять термин: {k}. Что он обозначает?',answer=v,split='test') for k,v in sorted(groups.items())]
    if stress:
        assert not ({r['prompt'] for r in stress}&{r['prompt'] for r in rows})
        for mode,d in chosen.items():
            g=generate(eng,tok,d,stress,mode,stats);report['results'][mode].update(stress_generation=metrics(g),stress_samples=g)
    report['idf_sha256']=ld.sha(out/'idf.json');ld.atomic_json(out/'grounding.json',report)
    print(json.dumps({k:{j:v for j,v in r.items() if j not in ('samples','stress_samples')} for k,r in report['results'].items()},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()

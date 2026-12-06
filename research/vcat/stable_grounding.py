"""0.3i: training-group word stability, held-out formulations, frozen-core ablation."""
import argparse, collections, hashlib, json, math
from pathlib import Path
import numpy as np
import torch
import grounding as g
import language_units as lu
import local_decoder as ld

MODES=('idf','stable','stable_no_core')
FRESH=('Каков смысл слова «{}»?','{} — о чём идёт речь?')
OLD='Мне нужно понять термин: {}. Что он обозначает?'

def fit(rows):
    idf=g.fit(rows)
    groups=collections.defaultdict(list)
    for r in rows:
        name=r.get('group','')
        if name.startswith('paraphrase:'):groups[name].append(set(g.terms(r['prompt'])))
    eligible=[v for v in groups.values() if len(v)>=2]
    if not eligible:raise ValueError('Need at least one training paraphrase group')
    freq=collections.Counter();peak={}
    for docs in eligible:
        counts=collections.Counter(w for doc in docs for w in doc)
        for w,n in counts.items():
            freq[w]+=1;peak[w]=max(peak.get(w,0),n/len(docs))
    # No group labels, answers or full prompts are saved in inference statistics.
    return {'idf':idf,'stable_weights':{w:peak[w]**2/freq[w] for w in sorted(freq)},'groups':len(eligible),'version':1}

def feature(prompt,mode,stats):
    if mode=='idf':return g.feature(prompt,'idf',stats['idf'])
    if mode not in MODES:raise ValueError('Unknown mode')
    x=np.zeros(ld.DIM,np.float32);weights=stats['stable_weights'];df=stats['idf']['df']
    def add(t,v):
        h=int.from_bytes(hashlib.blake2b(t.encode('utf8'),digest_size=8).digest(),'little');x[h%ld.DIM]+=v if h>>63 else -v
    for w in sorted(set(g.terms(prompt))):
        wt=weights.get(w,.003 if w in df else .0005)
        add('w:'+w,wt)
        z='^'+w+'$';ng=[z[i:i+k] for k in (3,4) for i in range(len(z)-k+1)]
        for t in ng:add('g:'+t,wt/max(1,len(ng))**.5)
    norm=float(np.linalg.norm(x));return x/max(norm,1e-8) if norm else x

class NoCore(ld.Decoder):
    def forward(self,base,q,prev,prev2,pos):
        return super().forward(torch.zeros_like(base),q,prev,prev2,pos)

def decoder_class(mode):return NoCore if mode=='stable_no_core' else ld.Decoder

def recache(c,rows,mode,stats):
    return dict(c,q=torch.from_numpy(np.stack([feature(r['prompt'],mode,stats) for r in rows])))

def gen(eng,tok,d,rows,mode,stats,max_new=80):
    return g.generate(eng,tok,d,rows,mode,stats,max_new,feature_fn=feature)

def probes(rows,templates):
    concepts={}
    for r in rows:
        group=r.get('group','')
        if r['split']=='train' and group.startswith('paraphrase:'):
            key=group.split(':',1)[1]
            if key in concepts and concepts[key]!=r['answer']:raise ValueError('Ambiguous concept answers')
            concepts[key]=r['answer']
    existing={r['prompt'] for r in rows};out=[]
    for template in templates:
        items=[dict(prompt=template.format(k),answer=v,split='test') for k,v in sorted(concepts.items())]
        if not items or existing.intersection(r['prompt'] for r in items):raise ValueError('Probe overlap')
        existing.update(r['prompt'] for r in items);out.append(items)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',required=True);p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--epochs',type=int,default=20);p.add_argument('--seed',type=int,default=42);p.add_argument('--batch',type=int,default=256);p.add_argument('--eval-every',type=int,default=4);a=p.parse_args()
    if not 1<=a.epochs<=100 or not 1<=a.threads<=32 or not 1<=a.batch<=2048 or not 1<=a.eval_every<=100:p.error('Invalid options')
    torch.set_num_threads(a.threads);rows=lu.load_rows(a.data);tr,va,te=([r for r in rows if r['split']==s] for s in ('train','val','test'))
    if not te:raise ValueError('Need test split')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);stats=fit(tr);ld.atomic_json(out/'stable_stats.json',stats)
    eng,tok,meta=lu.load(a.base,'cpu');bh=ld.sha(a.base);dh=ld.sha(a.data)
    report=dict(base_sha256=bh,data_sha256=dh,stats_sha256=ld.sha(out/'stable_stats.json'),fixture=meta['fixture'],seed=a.seed,split_audit=g.split_audit(rows),selection='maximum validation exact then minimum validation BPB; probes/test only after all checkpoints fixed',results={})
    print('Frozen train and validation caches',flush=True);x=ld.cache(eng,tok,tr);v=ld.cache(eng,tok,va);chosen={}
    report['cache_mib']=(x['allocated_bytes']+v['allocated_bytes'])/2**20
    seen={r['answer'] for r in tr};unseen=[r for r in va if r['answer'] not in seen]
    for mode in MODES:
        print('===',mode,'===',flush=True);d=decoder_class(mode)(tok.vocab,128,a.seed,'cpu');rng=np.random.default_rng(a.seed);xc=recache(x,tr,mode,stats);vc=recache(v,va,mode,stats);best=None;hist=[]
        for ep in range(1,a.epochs+1):
            t=ld.score(d,xc,a.batch,True,.003,rng);e=ld.score(d,vc,a.batch);h=dict(epoch=ep,train=t,validation=e)
            if ep==1 or ep%a.eval_every==0 or ep==a.epochs:
                h['generation']=g.metrics(gen(eng,tok,d,va,mode,stats));key=(h['generation']['exact'],-e['bits_per_byte'])
                if best is None or key>best:best=key;best_ep=ep;d.save(out/(mode+'.decoder.npz'),bh,tok.digest())
            hist.append(h);print(f'{mode} {ep}/{a.epochs} BPB {e["bits_per_byte"]:.4f} exact '+(f'{h["generation"]["exact"]:.1%}' if 'generation' in h else '-'),flush=True);ld.atomic_json(out/(mode+'.history.json'),hist)
        chosen[mode]=decoder_class(mode).load(out/(mode+'.decoder.npz'),bh,tok.digest(),'cpu');report['results'][mode]=dict(best_epoch=best_ep,validation_exact=best[0],validation_bpb=-best[1],checkpoint_sha256=ld.sha(out/(mode+'.decoder.npz')),params=sum(p.numel() for p in d.p.values()))
    del x,v,xc,vc
    z=ld.cache(eng,tok,te);alt=[dict(r,prompt=te[(i+1)%len(te)]['prompt']) for i,r in enumerate(te)];zz=ld.cache(eng,tok,alt)
    old,*fresh=probes(rows,(OLD,*FRESH))
    for mode,d in chosen.items():
        c=ld.score(d,recache(z,te,mode,stats));s=ld.score(d,recache(zz,alt,mode,stats));samples=gen(eng,tok,d,te,mode,stats);stress=gen(eng,tok,d,old,mode,stats);fs=[gen(eng,tok,d,r,mode,stats) for r in fresh];u=gen(eng,tok,d,unseen,mode,stats) if unseen else []
        report['results'][mode].update(test=c,shuffled=s,conditioning_gap_bpb=s['bits_per_byte']-c['bits_per_byte'],generation=g.metrics(samples),samples=samples,stress_generation=g.metrics(stress),stress_samples=stress,fresh_generation=[g.metrics(r) for r in fs],fresh_samples=fs,unseen_answer_validation=g.metrics(u) if u else None,unseen_answer_samples=u)
    report['probe_note']='All test/stress/fresh definitions have training-seen answers. Fresh templates are new to this dataset, not independent of experiment design. Unseen-answer validation is not an independent test and may overlap topics. NoCore zeroes frozen logits during both training and generation; core still executes for parity, not a performance comparison.'
    ld.atomic_json(out/'robustness.json',report)
    print(json.dumps({k:{j:v for j,v in r.items() if 'samples' not in j} for k,r in report['results'].items()},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()

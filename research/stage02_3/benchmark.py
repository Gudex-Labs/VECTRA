"""Controlled online codebook and recurrent synthetic next-token experiment. No text corpus."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ.setdefault(key,'1')
import argparse,json,time
from pathlib import Path
from dataclasses import replace
import numpy as np
from vectra import VectraConfig,VectraModel
from vectra.learning.codes import Codebook

MODES=('binary','zero-tail','binary_context_ema','adaptive_semantic')
TASKS=('cycle','delay')

def centroid_probe(seed):
    rng=np.random.default_rng(seed)
    c=replace(VectraConfig.profile('debug'),allow_updates=True)
    centers=rng.normal(size=(8,c.width)).astype('f'); ids=np.arange(4,12)
    y=rng.choice(ids,size=1024,p=np.array([.30,.22,.15,.10,.08,.06,.05,.04])); x=centers[y-4]+rng.normal(size=(len(y),c.width)).astype('f')*.6
    val=centers[:,None,:]+rng.normal(size=(8,512,c.width)).astype('f')*.6
    result={}
    for mode in ('binary_context_ema','adaptive_semantic'):
        book=Codebook(replace(c,code_mode=mode)); projection=book.arrays()['projection']; expected=np.tanh(val@projection).mean(1)
        for start in range(0,len(y),32): book.apply_semantic_update(book.propose_semantic_update(y[start:start+32],x[start:start+32]))
        a=book.arrays(); mse=np.mean((a['semantic'][ids]-expected)**2)
        result[mode]={'centroid_mse':float(mse),'counts':a['counts'][ids].tolist()}
    return result

def sequences(task,steps,batch,seed,ids):
    rng=np.random.default_rng(seed); g=np.empty((steps+1,batch),dtype=np.int64); g[:2]=rng.integers(4,size=(2,batch))
    for t in range(2,steps+1):
        g[t]=(g[t-1]+1)%4 if task=='cycle' else (g[t-1]+g[t-2])%4
    # Member chosen independently; exact next group predictable from recent history.
    return ids[g,rng.integers(4,size=g.shape)]

def evaluate(m,seq):
    s=m.initial_state(seq.shape[1]); total=correct=0.; count=0
    for x,y in zip(seq[:-1],seq[1:]):
        logits,s,_=m.forward_step(x,s); shifted=logits-logits.max(1,keepdims=True)
        total+=float((np.log(np.exp(shifted).sum(1))-shifted[np.arange(len(y)),y]).sum()); correct+=int((logits.argmax(1)==y).sum()); count+=len(y)
    return {'loss':total/count,'accuracy':correct/count,'tokens':count}

def run(a,task,mode,seed):
    ids=np.random.default_rng(seed+10000).choice(np.arange(4,260),size=16,replace=False).reshape(4,4)
    train=sequences(task,a.steps,a.batch,seed+20000,ids); val=sequences(task,a.eval_steps,a.batch,seed+30000,ids)
    c=replace(VectraConfig.profile('debug'),width=a.width,layers=a.layers,groups=4,active_groups=2,seed=seed,allow_updates=True,code_mode='adaptive_semantic' if mode=='zero-tail' else mode)
    m=VectraModel.initialize(c); initial=evaluate(m,val); s=m.initial_state(a.batch); start=time.perf_counter()
    for x,y in zip(train[:-1],train[1:]):
        _,ns,p=m.propose_streaming_step(x,s,y)
        if mode=='zero-tail': p=replace(p,semantic=None)
        m.apply_update(p); s=ns
    seconds=time.perf_counter()-start; after=evaluate(m,val)
    counts=np.bincount(train[1:].ravel(),minlength=c.vocab_size)+1
    baseline=float(-np.log(counts[val[1:]]/counts.sum()).mean())
    arrays=m.codebook.arrays(); seen=int(np.count_nonzero(arrays.get('counts',[])))
    # Cosine of raw context centroids, excluding zero rows; no assertion of linguistic meaning.
    similarity=None
    if seen:
        v=arrays['semantic'][ids.ravel()]; norm=np.linalg.norm(v,axis=1); valid=norm>1e-10; u=v/np.maximum(norm[:,None],1e-10); cos=u@u.T
        same=np.repeat(np.arange(4),4); within=(same[:,None]==same[None,:])&~np.eye(16,dtype=bool)&valid[:,None]&valid[None,:]; between=(same[:,None]!=same[None,:])&valid[:,None]&valid[None,:]
        if within.any() and between.any(): similarity=float(cos[within].mean()-cos[between].mean())
    return dict(task=task,mode=mode,seed=seed,initial_loss=initial['loss'],loss=after['loss'],accuracy=after['accuracy'],unigram_loss=baseline,seconds=seconds,train_tokens=a.steps*a.batch,eval_tokens=after['tokens'],seen_codes=seen,centroid_group_cosine_gap=similarity)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=160); p.add_argument('--eval-steps',type=int,default=48); p.add_argument('--batch',type=int,default=16); p.add_argument('--width',type=int,default=32); p.add_argument('--layers',type=int,default=3); p.add_argument('--seeds',type=int,nargs='+',default=[3801,3802,3803]); p.add_argument('--out',default='build/research/results_semantic.json'); a=p.parse_args()
    if min(a.steps,a.eval_steps)<2 or a.batch<1 or a.width<4 or a.width%4 or a.layers<1 or len(set(a.seeds))!=len(a.seeds): p.error('invalid experiment configuration')
    rows=[]; probes={str(s):centroid_probe(s) for s in a.seeds}
    for task in TASKS:
        for mode in MODES:
            for seed in a.seeds:
                r=run(a,task,mode,seed); rows.append(r); print(f'{task:5} {mode:20} seed={seed} loss={r["loss"]:.4f} accuracy={r["accuracy"]:.4f}',flush=True)
    aggregate={task:{mode:{key:float(np.mean([r[key] for r in rows if r['task']==task and r['mode']==mode])) for key in ('initial_loss','loss','accuracy','unigram_loss','seconds')} for mode in MODES} for task in TASKS}
    report=dict(config=vars(a),numpy=np.__version__,centroid_probe=probes,aggregate=aggregate,runs=rows,notes='All training uses NumPy SDK streaming Code SGD; synthetic token IDs, not text. zero-tail uses same dimensions and initial seed as adaptive, discards only semantic proposal. Binary has fewer decoder columns and different RNG consumption. No tuning.')
    output = Path(a.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); print(json.dumps(aggregate,indent=2))
if __name__=='__main__': main()

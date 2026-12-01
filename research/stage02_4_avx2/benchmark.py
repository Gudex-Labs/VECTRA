"""Compare S.2 with S.2 + AVX2 scans and candidate kernel."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time
import gc
from dataclasses import replace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True); p.add_argument('--device',choices=['cpu'],default='cpu')
    p.add_argument('--width',type=int); p.add_argument('--steps',type=int,default=12); p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--threads',type=int,default=4); p.add_argument('--repeats',type=int,default=2); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not (1<=a.steps<=100 and 1<=a.warmup<=10 and 1<=a.threads<=16 and 1<=a.repeats<=5): p.error('Invalid run bounds')
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[key]=str(a.threads)
    import numpy as np
    from vectra import VectraConfig,VectraModel
    from vectra.learning.fused_candidate import _load
    c=VectraConfig.from_json(a.config)
    if a.width: c=replace(c,width=a.width).validate()
    if c.dtype!='float32' or not c.allow_updates: p.error('FP32 trainable config required')
    from vectra.avx2_cpu import load, KEY
    os.environ.pop("VECTRA_RECURRENT_CPU_LIB", None)
    cuda=False; key=KEY
    path=os.environ.get(key)
    if not path: p.error('Set '+key+' to the compiled library')
    load(path)
    fused_path=os.environ.get('VECTRA_FUSED_CPU_LIB')
    if not fused_path: p.error('Set VECTRA_FUSED_CPU_LIB; S.2 must remain enabled in both modes')
    _load('cpu',fused_path)
    sync=lambda:None
    rng=np.random.default_rng(c.seed+3); ids=rng.integers(4,c.vocab_size,size=(a.steps+a.warmup+1,c.batch_size),dtype=np.int64)
    report=dict(config=c.to_dict(),device=a.device,threads=a.threads,steps=a.steps,warmup=a.warmup,repeats=a.repeats,runs=[])
    try:
        for repeat in range(a.repeats):
            for fused in (False,True) if repeat%2==0 else (True,False):
                if fused: os.environ[key]=path
                else: os.environ.pop(key,None)
                model=VectraModel.initialize(c,backend='torch' if cuda else 'numpy',device=a.device)
                state=model.initial_state(); durations=[]
                for i in range(a.steps+a.warmup):
                    sync(); t=time.perf_counter()
                    logits,state,proposal=model.propose_streaming_step(ids[i],state,ids[i+1],native=cuda,compact=not cuda)
                    model.apply_update(proposal,compact=not cuda); del proposal
                    sync(); elapsed=time.perf_counter()-t
                    if i>=a.warmup: durations.append(elapsed)
                    if not model.backend.finite(logits): raise RuntimeError('Nonfinite logits')
                logits=model.backend.to_numpy(logits).astype(np.float64)
                shifted=logits-logits.max(axis=-1,keepdims=True)
                loss=float((np.log(np.exp(shifted).sum(axis=-1))-shifted[np.arange(c.batch_size),ids[-1]]).mean())
                item=dict(mode='compiled' if fused else 'reference',repeat=repeat,commits=model.version,seconds=sum(durations),tokens_per_second=a.steps*c.batch_size/sum(durations),last_loss=loss,step_seconds=durations)
                report['runs'].append(item); print(json.dumps(item),flush=True)
                del model,state,logits; gc.collect()
                if cuda: torch.cuda.empty_cache()
    finally: os.environ[key]=path
    report['median_tokens_per_second']={m:statistics.median(r['tokens_per_second'] for r in report['runs'] if r['mode']==m) for m in ('reference','compiled')}
    s=report['median_tokens_per_second']; report['speedup']=s['compiled']/s['reference']
    report['note']='Full synthetic proposal + commit + state carry; S.2 candidate enabled in both modes; AVX2 checks and FP32 candidate only differ; S.3 disabled; excludes initialization and validation; no quality or long-run claim.'
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8'); print(json.dumps(s), 'speedup',report['speedup'])

if __name__=='__main__': main()

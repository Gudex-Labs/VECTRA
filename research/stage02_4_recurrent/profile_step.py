"""CPU cProfile of full streaming learning (Python-visible cumulative costs)."""
import argparse
import cProfile
import os
from pathlib import Path
import pstats
from dataclasses import replace

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--width',type=int)
    p.add_argument('--steps',type=int,default=6)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not 1<=a.steps<=100 or not 1<=a.threads<=16: p.error('Invalid step/thread count')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]=str(a.threads)
    import numpy as np
    from vectra import VectraConfig,VectraModel
    c=VectraConfig.from_json(a.config)
    if a.width: c=replace(c,width=a.width).validate()
    m=VectraModel.initialize(c); state=m.initial_state()
    ids=np.random.default_rng(c.seed+3).integers(4,c.vocab_size,size=(a.steps+2,c.batch_size),dtype=np.int64)
    def step(i,state):
        logits,state,proposal=m.propose_streaming_step(ids[i],state,ids[i+1],compact=True)
        m.apply_update(proposal,compact=True)
        return state
    state=step(0,state)
    pr=cProfile.Profile(); pr.enable()
    for i in range(1,a.steps+1): state=step(i,state)
    pr.disable()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('w',encoding='utf-8') as f:
        f.write(f'width={c.width} steps={a.steps} threads={a.threads} recurrent={bool(os.getenv("VECTRA_RECURRENT_CPU_LIB"))} fused={bool(os.getenv("VECTRA_FUSED_CPU_LIB"))}\nCumulative times overlap; cProfile adds overhead, not a native kernel profiler.\n')
        pstats.Stats(pr,stream=f).strip_dirs().sort_stats('cumulative').print_stats(45)
    print(a.out)
if __name__=='__main__': main()

"""Measure one-step proposal preparation (no training, no commits)."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from statistics import median
from unittest.mock import patch
import torch
from vectra import VectraConfig,VectraModel


def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cpu'); p.add_argument('--profile',default='nano',choices=['debug','small','nano']); p.add_argument('--batch',type=int,default=8); p.add_argument('--repeats',type=int,default=5); p.add_argument('--out',default='build/research/results_native.json'); args=p.parse_args()
    if args.batch<1 or args.repeats<1: p.error('positive batch and repeats required')
    torch.set_num_threads(1)
    c=replace(VectraConfig.profile(args.profile),allow_updates=True,local_rule='code_sgd',code_mode='binary',context_code_size=0,frozen_topology=True)
    m=VectraModel.initialize(c,backend='torch',device=args.device); b=m.backend; s=m.initial_state(args.batch)
    tokens=b.array([4+i%(c.vocab_size-4) for i in range(args.batch)],b.int64)
    targets=b.array([5+i%(c.vocab_size-5) for i in range(args.batch)],b.int64)
    sync=lambda: torch.cuda.synchronize(b.device) if b.device.startswith('cuda') else None
    original=b.to_numpy
    results={}
    for native in (False,True):
        times=[]; count=volume=0
        def counted(value):
            nonlocal count,volume
            count+=1; volume+=value.nbytes
            return original(value)
        # Warm up and release the proposal before timing.
        m.propose_streaming_step(tokens,s,targets,native=native); sync()
        with patch.object(b,'to_numpy',counted):
            for _ in range(args.repeats):
                sync(); start=perf_counter()
                out,end,proposal=m.propose_streaming_step(tokens,s,targets,native=native)
                sync(); times.append(perf_counter()-start)
                del out,end,proposal
        results['native' if native else 'historical']={'median_seconds':median(times),'bulk_to_numpy_calls_per_step':count/args.repeats,'bulk_to_numpy_logical_bytes_per_step':volume/args.repeats}
    assert m.version==0
    result=dict(torch=str(torch.__version__),device=b.device,profile=args.profile,batch=args.batch,repeats=args.repeats,commits=0,measurement='proposal only, synchronized; logical bytes passed to backend.to_numpy; excludes scalar sync, allocator and H2D copies',results=results)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    text=json.dumps(result,indent=2); print(text); output.write_text(text+'\n',encoding='utf-8')

if __name__=='__main__': main()

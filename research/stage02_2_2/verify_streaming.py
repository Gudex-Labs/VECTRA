"""Measure live returned layer trace arrays, not process RSS or GPU allocations.
No commits, no corpus, no model training. Run from architecture with PYTHONPATH=src.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch
import weakref

import numpy as np
from vectra import VectraConfig, VectraModel
import vectra.model as impl


def measure(model, tokens, state, targets, streaming, repeats):
    original = impl.block_forward
    refs = []
    peak = 0
    def watch(*args, **kwargs):
        nonlocal peak
        result = original(*args, **kwargs)
        trace = result[3]
        arrays = [trace.steps, trace.residual_norm, args[0]]
        arrays += [v for group in trace.groups if group is not None
                   for v in (group.rows, group.inputs, group.activation)]
        refs.extend(weakref.ref(v) for v in arrays)
        live = {id(v):v.nbytes for ref in refs if (v := ref()) is not None}
        peak = max(peak, sum(live.values()))
        return result
    def run():
        if streaming:
            logits, end, proposal = model.propose_streaming_step(tokens,state,targets)
        else:
            logits, end, trace = model.forward_step(tokens,state,return_trace=True)
            proposal = model.propose_update(trace,targets)
        return proposal
    run()  # warmup, no commit
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        proposal = run()
        samples.append(time.perf_counter()-start)
    with patch.object(impl,'block_forward',watch):
        proposal = run()
    return {'peak_live_trace_array_bytes':peak,
            'proposal_parameter_bytes':sum(v.nbytes for _,v in proposal.parameters),
            'median_seconds':statistics.median(samples)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--depths',nargs='+',type=int,default=[2,6,12,24])
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--out',type=Path,default=Path('build/research/results_streaming.json'))
    args=p.parse_args()
    if args.batch<1 or args.repeats<1: p.error('positive batch and repeats required')
    rng=np.random.default_rng(3901)
    tokens=rng.integers(4,260,size=args.batch)
    targets=rng.integers(4,260,size=args.batch)
    result=[]
    for depth in args.depths:
        c=replace(VectraConfig.profile('small'),width=args.width,layers=depth,allow_updates=True)
        model=VectraModel.initialize(c)
        state=model.initial_state(args.batch)
        old=measure(model,tokens,state,targets,False,args.repeats)
        new=measure(model,tokens,state,targets,True,args.repeats)
        assert old['proposal_parameter_bytes']==new['proposal_parameter_bytes']
        assert model.version==0
        row={'layers':depth,'runtime_state_bytes':state.nbytes(),'buffered':old,'streaming':new,
             'trace_reduction':1-new['peak_live_trace_array_bytes']/old['peak_live_trace_array_bytes']}
        result.append(row)
    report={'numpy':np.__version__,'width':args.width,'batch':args.batch,'repeats':args.repeats,
            'commits':0,'measurement':'logical unique live traced arrays at block return; excludes scratch, allocator, state, parameters and proposal','results':result}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()

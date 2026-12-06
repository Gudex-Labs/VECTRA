"""Matched packed/sparse comparison on the same records, seed and targets."""
import argparse, json
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from fast import Packed,run_packed
from sparse import Sparse
import vcat

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',default='vcat_data/teacher_ru_v02.jsonl'); p.add_argument('--device',default='cpu'); p.add_argument('--batches',default='8,16,32'); p.add_argument('--records',type=int,default=32); p.add_argument('--max-answer-bytes',type=int,default=64); p.add_argument('--threads',type=int,default=4); p.add_argument('--alpha',type=float,default=0); p.add_argument('--out',required=True); a=p.parse_args()
    from vectra import VectraConfig,VectraModel
    if a.records<1 or a.max_answer_bytes<1 or a.threads<1 or not 0<=a.alpha<=1: p.error('Invalid settings')
    torch.set_num_threads(a.threads); torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    for r in vcat.read_jsonl(a.data):
        if r['split']!='train': continue
        ids,q,start=vcat.encode_record(r); ids=ids[:start+1+a.max_answer_bytes]; rows.append((ids,{i:v for i,v in q.items() if i<len(ids)-1},start))
        if len(rows)>=a.records: break
    if not rows: raise ValueError('No training rows')
    device=torch.device(a.device); gpu=device.type=='cuda'
    c=replace(VectraConfig.profile('nano'),allow_updates=True).validate(); model=VectraModel.initialize(c,backend='numpy'); arrays=model.parameter_arrays(); results=[]
    for b in map(int,a.batches.split(',')):
        if b<1: raise ValueError('Batch must be positive')
        pair={}
        # Warm up outside measurements. Both timed runs use untouched identical weights.
        for cls in (Packed,Sparse):
            warm=cls(c,arrays,model.neighbors,device); ids,q,start=rows[0]; run_packed(warm,[(ids[:start+3],{},start)],1,a.alpha,True,0); del warm
        snapshots=[]
        for cls in (Packed,Sparse):
            m=cls(c,arrays,model.neighbors,device)
            if gpu: torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
            metrics=run_packed(m,rows,b,a.alpha,True,0)
            metrics['peak_cuda_allocated_mib']=torch.cuda.max_memory_allocated(device)/2**20 if gpu else None
            snapshots.append({k:x.detach().cpu().numpy().copy() for k,x in m.arrays().items()})
            del m
            pair[cls.__name__.lower()]=metrics
            print(f'{device} batch={b} {cls.__name__}: {metrics["bytes_per_second"]:.1f} B/s CE={metrics["ce_nats"]:.6f}',flush=True)
        left,right=snapshots; worst=0.
        for k,x in left.items():
            y=right[k]; worst=max(worst,float(np.max(np.abs(x-y))))
            np.testing.assert_allclose(x,y,atol=5e-5,rtol=5e-4,err_msg=k)
        if abs(pair['packed']['ce_nats']-pair['sparse']['ce_nats'])>1e-4: raise AssertionError('CE mismatch')
        results.append(dict(batch=b,**pair,max_parameter_abs_difference=worst,sparse_speedup=pair['sparse']['bytes_per_second']/pair['packed']['bytes_per_second']))
        del snapshots,left,right
    report=dict(device=torch.cuda.get_device_name(device) if gpu else 'CPU',records=len(rows),alpha=a.alpha,results=results)
    Path(a.out).write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()

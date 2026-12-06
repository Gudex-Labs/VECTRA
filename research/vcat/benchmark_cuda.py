"""Matched CUDA Packed vs native CUDA benchmark, same data, config and seed."""
import argparse, json, statistics
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from fast import Packed, run_packed
from cuda_engine import NativeCUDA
import vcat


def fixture_nano():
    # Standalone kernel test, not a substitute for real SDK validation.
    from test_fast import fixture
    c,_,_=fixture(); c.width=256; c.groups=8; c.layers=6; c.active_groups=4
    rng=np.random.default_rng(42); d=c.width//c.groups
    def r(shape,scale): return rng.normal(0,scale,shape).astype(np.float32)
    a={'embedding':r((260,c.width),1/np.sqrt(c.width)), 'head.weight':r((c.width,260),1/np.sqrt(c.width)), 'head.bias':np.zeros(260,np.float32)}
    e=tuple(tuple(tuple(sorted({j,(j-1)%c.groups})) for j in range(c.groups)) for _ in range(c.layers))
    for l in range(c.layers):
        for j in range(c.groups):
            k=f'group.{l}.{j}.'; a[k+'weight']=np.concatenate((r((d,2*d),1/np.sqrt(2*d)),r((d,d),.5/np.sqrt(d))),axis=1); a[k+'bias']=np.zeros(d,np.float32); a[k+'decoder']=r((d,9),1/np.sqrt(d)); a[k+'decoder_bias']=np.zeros(9,np.float32)
    return c,a,e


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',default='vcat_data/teacher_ru_v03.jsonl'); p.add_argument('--batches',default='8,16,32'); p.add_argument('--records',type=int,default=32); p.add_argument('--max-answer-bytes',type=int,default=64); p.add_argument('--threads',type=int,default=4); p.add_argument('--repeats',type=int,default=3); p.add_argument('--alpha',type=float,default=0); p.add_argument('--out',required=True); p.add_argument('--fixture',action='store_true',help='Standalone Nano-shaped random arrays; no SDK comparison'); a=p.parse_args()
    if min(a.records,a.max_answer_bytes,a.threads,a.repeats)<1 or not 0<=a.alpha<=1:p.error('Invalid settings')
    torch.set_num_threads(a.threads); torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    rows=[]
    for r in vcat.read_jsonl(a.data):
        if r['split']!='train':continue
        ids,q,start=vcat.encode_record(r); ids=ids[:start+1+a.max_answer_bytes]; rows.append((ids,{i:v for i,v in q.items() if i<len(ids)-1},start))
        if len(rows)>=a.records:break
    if not rows:raise ValueError('Empty corpus')
    if a.fixture:c,arrays,edges=fixture_nano()
    else:
        from vectra import VectraConfig,VectraModel
        c=replace(VectraConfig.profile('nano'),allow_updates=True); m=VectraModel.initialize(c); arrays=m.parameter_arrays(); edges=m.neighbors
    results=[]
    for batch in map(int,a.batches.split(',')):
        if not 1<=batch<=512:raise ValueError('Invalid batch')
        times={}; final={}; snaps={}
        for cls in (Packed,NativeCUDA):
            m=cls(c,arrays,edges,"cuda"); ids,q,start=rows[0]; run_packed(m,[(ids[:start+3],{},start)],1,0,True,0)
            times[cls.__name__]=[]
            del m
        torch.cuda.synchronize()
        # Alternate order to reduce systematic warm-up bias.
        worst=0.
        for rep in range(a.repeats):
            for cls in ((Packed,NativeCUDA) if rep%2==0 else (NativeCUDA,Packed)):
                m=cls(c,arrays,edges,"cuda"); torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();r=run_packed(m,rows,batch,a.alpha,True,0);r["peak_cuda_allocated_mib"]=torch.cuda.max_memory_allocated()/2**20; key=cls.__name__; times[key].append(r['seconds']); final[key]=r; snaps[key]={k:v.cpu().numpy().copy() for k,v in m.arrays().items()}; print(f'batch={batch} repeat={rep+1} {key}: {r["bytes_per_second"]:.1f} B/s CE={r["ce_nats"]:.6f}',flush=True)
                del m
            for k,x in snaps['Packed'].items():
                y=snaps['NativeCUDA'][k]; worst=max(worst,float(np.max(np.abs(x-y)))); np.testing.assert_allclose(x,y,atol=5e-5,rtol=5e-4,err_msg=k)
            l,r=final['Packed'],final['NativeCUDA']; assert l['bytes']==r['bytes'] and l['updates']==r['updates']; assert abs(l['ce_nats']-r['ce_nats'])<1e-4
        for key,val in final.items():val['seconds_median']=statistics.median(times[key]);val['bytes_per_second_median']=val['bytes']/val['seconds_median'];val['times_seconds']=times[key]
        results.append(dict(batch=batch,packed=l,native=r,max_parameter_abs_difference=worst,speedup=r['bytes_per_second_median']/l['bytes_per_second_median']))
    report=dict(device=torch.cuda.get_device_name(0),source='standalone Nano-shaped fixture' if a.fixture else 'original SDK Nano',records=len(rows),threads=a.threads,alpha=a.alpha,results=results)
    Path(a.out).write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()

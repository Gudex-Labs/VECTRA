"""Short, reproducible SDK vs packed benchmark on real teacher records."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import torch
import numpy as np
import vcat
from fast import from_sdk,run_packed


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='vcat_data/teacher.jsonl'); p.add_argument('--device',default='cuda'); p.add_argument('--profile',default='nano'); p.add_argument('--records',type=int,default=8); p.add_argument('--batch-study-records',type=int,default=32); p.add_argument('--max-answer-bytes',type=int,default=48); p.add_argument('--batches',default='8,32'); p.add_argument('--out',default='vcat_benchmark.json'); p.add_argument('--threads',type=int,default=2); a=p.parse_args()
    from vectra import VectraConfig,VectraModel
    torch.set_num_threads(a.threads); torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    for r in vcat.read_jsonl(a.data):
        if r['split']!='train': continue
        ids,q,start=vcat.encode_record(r); ids=ids[:start+1+a.max_answer_bytes]; q={i:p for i,p in q.items() if i<len(ids)-1}; rows.append((ids,q,start))
        if len(rows)>=max(a.records,a.batch_study_records): break
    if not rows: raise ValueError('No teacher records')
    study_rows=rows[:a.batch_study_records]; rows=rows[:a.records]
    batches=[int(x) for x in a.batches.split(',')]; base=batches[0]; c=replace(VectraConfig.profile(a.profile),batch_size=base,allow_updates=True)
    def init(): return VectraModel.initialize(c,backend='torch',device=a.device)
    model=init(); initial=init()
    def reset_peak():
        if a.device.startswith('cuda'): torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    def peak(): return torch.cuda.max_memory_allocated()/2**20 if a.device.startswith('cuda') else None
    # Warm both paths on short input; do not reuse changed model.
    short=[(ids[:start+3],{},start) for ids,_,start in rows[:1]]
    vcat.run_epoch(init(),short,1,.5,True,0); run_packed(from_sdk(initial),short,1,.5,True,0)
    reset_peak(); old=vcat.run_epoch(model,rows,base,.5,True,0); old['peak_cuda_allocated_mib']=peak(); old['bytes_per_second']=old['bytes']/old['seconds']
    report={'device':torch.cuda.get_device_name() if a.device.startswith('cuda') else 'CPU','records':len(rows),'profile':a.profile,'reference_batch':base,'reference':old,'packed':[]}
    for b in [base]:
        engine=from_sdk(initial); reset_peak(); new=run_packed(engine,rows,b,.5,True,0); new['peak_cuda_allocated_mib']=peak(); new['speedup_vs_reference']=new['bytes_per_second']/old['bytes_per_second']
        if b==base:
            expected=model.parameter_arrays(); worst=0.
            for k,t in engine.arrays().items():
                got=t.detach().cpu().numpy(); worst=max(worst,float(np.max(np.abs(got-expected[k]))))
                np.testing.assert_allclose(got,expected[k],rtol=5e-4,atol=5e-5,err_msg=k)
            new['max_parameter_abs_difference']=worst
            if abs(new['ce_nats']-old['ce_nats'])>1e-4: raise AssertionError('CE parity failure')
        report['packed'].append(new)
    report['batch_study'] = []
    for b in batches:
        engine=from_sdk(initial); reset_peak(); new=run_packed(engine,study_rows,b,.5,True,0); new['peak_cuda_allocated_mib']=peak(); report['batch_study'].append(new)
    Path(a.out).write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))

if __name__=='__main__': main()

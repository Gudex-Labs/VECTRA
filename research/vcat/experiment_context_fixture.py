"""Standalone Nano-shaped AVX2 fixture experiment, not SDK checkpoint validation."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from benchmark_native import fixture_nano
from native_engine import NativeCPU
from fast import run_packed
import context_memory as cm
import context_probe as cp
import vcat

class FixtureCore:
    def __init__(self,engine):self.engine=engine;self.valid=torch.ones(1,dtype=torch.bool);self.mask=torch.zeros(1,dtype=torch.bool);self.probs=torch.zeros((1,260));self.y=torch.zeros(1,dtype=torch.long)
    def initial(self):return self.engine.state(1)
    def step(self,token,state):
        z,state=self.engine.step(torch.tensor([token]),self.y,self.valid,self.mask,self.probs,self.mask,state,0.,False);return z[0].numpy(),state

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);a=p.parse_args();torch.set_num_threads(1)
    c,w,e=fixture_nano();model=NativeCPU(c,w,e);rows=cp.records();tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val'];enc=[vcat.encode_record(r) for r in tr];rng=np.random.default_rng(43)
    for i in range(20):
        m=run_packed(model,[enc[j] for j in rng.permutation(len(enc))],8,0,True,0)
        if (i+1)%5==0:print(f'Core epoch {i+1}: {m["ce_nats"]:.4f}',flush=True)
    core=FixtureCore(model);mem=cm.Memory();before=cm.probe_metrics(core,mem,va);items=cm.prepare(core,tr,512);vitems=cm.prepare(core,va,512);best=cm.metrics(mem,vitems)['ce'];best_w=mem.w.copy();best_epoch=0;rng=np.random.default_rng(43)
    for i in range(100):
        cm.fit_epoch(mem,items,rng,2.,8);val=cm.metrics(mem,vitems)
        if val['ce']<best:best=val['ce'];best_w=mem.w.copy();best_epoch=i+1
    mem.w[:]=best_w;after=cm.probe_metrics(core,mem,va)
    report=dict(source='standalone Nano-shaped random arrays, native AVX2; not original SDK',core_epochs=20,adapter_epochs=100,best_epoch=best_epoch,base=before,memory=after,parameters=int(mem.w.size),stress_base=cm.probe_metrics(core,cm.Memory(),cm.stress_rows()),stress_memory=cm.probe_metrics(core,mem,cm.stress_rows()))
    Path(a.out).write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()

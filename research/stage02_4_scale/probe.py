"""Bounded CPU capacity experiment. No changes to model mathematics or routing ratio."""
import argparse
import ctypes
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30
MIB = 1 << 20


def available_ram():
    if sys.platform == 'win32':
        class Status(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in ('total','available','total_page','available_page','total_virtual','available_virtual','extended')]
        s=Status(); s.length=ctypes.sizeof(s)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            raise ctypes.WinError()
        return int(s.available)
    if sys.platform.startswith('linux'):
        info={line.split(':')[0]: int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:', 'MemFree:'))}
        avail=info.get('MemAvailable',info['MemFree'])
        # Respect a cgroup-v2 memory cap if exposed. No swap counted.
        try:
            limit=Path('/sys/fs/cgroup/memory.max').read_text().strip()
            if limit!='max': avail=min(avail,max(0,int(limit)-int(Path('/sys/fs/cgroup/memory.current').read_text())))
        except (OSError,ValueError): pass
        return avail
    raise RuntimeError('Windows/Linux required')


def make_config(a, width, budget):
    from vectra import VectraConfig
    from vectra.config import MemoryConfig
    c=replace(VectraConfig.profile('nano'), width=width, layers=a.layers, groups=a.groups,
              active_groups=a.active_groups, batch_size=a.batch, allow_updates=True,
              seed=a.seed, ram_budget_bytes=budget)
    if a.features=='full':
        c=replace(c, memory=MemoryConfig(enabled=True,protection=True), usage_balance=True,
                  frozen_topology=False, max_reason_steps=2, code_mode='adaptive_semantic')
    return c


def bounds(c, compact=True):
    from vectra.checkpoint import _MAX_FILE, _MAX_MANIFEST, _MAX_RECORDS
    e=c.estimate(c.batch_size); t=c.estimate(c.batch_size,trace=True)
    p=e['parameter_bytes_upper']; largest=max(c.d*c.d*(min(4 if not c.frozen_topology else 2,c.groups)+1),c.vocab_size*c.width,c.d*c.code_size,c.code_size)*c.itemsize
    trace=(t['transient_bytes']-e['transient_bytes'])//c.layers
    # Same upper guard as compact model method, plus existing base estimate.
    step=e['budget_estimate_bytes']+(2*p+4*largest if compact else 6*p)+trace
    arrays=p+e['fixed_bytes']+e['semantic_bytes']+e['runtime_state_bytes']
    records=4*c.layers*c.groups+12
    # Generous allowance for zip entry names/headers and manifest.
    archive=arrays+records*2048+_MAX_MANIFEST+4096
    restore=e['budget_estimate_bytes']+2*arrays
    return dict(trainable_upper=e['trainable_numel_upper'],feedback=e['feedback_numel'],
                learned_upper=e['trainable_numel_upper']+e['feedback_numel'],parameter_bytes_upper=p,
                step_guard_bytes=step,restore_guard_bytes=restore,checkpoint_upper_bytes=archive,
                eligible=max(step,restore)<=c.ram_budget_bytes and archive<_MAX_FILE and records<=_MAX_RECORDS)


def plan(a,budget):
    # Widths are constrained to multiples of groups*8; this is a search family,
    # not an assertion of the global optimal network shape.
    align=a.groups*8
    def case(i):
        c=make_config(a,i*align,budget); b=bounds(c,not a.legacy)
        if a.max_parameters and b['learned_upper']>a.max_parameters: b['eligible']=False
        return c,b
    low=max(1,(64+align-1)//align); high=65536//align
    if high<low or not case(low)[1]['eligible']: return []
    while low<high:
        mid=(low+high+1)//2
        if case(mid)[1]['eligible']: low=mid
        else: high=mid-1
    indices=sorted(set(max(1, min(low, int(low*f))) for f in (.15,.35,.55,.75,.9,1.0)))
    indices=[i for i in indices if i*align>=64]
    return [dict(config=case(i)[0].to_dict(),**case(i)[1]) for i in indices]


def worker(a):
    from vectra import VectraConfig, VectraModel
    from vectra.checkpoint import save_checkpoint,load_checkpoint
    import numpy as np
    # Reuse the previously checked RSS collector, not an allocator estimate.
    sys.path.insert(0,str(ROOT/'research/stage02_2_4'))
    from benchmark import rss,Sampler
    c=VectraConfig.from_json(a.config)
    b=bounds(c,not a.legacy)
    if not b['eligible'] or max(b['step_guard_bytes'],b['restore_guard_bytes']) > available_ram()-a.reserve_mib*MIB:
        raise RuntimeError('Available physical memory or SDK bound insufficient')
    start=time.perf_counter(); cpu0=time.process_time()
    with Sampler() as sample:
        m=VectraModel.initialize(c); s=m.initial_state(c.batch_size)
        inv=m.parameter_inventory(); counts={k:sum(x['numel'] for x in inv if x['category']==k) for k in ('trainable','feedback','fixed','semantic_state')}
        rng=np.random.default_rng(c.seed+1); ids=rng.integers(4,260,size=(a.steps+1,c.batch_size),dtype=np.int64)
        init_seconds=time.perf_counter()-start
        t=time.perf_counter(); cpu_t=time.process_time()
        for i in range(a.steps):
            logits,ns,p=m.propose_streaming_step(ids[i],s,ids[i+1],compact=not a.legacy)
            m.apply_update(p,compact=not a.legacy); del p; s=ns
            if not np.isfinite(logits).all() or m.version!=i+1: raise RuntimeError('Invalid update')
        train_seconds=time.perf_counter()-t; train_cpu_seconds=time.process_time()-cpu_t
        # Test actual inference and save/restore, not only allocation.
        x=ids[-1]; expected,_,_=m.forward_step(x,s)
        state_bytes=s.nbytes(); inventory_bytes=sum(x['bytes'] for x in inv)
        with tempfile.TemporaryDirectory(dir=a.scratch,prefix='vectra-scale-') as tmp:
            path=Path(tmp)/'capacity.vectra'
            if shutil.disk_usage(tmp).free < 3*b['checkpoint_upper_bytes']+128*MIB:
                raise RuntimeError('Insufficient disk space for checkpoint roundtrip')
            save_checkpoint(m,path,include_state=True,state=s); checkpoint_bytes=path.stat().st_size
            del m,s,ns
            m,s=load_checkpoint(path,return_state=True)
            actual,_,_=m.forward_step(x,s)
            np.testing.assert_array_equal(actual,expected)
            if m.version!=a.steps: raise RuntimeError('Checkpoint cursor mismatch')
        current,peak=rss()
    return dict(status='ok',counts=counts,commits=m.version,inventory_bytes=inventory_bytes,
                state_bytes=state_bytes,checkpoint_bytes=checkpoint_bytes,checkpoint_roundtrip=True,
                peak_rss_bytes=max(peak,sample.peak),current_rss_bytes=current,
                init_seconds=init_seconds,train_seconds=train_seconds,tokens_per_second=a.steps*c.batch_size/train_seconds,
                process_cpu_percent=100*train_cpu_seconds/train_seconds/max(1,os.cpu_count() or 1),
                total_seconds=time.perf_counter()-start,total_cpu_seconds=time.process_time()-cpu0)


def run_case(a,case,folder,env):
    config=folder/'case.json'; config.write_text(json.dumps(case['config']),encoding='utf-8')
    log=folder/'worker.log'
    cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--worker','--config',str(config),
         '--steps',str(a.steps),'--reserve-mib',str(a.reserve_mib),'--scratch',str(folder)]
    if a.legacy: cmd.append('--legacy')
    # File-backed output avoids pipe deadlock. Watch available physical RAM while worker runs.
    reason=None
    with log.open('wb') as f:
        p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
        start=time.monotonic()
        try:
            while p.poll() is None:
                if available_ram()<a.reserve_mib*MIB:
                    reason='Physical RAM reserve reached'; p.terminate(); break
                if time.monotonic()-start>a.timeout:
                    reason='Worker timeout'; p.terminate(); break
                time.sleep(.15)
        finally:
            if p.poll() is None:
                p.terminate()
                try: p.wait(5)
                except subprocess.TimeoutExpired: p.kill(); p.wait()
    raw=log.read_text(encoding='utf-8',errors='replace')
    if reason or p.returncode!=0:
        return dict(status='error',error=reason or raw[-2500:] or f'worker exit {p.returncode}')
    try: return json.loads(raw)
    except ValueError: return dict(status='error',error=raw[-2500:])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',choices=['nano','full'],default='nano')
    p.add_argument('--layers',type=int,default=6); p.add_argument('--groups',type=int,default=8); p.add_argument('--active-groups',type=int,default=4)
    p.add_argument('--batch',type=int,default=32); p.add_argument('--steps',type=int,default=3); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=5301); p.add_argument('--reserve-mib',type=int,default=1536)
    p.add_argument('--budget-mib',type=int,default=5120); p.add_argument('--max-parameters',type=int,default=0)
    p.add_argument('--timeout',type=int,default=300); p.add_argument('--legacy',action='store_true'); p.add_argument('--plan-only',action='store_true')
    p.add_argument('--out',type=Path,default=Path('build/research/results_scale.json')); p.add_argument('--scratch',type=Path,default=Path('build/research'))
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS); p.add_argument('--config',type=Path,help=argparse.SUPPRESS)
    a=p.parse_args(argv)
    if not (1<=a.layers<=64 and 2<=a.groups<=64 and 1<=a.active_groups<=a.groups and 1<=a.batch<=64 and 1<=a.steps<=100 and 1<=a.threads<=16 and 1024<=a.reserve_mib and 64<=a.budget_mib<=5120 and a.max_parameters>=0 and 10<=a.timeout<=1800 and 0<=a.seed<2**32-1): p.error('Invalid capacity or safety settings')
    if a.worker:
        print(json.dumps(worker(a),allow_nan=False)); return
    env=os.environ.copy()
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'): env[k]=str(a.threads)
    available=available_ram(); budget=min(a.budget_mib*MIB,available-a.reserve_mib*MIB-256*MIB)
    if budget<64*MIB: p.error('Not enough available physical RAM after reserve')
    cases=plan(a,budget); a.out.parent.mkdir(parents=True,exist_ok=True); a.scratch.mkdir(parents=True,exist_ok=True)
    selected=a.out.with_name(a.out.stem+'_best_config.json')
    if selected.exists() and not a.plan_only: p.error(f'Move previous result first: {selected}')
    report=dict(stage='02.4.scale',features=a.features,compact=not a.legacy,available_at_start_bytes=available,budget_bytes=budget,reserve_bytes=a.reserve_mib*MIB,threads=a.threads,steps=a.steps,plan_only=a.plan_only,cases=cases,results=[],best=None)
    def save():
        tmp=a.out.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8'); os.replace(tmp,a.out)
    save()
    for case in cases:
        print(f'width={case["config"]["width"]:5d} learned_upper={case["learned_upper"]:,} guard={case["step_guard_bytes"]/GIB:.2f} GiB',flush=True)
        if a.plan_only: continue
        with tempfile.TemporaryDirectory(dir=a.scratch,prefix='vectra-probe-') as tmp:
            result=run_case(a,case,Path(tmp),env)
        report['results'].append(dict(case=case,result=result)); save()
        if result['status']!='ok':
            print('STOP: '+result['error'],flush=True); break
        print(f'PASS {sum(result["counts"][k] for k in ("trainable","feedback")):,} learned; RSS={result["peak_rss_bytes"]/MIB:.1f} MiB; {result["tokens_per_second"]:.1f} tokens/s',flush=True)
        report['best']=dict(case=case,result=result); save()
        selected.write_text(json.dumps(case['config'],indent=2)+'\n',encoding='utf-8')
    print(f'Report: {a.out}',flush=True)
    if report['best']: print(f'Best confirmed configuration: {selected}',flush=True)
    elif not a.plan_only: sys.exit(1)

if __name__=='__main__': main()

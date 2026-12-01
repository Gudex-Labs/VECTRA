"""Isolated full local-update resource measurements; synthetic IDs only, no corpus."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import threading
import time

MODES = ('numpy-buffered', 'numpy-streaming', 'torch-cpu-historical',
         'torch-cpu-native', 'cuda-historical', 'cuda-native')


def rss():
    """Current and lifetime peak resident bytes; Windows working set / Linux RSS."""
    if sys.platform == 'win32':
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                    'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                    'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        get = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        get.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        get.restype = wintypes.BOOL
        c = Counters(); c.cb = ctypes.sizeof(c)
        if not get(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(c.WorkingSetSize), int(c.PeakWorkingSetSize)
    if sys.platform.startswith('linux'):
        fields = {}
        with open('/proc/self/status', encoding='ascii') as f:
            for line in f:
                if line.startswith(('VmRSS:', 'VmHWM:')):
                    key, value = line.split(':', 1); fields[key] = int(value.split()[0])*1024
        return fields['VmRSS'], fields['VmHWM']
    raise RuntimeError('RSS collector supports Windows and Linux only')


class Sampler:
    def __init__(self):
        self.stop = threading.Event(); self.peak = rss()[0]; self.error = None; self.samples = 1
        self.thread = threading.Thread(target=self.run, daemon=True)
    def run(self):
        try:
            while not self.stop.wait(.005):
                self.peak = max(self.peak, rss()[0]); self.samples += 1
        except Exception as e:
            self.error = str(e)
    def __enter__(self):
        self.thread.start(); return self
    def __exit__(self, *exc):
        self.stop.set(); self.thread.join(); self.peak = max(self.peak, rss()[0]); self.samples += 1
        if self.error and exc[0] is None: raise RuntimeError(self.error)


def worker(a):
    from dataclasses import replace
    import numpy as np
    from vectra import VectraConfig, VectraModel
    mode = a.modes[0]; batch = a.batches[0]
    is_cuda = mode.startswith('cuda-'); use_torch = not mode.startswith('numpy-')
    native = mode.endswith('-native'); buffered = mode.endswith('-buffered')
    torch = None; device = a.cuda_device if is_cuda else 'cpu'
    if use_torch:
        import torch
        torch.set_num_threads(a.threads)
        torch.set_num_interop_threads(1)
        if is_cuda and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    sync = (lambda: torch.cuda.synchronize(device)) if is_cuda else (lambda: None)
    c = replace(VectraConfig.profile(a.profile), allow_updates=True, batch_size=batch,
                seed=a.seed, local_rule='code_sgd', code_mode='binary', context_code_size=0,
                frozen_topology=True)
    m = VectraModel.initialize(c, backend='torch' if use_torch else 'numpy', device=device)
    b = m.backend; s = m.initial_state(batch)
    # Adjacent synthetic IDs, preallocated outside measured region; no padding.
    rng = np.random.default_rng(a.seed+1)
    ids = b.array(rng.integers(4,c.vocab_size,size=(a.warmup+a.steps+1,batch)), b.int64)
    def step(i, state):
        if buffered:
            logits, end, trace = m.forward_step(ids[i],state,return_trace=True)
            proposal = m.propose_update(trace,ids[i+1]); del trace
        else:
            logits, end, proposal = m.propose_streaming_step(ids[i],state,ids[i+1],native=native)
        m.apply_update(proposal)
        return logits,end
    for i in range(a.warmup):
        logits,s = step(i,s)
    sync(); version = m.version
    if version != a.warmup: raise RuntimeError('Unexpected warmup commit count')
    base_rss, base_hwm = rss()
    gpu = None
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        free,total = torch.cuda.mem_get_info(device)
        gpu = dict(baseline_allocated_bytes=torch.cuda.memory_allocated(device),
                   baseline_reserved_bytes=torch.cuda.memory_reserved(device),
                   device_free_before_bytes=free, device_total_bytes=total,
                   name=torch.cuda.get_device_name(device), capability=list(torch.cuda.get_device_capability(device)))
    times=[]
    with Sampler() as sample:
        start_total=time.perf_counter()
        for i in range(a.warmup,a.warmup+a.steps):
            start=time.perf_counter(); logits,s=step(i,s); sync()
            times.append(time.perf_counter()-start)
        elapsed=time.perf_counter()-start_total
        end_rss,end_hwm=rss()
    if m.version-version != a.steps: raise RuntimeError('Unexpected measured commit count')
    if gpu is not None:
        gpu.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                   end_allocated_bytes=torch.cuda.memory_allocated(device),
                   end_reserved_bytes=torch.cuda.memory_reserved(device))
        gpu['peak_allocated_above_baseline_bytes']=gpu['peak_allocated_bytes']-gpu['baseline_allocated_bytes']
    # Readback strictly after memory/time measurements; diagnostic, not quality evidence.
    pred=b.to_numpy(logits).astype(np.float64); target=b.to_numpy(ids[-1])
    if not np.isfinite(pred).all(): raise RuntimeError('Nonfinite final logits')
    v=pred-pred.max(axis=1,keepdims=True)
    loss=float(np.mean(np.log(np.exp(v).sum(axis=1))-v[np.arange(batch),target]))
    inventory=m.parameter_inventory()
    return dict(status='ok',mode=mode,backend=b.name,device=b.device,batch=batch,
                profile=a.profile,threads=a.threads,seed=a.seed,width=c.width,layers=c.layers,
                versions={'python':platform.python_version(),'numpy':np.__version__,
                          'torch':str(torch.__version__) if torch else None},
                warmup_commits=a.warmup,measured_commits=a.steps,final_version=m.version,
                elapsed_seconds=elapsed,median_step_seconds=statistics.median(times),
                step_seconds=times,tokens_per_second=batch*a.steps/elapsed,
                last_preupdate_loss=loss,parameter_inventory_bytes=sum(x['bytes'] for x in inventory),
                runtime_state_bytes=s.nbytes(),
                ram={'baseline_rss_bytes':base_rss,'baseline_lifetime_peak_bytes':base_hwm,
                     'sampled_phase_peak_rss_bytes':max(sample.peak,end_rss), 'samples':sample.samples,
                     'end_rss_bytes':end_rss,'lifetime_peak_at_end_bytes':end_hwm},gpu=gpu)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES[:4]))
    p.add_argument('--batches',nargs='+',type=int,default=[8,32]); p.add_argument('--profile',choices=['debug','small','nano'],default='nano')
    p.add_argument('--steps',type=int,default=12); p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--threads',type=int,default=1); p.add_argument('--seed',type=int,default=4901)
    p.add_argument('--cuda-device',default='cuda:0'); p.add_argument('--out',type=Path,default=Path('build/research/results_resources.json'))
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not (1<=a.steps<=100 and 1<=a.warmup<=10 and 1<=a.threads<=16 and 0<=a.seed<2**32-1 and all(1<=x<=128 for x in a.batches)):
        p.error('steps 1..100, warmup 1..10, threads 1..16, batch 1..128, valid seed required')
    if not a.cuda_device.startswith('cuda:'): p.error('explicit CUDA device required')
    if a.worker:
        if len(a.modes)!=1 or len(a.batches)!=1: p.error('one case per worker')
        print(json.dumps(worker(a),allow_nan=False)); return
    env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        env[key]=str(a.threads)
    rows=[]; a.out.parent.mkdir(parents=True,exist_ok=True)
    report={'stage':'02.2.4','platform':platform.platform(),'processor':platform.processor(),
            'measurement':'isolated process per case; full forward+proposal+commit+state carry, synchronized per step; RSS sampled 5 ms plus lifetime peak; CUDA allocator only; synthetic IDs, not language training',
            'results':rows}
    for batch in a.batches:
        for mode in a.modes:
            cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--worker','--modes',mode,'--batches',str(batch),
                 '--profile',a.profile,'--steps',str(a.steps),'--warmup',str(a.warmup),'--threads',str(a.threads),
                 '--seed',str(a.seed),'--cuda-device',a.cuda_device]
            try:
                r=subprocess.run(cmd,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=600)
                if r.returncode: raise RuntimeError(r.stderr[-4000:] or f'worker exit {r.returncode}')
                row=json.loads(r.stdout)
                print(f'{mode:24} batch={batch:3} {row["tokens_per_second"]:9.2f} tokens/s',flush=True)
            except (RuntimeError,ValueError,subprocess.TimeoutExpired) as e:
                row=dict(status='error',mode=mode,batch=batch,error=str(e)); print(f'{mode} batch={batch}: ERROR {e}',file=sys.stderr,flush=True)
            rows.append(row)
            a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f'Report: {a.out}',flush=True)
    if any(x['status']!='ok' for x in rows): sys.exit(1)

if __name__=='__main__': main()

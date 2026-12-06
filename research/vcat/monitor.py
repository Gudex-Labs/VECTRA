"""Live VECTRA training dashboard. No optional UI packages required."""
import json, math, os, sys, time, threading, subprocess
from pathlib import Path
import fast, vcat

class GPUProbe:
    def __init__(self):
        self.value=None; self.stop=threading.Event(); self.thread=None
    def start(self):
        self.thread=threading.Thread(target=self.run,daemon=True); self.thread.start()
    def run(self):
        while not self.stop.is_set():
            try:
                p=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=2,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                records={}
                for line in p.stdout.splitlines():
                    i,u,m,t,temp=(x.strip() for x in line.split(',')); records[int(i)]=dict(util=float(u),used=float(m),total=float(t),temperature=float(temp))
                self.value=records
            except (OSError,ValueError,subprocess.SubprocessError): self.value=None
            self.stop.wait(2)
    def close(self):
        self.stop.set()
        if self.thread: self.thread.join(timeout=3)

def duration(s):
    if s is None or not math.isfinite(s): return '--:--:--'
    n=max(0,int(s)); return f'{n//3600:02d}:{n//60%60:02d}:{n%60:02d}'

class Monitor:
    def __init__(self, stream=None, gpu=None):
        self.stream=stream or sys.stdout; self.probe=gpu or GPUProbe(); self.epochs=0; self.epoch=0; self.phase='setup'; self.started=time.perf_counter(); self.path=None; self.best=None; self.previous=None; self.is_tty=self.stream.isatty(); self.device='cpu'
    def emit(self, data):
        if self.path:
            with self.path.open('a',encoding='utf-8') as f: f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
    def line(self,s):
        print(s,file=self.stream,flush=True)
    def event(self,name,**data):
        if name=='setup':
            self.epochs=data['epochs']; self.device=data['device']; self.path=Path(data['out'])/'monitor.jsonl'; self.path.parent.mkdir(parents=True,exist_ok=True)
            if self.device.startswith('cuda'): self.probe.start()
            self.line(f"\nVECTRA RESEARCH / VCAT 0.3 | {self.device.upper()} | {os.environ.get('VCAT_ENGINE','packed')}\nTrain: {data['train_records']} records | Validation: {data['val_records']} | Batch: {data['batch']}\n")
        elif name=='phase':
            self.epoch=data['epoch']; self.phase=data['phase']; self.line(f"\n[{self.epoch}/{self.epochs}] {self.phase.upper()}")
        elif name=='resume':
            # Restore best validation for an existing report, including earlier epochs.
            report=self.path.parent/'report.json'
            if report.exists():
                hist=json.loads(report.read_text(encoding='utf-8'))['history']; best=min(hist,key=lambda x:x['validation']['ce_nats']); self.best=(best['validation']['ce_nats'],best['checkpoint'])
        elif name=='epoch':
            val=data['validation']; ce=val['ce_nats']; self.previous=ce
            if self.best is None or ce<self.best[0]: self.best=(ce,data['checkpoint'])
            self.line(f"Validation: CE={ce:.4f} | PPL={val['perplexity']:.2f} | Accuracy={val['accuracy']:.2%} | Best: {self.best[1]}")
            marker=self.path.parent/'best_checkpoint.json'; tmp=marker.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(checkpoint=self.best[1],ce_nats=self.best[0]),indent=2),encoding='utf-8'); tmp.replace(marker)
        elif name=='complete': self.line(f"Completed | elapsed {duration(time.perf_counter()-self.started)} | best: {self.best[1] if self.best else 'n/a'}")
        self.emit(dict(event=name,**data))
    def progress(self,engine,training,done,total,ticks,loss,correct,elapsed):
        frac=min(1,done/max(1,total)); rate=done/elapsed if elapsed>0 else 0.; eta=(total-done)/rate if rate>0 else None; ce=loss/done if done else None
        gpu=None; alloc=None
        if engine.device.type=='cuda':
            index=engine.device.index if engine.device.index is not None else fast.torch.cuda.current_device()
            gpu=(self.probe.value or {}).get(index); alloc=fast.torch.cuda.memory_allocated(engine.device)/2**20
        data=dict(event='progress',epoch=self.epoch,phase=self.phase,done=done,total=total,ticks=ticks,updates=engine.updates,ce_nats=ce,perplexity=math.exp(ce) if ce is not None and ce<700 else None,accuracy=correct/done if done else None,bytes_per_second=rate,phase_elapsed_seconds=elapsed,phase_eta_seconds=eta,gpu=gpu,torch_allocated_mib=alloc)
        bar='#'*int(frac*20)+'-'*(20-int(frac*20)); metric=f'CE {ce:.3f} PPL {data["perplexity"]:.2f} Acc {data["accuracy"]:.1%}' if ce is not None and data['perplexity'] is not None else 'CE -- PPL -- Acc --'
        msg=f'[{bar}] {frac:6.1%} {done}/{total} B | {rate:,.0f} B/s | {metric} | ETA {duration(eta)} | upd {engine.updates}'
        if gpu: msg+=f' | GPU {gpu["util"]:.0f}% VRAM {gpu["used"]:.0f}/{gpu["total"]:.0f} MiB'
        elif alloc is not None: msg+=f' | Torch {alloc:.1f} MiB'
        # One compact updating line in a terminal; plain lines in redirected logs.
        if self.is_tty:
            self.stream.write('\r'+msg+'\x1b[K'+('\n' if done>=total and elapsed>0 else '')); self.stream.flush()
        else: self.line(msg)
        self.emit(data)
    def close(self): self.probe.close()

def main():
    m=Monitor(); fast.PROGRESS=m.progress; vcat.TRAIN_EVENT=m.event
    try: fast.main()
    except KeyboardInterrupt:
        m.line('\nInterrupted. Use --resume to restart from the last completed epoch.'); raise SystemExit(130)
    finally: m.close()

if __name__=='__main__': main()

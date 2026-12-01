"""VECTRA first text experiment. CPU-only, explicit local updates, no autograd."""
import os
import argparse
import hashlib
import json
import math
import sqlite3
import time
from contextlib import closing
from dataclasses import replace, asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

_RUN_LOCK = '.vectra-trainer.lock'
_MAX_CORPUS_BYTES = 16 << 20


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', required=True, type=Path)
    p.add_argument('--val', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--profile', choices=['debug','small','nano'], default='nano')
    p.add_argument('--config', type=Path, help='Custom SDK JSON configuration; batch and seed are still explicit CLI settings')
    p.add_argument('--compact', action='store_true', help='Opt-in compact NumPy streaming allocation guard')
    p.add_argument('--keep-last', type=int, default=0, help='Retain only N checkpoints in this run; 0 keeps all')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=5301)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--max-tokens', type=int, default=1_000_000, help='Total training target budget including resumed steps')
    p.add_argument('--eval-tokens', type=int, default=8192)
    p.add_argument('--eval-every', type=int, default=1000, help='Steps')
    p.add_argument('--save-every', type=int, default=1000, help='Steps')
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after', type=int, default=None, help='Pause at this absolute step; resume with unchanged total budget')
    p.add_argument('--prompt', default='Привет!')
    p.add_argument('--sample-tokens', type=int, default=128)
    a = p.parse_args(argv)
    if min(a.batch,a.threads,a.epochs,a.max_tokens,a.eval_tokens,a.eval_every,a.save_every,a.log_every)<1 or a.max_tokens<a.batch or a.eval_tokens<a.batch or not 0<=a.sample_tokens<=256 or a.batch>256 or a.threads>32 or a.keep_last<0:
        p.error('Invalid budget, batch or interval')
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(a.threads)
    import numpy as np
    from vectra import VectraConfig
    train, train_hash=read_corpus(a.train,np)
    val, val_hash=read_corpus(a.val,np)
    if train_hash==val_hash or a.train.resolve()==a.val.resolve():
        p.error('Training and validation files must differ')
    # Disjoint contiguous lanes: no transition across lanes. Drop <= B-1 raw bytes.
    train=lanes(train,a.batch,np); val=lanes(val,a.batch,np)
    val=val[:,:min(val.shape[1],a.eval_tokens//a.batch+1)]
    per_epoch=train.shape[1]-1
    total=min(a.epochs*per_epoch,a.max_tokens//a.batch)
    if a.stop_after is not None and not 1<=a.stop_after<=total: p.error('Invalid stop-after step')
    stop=total if a.stop_after is None else a.stop_after
    config=replace(VectraConfig.from_json(a.config) if a.config else VectraConfig.profile(a.profile), batch_size=a.batch,seed=a.seed,allow_updates=True).validate()
    if config.vocab_size!=260 or config.external_tokenizer_sha256 is not None: p.error('Trainer requires the built-in byte tokenizer')
    settings=dict(config=asdict(config),train_sha256=train_hash,val_sha256=val_hash,train_lane_shape=list(train.shape),val_lane_shape=list(val.shape),threads=a.threads,numpy=np.__version__)
    a.out.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(a.out / _RUN_LOCK, timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                raise ValueError('Another trainer is writing to this output directory') from error
            raise
        return train_run(a, np, train, val, config, settings, total, stop, per_epoch)


def train_run(a, np, train, val, config, settings, total, stop, per_epoch):
    from vectra import VectraModel, ByteTokenizer
    from vectra.checkpoint import save_checkpoint, load_checkpoint
    from vectra.config import strict_json

    tok=ByteTokenizer()
    out=a.out; pointer=out/'latest.json'
    if a.compact:
        import importlib.util
        spec=importlib.util.spec_from_file_location('vectra_capacity_probe',Path(__file__).resolve().parents[1]/'stage02_4_scale'/'probe.py')
        capacity=importlib.util.module_from_spec(spec); spec.loader.exec_module(capacity)
        bound=capacity.bounds(config)
        if not bound['eligible'] or max(bound['step_guard_bytes'],bound['restore_guard_bytes'])>capacity.available_ram()-1536*capacity.MIB:
            raise ValueError('Compact training: insufficient available physical RAM / checkpoint budget; rerun capacity probe')
        settings['compact']=True
    # Fit both baselines on exactly the transitions planned for this run, never on val.
    # A partial epoch sees only its prefix in every lane. Multiple epochs repeat counts.
    full, rem=divmod(total,per_epoch)
    counts=np.ones((260,260),dtype=np.float64)
    chunk = (1 << 20)//a.batch
    for n,weight in ((per_epoch,full),(rem,1)):
        if not weight:
            continue
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            pairs = (train[:, start:end]*260 + train[:, start+1:end+1]).ravel()
            counts += weight*np.bincount(pairs, minlength=260*260).reshape(260,260)
    # Separate add-one smoothing for unigram rather than summing bigram pseudocounts.
    unigram=counts.sum(0)-259
    baseline={'unigram':baseline_metrics(unigram/unigram.sum(),val,np),'bigram':baseline_metrics(counts/counts.sum(1,keepdims=True),val,np)}
    if a.resume:
        meta=strict_json(pointer.read_text(encoding='utf-8'))
        if not isinstance(meta, dict) or meta.get('settings')!=settings or meta.get('total_steps')!=total:
            raise ValueError('Resume requires identical corpus, configuration and total step budget')
        step=meta.get('step')
        if type(step) is not int or not 0<=step<=total:
            raise ValueError('Invalid resume cursor')
        filename=f'step_{step:09d}.vectra'
        history=meta.get('history')
        if meta.get('checkpoint')!=filename or not isinstance(history, list) or not history:
            raise ValueError('Invalid resume pointer')
        model,state=load_checkpoint(out/filename,return_state=True)
        if model.config!=config or state is None or state.batch_size!=a.batch or model.version!=step:
            raise ValueError('Checkpoint does not match trainer cursor')
    else:
        if any(path.name not in {_RUN_LOCK, _RUN_LOCK + '-journal'} for path in out.iterdir()):
            raise ValueError('Output directory must be empty, or use --resume')
        model=VectraModel.initialize(config); state=model.initial_state(a.batch); step=0; history=[]
    def evaluate_at(step):
        result=evaluate(model,val,np)
        history.append(dict(step=step,train_tokens=step*a.batch,**result))
        print(f'VAL step={step} loss={result["loss"]:.6f} ppl={result["perplexity"]:.3f} acc={result["accuracy"]:.4f}',flush=True)
    def checkpoint():
        filename=f'step_{step:09d}.vectra'
        save_checkpoint(model,out/filename,include_state=True,state=state)
        atomic_json(pointer,dict(settings=settings,total_steps=total,step=step,checkpoint=filename,history=history))
        if a.keep_last:
            files=sorted(p for p in out.glob('step_*.vectra') if p.stem[5:].isdigit() and len(p.stem[5:])==9)
            for old in files[:-a.keep_last]:
                if old.name!=filename: old.unlink()
    if not a.resume:
        evaluate_at(0); checkpoint()
    print(json.dumps({'baseline':baseline,'total_steps':total,'total_target_tokens':total*a.batch,'resume_step':step},ensure_ascii=False),flush=True)
    segment_start=time.perf_counter(); segment_tokens=0; loss_sum=0.; loss_tokens=0
    if stop<step: raise ValueError('stop-after precedes saved cursor')
    while step<stop:
        if a.compact and step%16==0 and capacity.available_ram()<1024*capacity.MIB:
            raise RuntimeError("Available RAM below 1 GiB; resume from latest saved checkpoint after freeing memory")
        pos=step%per_epoch
        if pos==0: state=model.initial_state(a.batch)
        x,y=train[:,pos],train[:,pos+1]
        logits,ns,proposal=model.propose_streaming_step(x,state,y,compact=a.compact)
        loss,correct=metric(logits,y,np)
        model.apply_update(proposal,compact=a.compact); del proposal; state=ns; step+=1
        segment_tokens+=a.batch; loss_sum+=loss; loss_tokens+=a.batch
        if step%a.log_every==0 or step==stop:
            print(f'TRAIN step={step}/{total} tokens={step*a.batch} loss={loss_sum/loss_tokens:.6f} wall_tokens/s={segment_tokens/max(time.perf_counter()-segment_start,1e-9):.1f}',flush=True)
            loss_sum=0.; loss_tokens=0
        if step%a.eval_every==0 or step==stop: evaluate_at(step)
        if step%a.save_every==0 or step==stop: checkpoint()
    # Validation and generation are read-only, always use fresh state.
    sample_ids,_=model.generate(tok.encode(a.prompt),max_new_tokens=a.sample_tokens,temperature=.8,top_k=40,sampling_seed=a.seed)
    final=evaluate(model,val,np)
    report=dict(settings=settings,complete=step==total,total_steps=total,step=step,train_tokens=step*a.batch,baseline=baseline,initial=history[0],final=final,history=history,prompt=a.prompt,generated=tok.decode(sample_ids),generated_ids=sample_ids,segment_wall_seconds=time.perf_counter()-segment_start,notes='Byte tokens; local one-step updates, no BPTT. Validation fixed prefix of disjoint lanes in a separate file. Baselines fitted on planned train transitions, including repeated epochs (may include future training rows if paused). No automatic deduplication across documents; inspect overlap. Wall throughput includes evaluation and checkpoint overhead.')
    atomic_json(out/'report.json',report)
    print(json.dumps({'final':final,'sample':report['generated']},ensure_ascii=True),flush=True)
    return report


def atomic_json(path,obj):
    payload = json.dumps(obj, ensure_ascii=True, indent=2, allow_nan=False)
    temporary = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                prefix='.vectra-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_corpus(path,np):
    # Bound host allocations; explicitly validate UTF-8, preserve bytes, including newlines.
    with path.open('rb') as stream:
        raw = stream.read(_MAX_CORPUS_BYTES + 1)
    if len(raw) > _MAX_CORPUS_BYTES:
        raise ValueError('Corpus file exceeds 16 MiB; prepare a smaller experiment file')
    raw.decode('utf-8', errors='strict')
    return np.frombuffer(raw,dtype=np.uint8).astype(np.int64)+4,hashlib.sha256(raw).hexdigest()


def lanes(ids,batch,np):
    length=len(ids)//batch
    if length<2: raise ValueError('Each corpus must contain >= 2*batch bytes')
    return np.ascontiguousarray(ids[:length*batch].reshape(batch,length))


def metric(logits,y,np):
    z=np.array(logits,dtype=np.float64); z-=z.max(1,keepdims=True)
    return float((np.log(np.exp(z).sum(1))-z[np.arange(len(y)),y]).sum()),int((z.argmax(1)==y).sum())


def metrics(loss,correct,n):
    return dict(loss=loss/n,perplexity=math.exp(loss/n),accuracy=correct/n,tokens=n,bits_per_byte=loss/n/math.log(2))


def evaluate(model,seq,np):
    state=model.initial_state(seq.shape[0]); loss=0.; correct=0; version=model.version
    for x,y in zip(seq.T[:-1],seq.T[1:]):
        logits,state,_=model.forward_step(x,state); l,c=metric(logits,y,np); loss+=l; correct+=c
    if model.version!=version: raise RuntimeError('Validation changed model version')
    return metrics(loss,correct,seq.shape[0]*(seq.shape[1]-1))


def baseline_metrics(prob,seq,np):
    x=seq[:,:-1]; y=seq[:,1:]
    p=prob[y] if prob.ndim==1 else prob[x,y]
    pred=prob.argmax() if prob.ndim==1 else prob.argmax(1)[x]
    return metrics(float(-np.log(p).sum()),int((pred==y).sum()),y.size)


if __name__=='__main__': main()

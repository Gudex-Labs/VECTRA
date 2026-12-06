"""VCAT 0.1: Qwen -> original VECTRA byte model, no global backpropagation."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np

TEACHER = 'Qwen/Qwen3-0.6B'
BASE = '66cbf98ab01ddbf1a68f2e545b445ebd15d2cc98'
TRAIN_EVENT = None

def event(name, **data):
    if TRAIN_EVENT: TRAIN_EVENT(name, **data)


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def write_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    tmp.replace(path)


def prefix(prompt):
    return f'User: {prompt}\nAssistant: '


def make_prompts(a):
    topics = ['rain','snow','the Moon','electricity','a bicycle','a computer','a river','a library','a garden','the ocean','music','a mountain','bread','a telescope','a clock','a bridge','a forest','a camera','a train','a rainbow','a seed','a battery','a magnet','a pencil','a radio','a map','a mirror','a cloud','a book','a candle','a compass','a window']
    ru = ['дождь','снег','Луна','электричество','велосипед','компьютер','река','библиотека','сад','океан','музыка','гора','хлеб','телескоп','часы','мост','лес','камера','поезд','радуга','семя','батарея','магнит','карандаш','радио','карта','зеркало','облако','книга','свеча','компас','окно']
    rows=[]
    for i,(en,rus) in enumerate(zip(topics,ru)):
        for p in [f'Explain {en} in two simple sentences.', f'Write a short factual paragraph about {en}.',f'Объясни, что такое {rus}, простыми словами.',f'Напиши два коротких предложения на тему: {rus}.']:
            rows.append({'prompt':p,'split':'val' if i%8==7 else 'train'})
    write_jsonl(a.out,rows)
    print(f'{len(rows)} prompts, split by topic: {a.out}')


def byte_decoder():
    # GPT-2 / ByteLevel reversible byte-to-Unicode alphabet.
    bs = list(range(33,127))+list(range(161,173))+list(range(174,256))
    cs = bs[:]; n=0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256+n); n+=1
    return {chr(c):b for b,c in zip(bs,cs)}


def token_bytes(token, decoder):
    if not token or any(c not in decoder for c in token): return None
    return bytes(decoder[c] for c in token)


def first_byte_table(tokenizer, vocab_size, eos_ids):
    # Unknown/special/padded teacher vocabulary entries are unmapped (-1).
    table=np.full(vocab_size,-1,np.int64); decoder=byte_decoder()
    specials=set(tokenizer.all_special_ids) | set(getattr(tokenizer, 'added_tokens_decoder', {}))
    for s,i in tokenizer.get_vocab().items():
        if not 0<=i<vocab_size: continue
        if i in eos_ids: table[i]=2
        elif i not in specials:
            raw=token_bytes(s,decoder)
            if raw: table[i]=4+raw[0]
    return table


def project_distribution(logits, table, min_mass=.95):
    """Exact softmax marginal over mapped first bytes, conditional on mapped mass."""
    x=np.asarray(logits,dtype=np.float64); x=np.exp(x-x.max()); x/=x.sum()
    good=table>=0; mass=float(x[good].sum())
    if not math.isfinite(mass) or mass<=0 or mass<min_mass: return None
    q=np.bincount(table[good],weights=x[good],minlength=260)/mass
    return [[int(i),float(q[i])] for i in np.flatnonzero(q)]


def distill_data(a):
    if a.max_new<1 or a.limit<0 or not 0<a.min_mass<=1: raise ValueError('Invalid generation settings')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    device='cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
    tok=AutoTokenizer.from_pretrained(a.teacher,revision=a.revision,trust_remote_code=False)
    teacher=AutoModelForCausalLM.from_pretrained(a.teacher,revision=a.revision,torch_dtype=torch.float16 if device=='cuda' else torch.float32,trust_remote_code=False).to(device).eval()
    revision=getattr(teacher.config,'_commit_hash',None) or a.revision
    eos=teacher.generation_config.eos_token_id
    eos_ids=set(eos if isinstance(eos,list) else [eos])-{None}
    eos_ids.update([tok.eos_token_id] if tok.eos_token_id is not None else [])
    dec=byte_decoder(); specials=set(tok.all_special_ids) | set(getattr(tok, 'added_tokens_decoder', {}))
    # Byte mapping is enabled only for a verified ByteLevel decoder.
    backend_json=json.loads(tok.backend_tokenizer.to_str()) if tok.is_fast else {}
    def bytelevel(d):
        return isinstance(d,dict) and (d.get('type')=='ByteLevel' or any(bytelevel(v) for v in d.get('decoders',[])))
    table=first_byte_table(tok,teacher.config.vocab_size,eos_ids) if bytelevel(backend_json.get('decoder')) else None
    if table is None: print('Tokenizer not ByteLevel; using hard sequence distillation only.')
    prompts=read_jsonl(a.prompts)
    seen=set()
    for p in prompts:
        if p['split'] not in ('train','val') or not isinstance(p['prompt'],str) or not p['prompt'].strip() or p['prompt'] in seen: raise ValueError('Prompts must be nonempty and unique, with train/val split')
        seen.add(p['prompt'])
    dest=Path(a.out); rows=read_jsonl(dest) if dest.exists() else []
    completed={r['prompt'] for r in rows}
    splits={p['prompt']:p['split'] for p in prompts}
    if len(completed)!=len(rows) or any(splits.get(r['prompt'])!=r['split'] for r in rows): raise ValueError('Existing dataset prompts or splits differ')
    if any(r['teacher']!=a.teacher or r['revision']!=revision or r.get('generation')!={'max_new':a.max_new,'seed':a.seed,'min_mass':a.min_mass} for r in rows): raise ValueError('Existing data was created with different teacher/settings; choose another output')
    pending=[p for p in prompts if p['prompt'] not in completed]
    if a.limit: pending=pending[:a.limit]
    for p in pending:
        prompt=p['prompt']
        # Stable prompt-specific random seed, including on resume.
        torch.manual_seed((a.seed+int(hashlib.sha256(prompt.encode()).hexdigest()[:8],16))%(2**32))
        messages=[{'role':'user','content':prompt}]
        rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False) if tok.chat_template else prefix(prompt)
        ids=tok(rendered,return_tensors='pt',add_special_tokens=False).input_ids.to(device)
        with torch.inference_mode():
            result=teacher.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=a.max_new,do_sample=True,temperature=.7,top_p=.9,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,return_dict_in_generate=True,output_logits=table is not None)
        generated=result.sequences[0,ids.shape[1]:].tolist()
        answer=tok.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        raw=[]; offsets=[]; offset=0; aligned=table is not None
        for j,i in enumerate(generated):
            if i in eos_ids:
                offsets.append((offset,j)); break
            b=token_bytes(tok.convert_ids_to_tokens(i),dec) if i not in specials else None
            if b is None: aligned=False; break
            offsets.append((offset,j)); raw.append(b); offset+=len(b)
        aligned=aligned and b''.join(raw)==answer.encode('utf-8')
        soft=[]
        if aligned:
            for offset,j in offsets:
                q=project_distribution(result.logits[j][0].float().cpu().numpy(),table,a.min_mass)
                if q is not None: soft.append([offset,q])
        if answer.strip():
            rows.append({'prompt':prompt,'answer':answer,'split':p['split'],'teacher':a.teacher,'revision':revision,'generation':{'max_new':a.max_new,'seed':a.seed,'min_mass':a.min_mass},'soft':soft,'terminated':bool(generated and generated[-1] in eos_ids)})
            write_jsonl(dest,rows)
        print(f'{len(rows)} saved; {len(soft)} soft boundaries; {prompt[:65]}',flush=True)
        del result


def encode_record(row):
    p=prefix(row['prompt']).encode('utf-8'); answer=row['answer'].encode('utf-8')
    seq=np.array([1]+[4+b for b in p+answer]+([2] if row.get('terminated',True) else []),dtype=np.int64)
    q={}
    for offset,values in row.get('soft',[]):
        if not isinstance(offset,int) or not 0<=offset<=len(answer): raise ValueError('Invalid byte offset')
        # Transition index: BOS -> first byte is 0; answer first byte is len(prefix).
        pos=len(p)+offset
        if pos>=len(seq)-1: continue
        if pos in q: raise ValueError('Duplicate soft position')
        dist=np.zeros(260,np.float32)
        for i,v in values:
            if not isinstance(i,int) or not 0<=i<260 or not math.isfinite(v) or v<0: raise ValueError('Invalid soft target')
            dist[i]+=v
        if not np.isclose(dist.sum(),1,atol=1e-4): raise ValueError('Soft probabilities must sum to one')
        q[pos]=dist/dist.sum()
    return seq,q,len(p)


def batch_steps(rows,batch):
    for start in range(0,len(rows),batch):
        group=rows[start:start+batch]; b=len(group)
        for t in range(max(len(x[0])-1 for x in group)):
            x=np.zeros(b,np.int64); y=x.copy(); valid=np.zeros(b,bool); target=valid.copy(); probs=np.zeros((b,260),np.float32); soft=valid.copy()
            for j,(ids,q,answer_start) in enumerate(group):
                if t>=len(ids)-1: continue
                x[j],y[j]=ids[t:t+2]; valid[j]=True; target[j]=t>=answer_start
                if target[j] and t in q: probs[j]=q[t]; soft[j]=True
            yield t,x,y,valid,target,probs,soft


def mix_head(model,trace,proposal,y,target,probs,soft,alpha):
    """Only replace head candidates. Native VECTRA group-local updates stay intact."""
    b=model.backend; rows=b.to_numpy(trace.rows); sel=target[rows]
    chosen=rows[sel]; z=b.to_numpy(trace.logits)[sel].astype(np.float64)
    h=b.to_numpy(trace.final)[sel].astype(np.float64)
    if not len(chosen): return proposal
    z-=z.max(axis=1,keepdims=True); p=np.exp(z); p/=p.sum(axis=1,keepdims=True)
    desired=np.eye(260,dtype=np.float64)[y[chosen]]
    use=soft[chosen]; desired[use]=(1-alpha)*desired[use]+alpha*probs[chosen[use]]
    error=desired-p; old=model.parameter_arrays(('head.weight','head.bias'))
    candidates=dict(proposal.parameters)
    candidates['head.weight']=(old['head.weight']+.03*(h.T@error)/len(chosen)).astype(model.config.dtype)
    candidates['head.bias']=(old['head.bias']+.03*error.mean(axis=0)).astype(model.config.dtype)
    return replace(proposal,parameters=tuple(candidates.items()))


def run_epoch(model,rows,batch,alpha,training,log_every=100):
    total=correct=soft_count=0; loss=0.; state=None; ticks=0; started=time.monotonic()
    native=model.backend.name=='torch'
    for t,x,y,valid,target,probs,soft in batch_steps(rows,batch):
        if t==0: state=model.initial_state(len(x))
        if training and target.any():
            if alpha and soft.any():
                logits,state,trace=model.forward_step(x,state,valid_mask=valid,return_trace=True)
                proposal=model.propose_update(trace,y,valid_mask=target,native=native)
                proposal=mix_head(model,trace,proposal,y,target,probs,soft,alpha)
            else:
                logits,state,proposal=model.propose_streaming_step(x,state,y,valid_mask=valid,target_mask=target,native=native)
            model.apply_update(proposal); del proposal
        else:
            logits,state,_=model.forward_step(x,state,valid_mask=valid)
        z=model.backend.to_numpy(logits)[target].astype(np.float64); labels=y[target]
        if len(labels):
            z-=z.max(axis=1,keepdims=True); loss+=float((np.log(np.exp(z).sum(axis=1))-z[np.arange(len(labels)),labels]).sum()); correct+=int((z.argmax(1)==labels).sum()); total+=len(labels)
        soft_count+=int((soft&target).sum()); ticks+=1
        if training and log_every and ticks%log_every==0: print(f'updates={model.version} bytes={total} CE={loss/max(total,1):.4f}',flush=True)
    if not total: raise ValueError('No answer-byte transitions')
    return {'bytes':total,'ce_nats':loss/total,'perplexity':math.exp(loss/total),'accuracy':correct/total,'soft_boundaries':soft_count,'seconds':time.monotonic()-started}


def save_report(path,report):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(path)


def train(a):
    from vectra import VectraConfig,VectraModel
    rows=read_jsonl(a.data); train_rows=[]; val_rows=[]; seen=set()
    for row in rows:
        if row['prompt'] in seen or row['split'] not in ('train','val'): raise ValueError('Invalid or duplicated prompt')
        seen.add(row['prompt']); (train_rows if row['split']=='train' else val_rows).append(encode_record(row))
    if not train_rows or not val_rows: raise ValueError('Need both train and held-out validation prompts')
    if a.batch<1 or a.epochs<1 or not 0<=a.alpha<=1: raise ValueError('Invalid training settings')
    base=VectraConfig.from_json(a.config) if a.config else VectraConfig.profile(a.profile)
    config=replace(base,batch_size=a.batch,allow_updates=True,seed=a.seed).validate()
    if config.vocab_size!=260 or config.external_tokenizer_sha256 is not None: raise ValueError('VCAT 0.1 requires original byte vocabulary')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); report_path=out/'report.json'
    settings={'dataset_sha256':hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),'config':config.to_dict(),'alpha':a.alpha,'base_commit':BASE}
    event('setup', epochs=a.epochs, train_records=len(train_rows), val_records=len(val_rows), out=str(out), device=a.device, batch=a.batch)
    if a.resume:
        report=json.loads(report_path.read_text(encoding='utf-8'))
        if report['settings']!=settings: raise ValueError('Resume settings or corpus changed')
        model=VectraModel.load_checkpoint(out/report['history'][-1]['checkpoint'],backend=a.backend,device=a.device)
        if model.config!=config or model.version!=report['history'][-1]['version']: raise ValueError('Checkpoint/report mismatch')
        start=report['history'][-1]['epoch']
    else:
        if report_path.exists(): raise FileExistsError('Run exists: --resume or use new output')
        model=VectraModel.initialize(config,backend=a.backend,device=a.device); start=0
        event('phase', epoch=0, phase='validation')
        initial=run_epoch(model,val_rows,a.batch,0,False)
        print('Initial validation:',initial,flush=True)
        model.save_checkpoint(out/'epoch-0000.vectra'); report={'settings':settings,'initial':initial,'history':[{'epoch':0,'version':model.version,'checkpoint':'epoch-0000.vectra','validation':initial}]}; save_report(report_path,report)
    event('resume', epoch=start)
    for epoch in range(start+1,a.epochs+1):
        order=np.random.default_rng(a.seed+epoch).permutation(len(train_rows)); ordered=[train_rows[i] for i in order]
        event('phase', epoch=epoch, phase='training')
        metrics=run_epoch(model,ordered,a.batch,a.alpha,True,a.log_every)
        event('phase', epoch=epoch, phase='validation')
        val=run_epoch(model,val_rows,a.batch,0,False)
        event('phase', epoch=epoch, phase='saving')
        name=f'epoch-{epoch:04d}.vectra'; model.save_checkpoint(out/name)
        report['history'].append({'epoch':epoch,'version':model.version,'checkpoint':name,'train':metrics,'validation':val}); save_report(report_path,report)
        print(f'Epoch {epoch}: {val}',flush=True)
        event('epoch', epoch=epoch, train=metrics, validation=val, checkpoint=name)
    event('complete', epoch=max(start,a.epochs))


def chat(a):
    from vectra import ByteTokenizer,VectraModel
    model=VectraModel.load_checkpoint(a.checkpoint,backend=a.backend,device=a.device)
    tok=ByteTokenizer(); ids,_=model.generate(tok.encode(prefix(a.prompt),add_bos=True),max_new_tokens=a.max_new,temperature=a.temperature,top_k=40,sampling_seed=a.seed)
    print(tok.decode(ids))


def smoke(a):
    from tempfile import TemporaryDirectory
    from vectra import VectraConfig,VectraModel
    q=[[4+ord('a'),.7],[4+ord('b'),.3]]
    rows=[encode_record({'prompt':'x','answer':'abc','soft':[[0,q]]}),encode_record({'prompt':'y','answer':'b','soft':[]})]
    for backend in ['numpy','torch'] if a.backend=='both' else [a.backend]:
        config=replace(VectraConfig.profile('debug'),batch_size=2,allow_updates=True).validate()
        model=VectraModel.initialize(config,backend=backend,device=a.device)
        m=run_epoch(model,rows,2,.5,True,0); assert model.version>0 and m['soft_boundaries']==1 and m['bytes']==6
        with TemporaryDirectory() as tmp:
            file=Path(tmp)/'test.vectra'; model.save_checkpoint(file); restored=VectraModel.load_checkpoint(file,backend=backend,device=a.device); assert restored.version==model.version
            a1=run_epoch(model,rows,2,0,False); a2=run_epoch(restored,rows,2,0,False); assert abs(a1['ce_nats']-a2['ce_nats'])<1e-6
        print(f'PASS {backend}: local update, soft head, mask, checkpoint',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('prompts'); s.add_argument('--out',default='vcat_data/prompts.jsonl'); s.set_defaults(func=make_prompts)
    s=sub.add_parser('teacher'); s.add_argument('--prompts',default='vcat_data/prompts.jsonl'); s.add_argument('--out',default='vcat_data/teacher.jsonl'); s.add_argument('--teacher',default=TEACHER); s.add_argument('--revision',default='main'); s.add_argument('--max-new',type=int,default=64); s.add_argument('--limit',type=int,default=0); s.add_argument('--seed',type=int,default=42); s.add_argument('--min-mass',type=float,default=.95); s.add_argument('--cpu',action='store_true'); s.set_defaults(func=distill_data)
    s=sub.add_parser('train'); s.add_argument('--data',default='vcat_data/teacher.jsonl'); s.add_argument('--out',default='vcat_runs/nano'); s.add_argument('--profile',choices=['debug','small','nano'],default='nano'); s.add_argument('--config',help='Optional original VECTRA configuration JSON'); s.add_argument('--batch',type=int,default=8); s.add_argument('--epochs',type=int,default=3); s.add_argument('--alpha',type=float,default=.5); s.add_argument('--resume',action='store_true'); s.add_argument('--log-every',type=int,default=100); s.add_argument('--seed',type=int,default=42); s.add_argument('--backend',choices=['numpy','torch'],default='torch'); s.add_argument('--device',default='cpu'); s.set_defaults(func=train)
    s=sub.add_parser('chat'); s.add_argument('--checkpoint',required=True); s.add_argument('--prompt',required=True); s.add_argument('--max-new',type=int,default=128); s.add_argument('--temperature',type=float,default=.7); s.add_argument('--seed',type=int,default=42); s.add_argument('--backend',choices=['numpy','torch'],default='numpy'); s.add_argument('--device',default='cpu'); s.set_defaults(func=chat)
    s=sub.add_parser('smoke'); s.add_argument('--backend',choices=['both','numpy','torch'],default='both'); s.add_argument('--device',default='cpu'); s.set_defaults(func=smoke)
    a=p.parse_args(); a.func(a)

if __name__=='__main__': main()

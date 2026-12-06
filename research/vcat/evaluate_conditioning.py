"""Measure held-out answer CE with correct vs mismatched/empty prompt, and sample outputs."""
import argparse,json,math
from pathlib import Path
import numpy as np
import vcat

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--limit',type=int,default=28);p.add_argument('--samples',type=int,default=5);a=p.parse_args()
    from vectra import VectraModel,ByteTokenizer
    model=VectraModel.load_checkpoint(a.checkpoint,backend='numpy');tok=ByteTokenizer(); rows=[r for r in vcat.read_jsonl(a.data) if r['split']=='val'][:a.limit]
    if len(rows)<2:raise ValueError('At least two validation records required')
    def score(prompt,record):
        seq,_,start=vcat.encode_record(dict(record,prompt=prompt,soft=[]));state=model.initial_state(1);loss=0.;count=0
        for t in range(len(seq)-1):
            logits,state,_=model.forward_step([int(seq[t])],state)
            if t>=start:
                z=logits[0].astype(np.float64); loss+=float(np.log(np.exp(z-z.max()).sum())+z.max()-z[int(seq[t+1])]);count+=1
        return loss,count
    sums={k:[0.,0] for k in ('correct','shuffled','empty')}; results=[]
    for i,r in enumerate(rows):
        for k,prompt in [('correct',r['prompt']),('shuffled',rows[(i+1)%len(rows)]['prompt']),('empty','')]:
            loss,n=score(prompt,r); sums[k][0]+=loss;sums[k][1]+=n
        if i<a.samples:
            ids,_=model.generate(tok.encode(vcat.prefix(r['prompt']),add_bos=True),max_new_tokens=96,temperature=.3,top_k=40,sampling_seed=42); results.append(dict(prompt=r['prompt'],reference=r['answer'],generated=tok.decode(ids)))
        print(f'conditioning {i+1}/{len(rows)}',flush=True)
    metrics={k:dict(bytes=n,ce_nats=l/n,perplexity=math.exp(l/n)) for k,(l,n) in sums.items()}
    report=dict(checkpoint=a.checkpoint,records=len(rows),metrics=metrics,shuffled_minus_correct=metrics['shuffled']['ce_nats']-metrics['correct']['ce_nats'],empty_minus_correct=metrics['empty']['ce_nats']-metrics['correct']['ce_nats'],samples=results,note='Prompt conditioning proxy, not semantic accuracy. Same answer bytes for all three conditions.')
    Path(a.out).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()

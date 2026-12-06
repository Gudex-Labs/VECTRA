"""Controlled query-conditioning probe: one-digit answers, same query suffix.
Measures first-answer-byte prediction; no retrieval, no generated answer substitution.
Validation holds out prompt templates, not the learned arbitrary code-to-digit map.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import vcat

MAP=dict(zip('ABCDEFGH','58316427'))
TRAIN=['Код {}. Назови цифру.','Метка {}. Ответь цифрой.','Символ {}. Напиши цифру.','Ключ {}. Дай ответ.','Выбран код {}. Укажи цифру.','Метка: {}. Что записать?','Вход {}. Выведи цифру.','Для кода {} назови ответ.','Получен символ {}. Дай цифру.','Запрос {}. Только цифра.','Идентификатор {}. Ответь.','Кодовое имя {}. Назови цифру.']
VAL=['Передан код {}. Напиши ответ.','Знак {}. Укажи цифру.','Выбрана метка {}. Дай цифру.','Номер ключа {}. Ответь цифрой.']

def records():
    return [dict(prompt=t.format(k),answer=v,split=split,teacher='OpenAI/ChatGPT synthetic context probe',soft=[],terminated=True,probe_key=k,template=t) for split,ts in [('train',TRAIN),('val',VAL)] for t in ts for k,v in MAP.items()]

def check_data(rows):
    if rows!=records():raise ValueError('Probe dataset differs from documented fixed protocol')

def eval_probe(a):
    from vectra import VectraModel
    model=VectraModel.load_checkpoint(a.checkpoint,backend='numpy');rows=vcat.read_jsonl(a.data);check_data(rows)
    rows=[r for r in rows if r['split']=='val']; digits=[4+ord(v) for v in MAP.values()]; keys=list(MAP)
    def predict(prompt):
        seq,_,start=vcat.encode_record(dict(prompt=prompt,answer='0',soft=[]));state=model.initial_state(1)
        for t in range(start+1):logits,state,_=model.forward_step([int(seq[t])],state)
        z=np.asarray(logits[0],dtype=np.float64); z=z-z.max();return z-np.log(np.exp(z).sum())
    sums={k:dict(ce=0.,correct=0,restricted=0) for k in ('correct','counterfactual','empty')};examples=[]; changes=0
    for r in rows:
        key=r['probe_key'];other=keys[(keys.index(key)+1)%len(keys)];label=4+ord(r['answer']);
        pred={k:predict(p) for k,p in [('correct',r['prompt']),('counterfactual',r['template'].format(other)),('empty','')]}
        guesses={k:digits[int(z[digits].argmax())] for k,z in pred.items()};changes+=guesses['correct']!=guesses['counterfactual']
        for k,z in pred.items():
            sums[k]['ce']-=float(z[label]);sums[k]['correct']+=int(z.argmax()==label);sums[k]['restricted']+=int(guesses[k]==label)
        examples.append(dict(prompt=r['prompt'],expected=r['answer'],counterfactual_prompt=r['template'].format(other),counterfactual_expected=MAP[other],predicted_digit=chr(guesses['correct']-4),counterfactual_predicted_digit=chr(guesses['counterfactual']-4)))
    n=len(rows);metrics={k:dict(first_byte_ce=v['ce']/n,full_vocab_accuracy=v['correct']/n,restricted_digit_accuracy=v['restricted']/n) for k,v in sums.items()}
    report=dict(records=n,metrics=metrics,condition_gap=metrics['counterfactual']['first_byte_ce']-metrics['correct']['first_byte_ce'],counterfactual_prediction_change_rate=changes/n,restricted_chance=1/8,examples=examples,note='Synthetic mapping, held-out templates. Counterfactual CE uses original answer. Restricted digit accuracy is diagnostic only; not full generation.')
    Path(a.out).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--data',default='vcat_data/context_probe_v01.jsonl');p.add_argument('--out',required=True);eval_probe(p.parse_args())
if __name__=='__main__':main()

"""Chat using a 0.3h checkpoint and its matching prompt statistics."""
import argparse,json
from pathlib import Path
import torch
import local_decoder as ld
import language_units as lu
import grounding as g

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',required=True);p.add_argument('--run',required=True);p.add_argument('--mode',choices=['original','idf'],default='idf');p.add_argument('--prompt',required=True);p.add_argument('--max-new',type=int,default=80);a=p.parse_args()
    if not 1<=a.max_new<=256:p.error('max-new must be 1..256')
    torch.set_num_threads(4);root=Path(a.run);r=json.loads((root/'grounding.json').read_text(encoding='utf8'));path=root/(a.mode+'.decoder.npz');stats=root/'idf.json';bh=ld.sha(a.base)
    if bh!=r['base_sha256'] or ld.sha(path)!=r['results'][a.mode]['checkpoint_sha256'] or ld.sha(stats)!=r['idf_sha256']:raise ValueError('Run files do not match report')
    e,t,_=lu.load(a.base,'cpu');d=ld.Decoder.load(path,bh,t.digest(),'cpu');x=g.generate(e,t,d,[dict(prompt=a.prompt,answer='')],a.mode,json.loads(stats.read_text(encoding='utf8')),a.max_new)[0];print(json.dumps({k:x[k] for k in ('text','eos','valid_utf8')},ensure_ascii=False))
if __name__=='__main__':main()

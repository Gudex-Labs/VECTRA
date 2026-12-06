"""Offline tests of VCAT utilities; real SDK integration via vcat.py smoke."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import vcat

class VCATTests(unittest.TestCase):
    def test_byte_map_roundtrip(self):
        d=vcat.byte_decoder(); self.assertEqual(len(d),256)
        inv={b:c for c,b in d.items()}
        for phrase in [' Hello','Привет!','🧪']:
            raw=phrase.encode(); self.assertEqual(vcat.token_bytes(''.join(inv[b] for b in raw),d),raw)
    def test_project(self):
        p=vcat.project_distribution(np.log([.3,.2,.4,.1]),np.array([101,101,102,-1]),.89)
        self.assertAlmostEqual(dict(p)[101],5/9); self.assertAlmostEqual(dict(p)[102],4/9)
        self.assertIsNone(vcat.project_distribution(np.log([.3,.2,.4,.1]),np.array([101,101,102,-1]),.95))
    def test_alignment_unicode(self):
        row={'prompt':'Привет','answer':'Я!','soft':[[0,[[4+208,1.]]],[2,[[4+33,1.]]]]}
        ids,q,start=vcat.encode_record(row)
        self.assertEqual(len(q),2); self.assertEqual(ids[start+1],212); self.assertEqual(ids[start+3],37)
        self.assertEqual(ids[-1],2)
    def test_no_false_eos(self):
        row={'prompt':'p','answer':'a','terminated':False,'soft':[[1,[[2,1.]]]]}
        ids,q,start=vcat.encode_record(row); self.assertEqual(ids[-1],101); self.assertFalse(q)
    def test_batch_masks(self):
        rows=[vcat.encode_record({'prompt':'x','answer':'abc'}),vcat.encode_record({'prompt':'yy','answer':'b'})]
        steps=list(vcat.batch_steps(rows,2)); self.assertEqual(sum(int(z[4].sum()) for z in steps),6)
        for _,x,y,valid,target,probs,soft in steps:
            self.assertTrue(np.all(~target|valid)); self.assertTrue(np.all(x[~valid]==0)); self.assertTrue(np.all(y[~valid]==0))
    def test_disjoint_prompts(self):
        with TemporaryDirectory() as d:
            file=Path(d)/'p.jsonl'; vcat.make_prompts(argparse.Namespace(out=file)); r=vcat.read_jsonl(file)
            self.assertEqual(len(r),128); self.assertEqual(len({p['prompt'] for p in r}),128); self.assertEqual(sum(p['split']=='val' for p in r),16)
    def test_head_mixing(self):
        @dataclass(frozen=True)
        class Proposal:
            parameters: tuple
        class Model:
            backend=SimpleNamespace(to_numpy=lambda x:x)
            config=SimpleNamespace(dtype='float32')
            def parameter_arrays(self,names): return {'head.weight':np.zeros((1,260),np.float32),'head.bias':np.zeros(260,np.float32)}
        tr=SimpleNamespace(rows=np.array([0]),logits=np.zeros((1,260)),final=np.ones((1,1)))
        q=np.zeros((1,260)); q[0,102]=1
        result=vcat.mix_head(Model(),tr,Proposal((('group.0.0.weight','unchanged'),)),np.array([101]),np.array([True]),q,np.array([True]),.5)
        d=dict(result.parameters); self.assertEqual(d['group.0.0.weight'],'unchanged'); self.assertAlmostEqual(float(d['head.bias'][101]),.03*(.5-1/260)); self.assertAlmostEqual(float(d['head.bias'][102]),.03*(.5-1/260)); self.assertAlmostEqual(float(d['head.bias'].sum()),0,places=7)

if __name__=='__main__': unittest.main()

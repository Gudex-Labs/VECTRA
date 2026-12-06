import unittest,tempfile,os
from pathlib import Path
import numpy as np
import torch
import language_units as lu

class UnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_roundtrip(self):
        t=lu.Tokenizer.fit(['Привет мир!  Привет мир!']*4,300)
        for s in ['Привет!  мир\n','你好 💡','abc\t 123','\u0000']:
            self.assertEqual(t.decode(t.encode(s)),s)
        self.assertEqual(t.digest(),lu.Tokenizer(t.merges).digest())
    def test_compression(self):
        s='Привет мир! Привет мир!';t=lu.Tokenizer.fit([s]*4,300)
        self.assertLess(len(t.encode(s)),len(s.encode()))
    def test_mask_and_readonly(self):
        t=lu.Tokenizer();e=lu.make_engine(t,'debug',42,'cpu',128,True);rows=lu.encode_rows(t,[dict(prompt='abc',answer='xy')],128);self.assertEqual(rows[0][1],4)
        before={k:v.clone() for k,v in e.arrays().items()};m=lu.epoch(e,rows,1,False);self.assertEqual(m['tokens'],3)
        self.assertTrue(all(torch.equal(v,e.arrays()[k]) for k,v in before.items()));self.assertEqual(e.updates,0)
        lu.epoch(e,rows,1,True);self.assertEqual(e.updates,3);self.assertGreater(e.context_head.abs().sum().item(),0)
    def test_variable_vocabulary(self):
        t=lu.Tokenizer.fit(['abc abc def def']*5,300);e=lu.make_engine(t,'debug',42,'cpu',0,True);self.assertEqual(e.emb.shape[0],t.vocab);self.assertEqual(e.codes.shape[1],(t.vocab-1).bit_length());m=lu.epoch(e,lu.encode_rows(t,[dict(prompt='abc',answer='def')],0),1,True);self.assertTrue(np.isfinite(m['ce']))
    def test_checkpoint(self):
        t=lu.Tokenizer.fit(['abc abc def def']*5,300);e=lu.make_engine(t,'debug',42,'cpu',128,True);lu.epoch(e,lu.encode_rows(t,[dict(prompt='abc',answer='def')],128),1,True)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.npz';lu.save(p,e,t,dict(profile='debug',seed=42,context=128,fixture=True));f,t2,_=lu.load(p,'cpu');self.assertEqual(t.digest(),t2.digest());self.assertTrue(all(torch.equal(v,f.arrays()[k]) for k,v in e.arrays().items()));self.assertTrue(torch.equal(e.context_head,f.context_head));self.assertEqual(lu.generate(e,t,'abc',5),lu.generate(f,t2,'abc',5))
    def test_dataset(self):
        p=Path(__file__).resolve().parents[2]/'vcat_data/teacher_ru_v04.jsonl';r=lu.load_rows(p);self.assertEqual(len(r),758);self.assertEqual(sum(x['split']=='test' for x in r),80);self.assertEqual(sum(x['split']=='train' for x in r),558)
    def test_no_cross_boundary(self):
        t=lu.Tokenizer.fit(['abc xyz']*4,300);r=lu.encode_rows(t,[dict(prompt='abc',answer='xyz')],0)[0];self.assertEqual(r[0][r[1]],lu.SEP);self.assertEqual(t.decode(r[0][r[1]+1:]),'xyz')
    def test_sdk(self):
        try:import vectra
        except ImportError:self.skipTest('SDK not installed')
        t=lu.Tokenizer.fit(['abc abc def def']*5,300);e=lu.make_engine(t,'debug',42,'cpu',0);self.assertTrue(np.isfinite(lu.epoch(e,lu.encode_rows(t,[dict(prompt='abc',answer='def')],0),1,True)['ce']))
if __name__=='__main__':unittest.main()

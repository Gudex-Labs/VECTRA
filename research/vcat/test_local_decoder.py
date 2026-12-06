import unittest,tempfile
from pathlib import Path
import torch
import numpy as np
import local_decoder as ld
import language_units as lu

class LocalDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def inputs(self):
        torch.manual_seed(1);return (torch.randn(3,260),torch.randn(3,256),torch.tensor([4,5,4]),torch.tensor([1,4,5]),torch.tensor([0,1,2]),torch.tensor([5,6,2]))
    def test_gradient(self):
        d=ld.Decoder(260,8);x=self.inputs();g,z=d.gradients(*x)
        for k,w in d.p.items():w.requires_grad_(True)
        z,_=d.forward(*x[:-1]);torch.nn.functional.cross_entropy(z,x[-1]).backward()
        for k,w in d.p.items():self.assertTrue(torch.allclose(w.grad,g[k],atol=2e-6),k)
    def test_learns(self):
        d=ld.Decoder(260,16);x=self.inputs();before=torch.nn.functional.cross_entropy(d.forward(*x[:-1])[0],x[-1]).item()
        for _ in range(50):d.update(*x,.01)
        self.assertLess(torch.nn.functional.cross_entropy(d.forward(*x[:-1])[0],x[-1]).item(),before*.1)
    def test_checkpoint(self):
        d=ld.Decoder(260,8);x=self.inputs();d.update(*x,.01)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'d.npz';d.save(p,'base','tok');e=ld.Decoder.load(p,'base','tok','cpu');self.assertTrue(torch.equal(d.forward(*x[:-1])[0],e.forward(*x[:-1])[0]));self.assertRaises(ValueError,ld.Decoder.load,p,'bad','tok','cpu')
    def test_causal_cache_and_frozen_core(self):
        t=lu.Tokenizer();e=lu.make_engine(t,'debug',42,'cpu',128,True);d=ld.Decoder(260,8);r=[dict(prompt='a',answer='xy')];before={k:v.clone() for k,v in e.arrays().items()};c=ld.cache(e,t,r)
        self.assertEqual(c['meta'][:,1:].tolist(),[[lu.SEP,lu.BOS,0,124],[124,lu.SEP,1,125],[125,124,2,lu.EOS]])
        m=ld.score(d,c,baseline=True);ref=lu.epoch(e,lu.encode_rows(t,r,128),1,False);self.assertAlmostEqual(m['bits_per_byte'],ref['bits_per_byte'],places=5)
        ld.score(d,c,training=True);self.assertTrue(all(torch.equal(v,e.arrays()[k]) for k,v in before.items()));self.assertEqual(e.updates,0)
    def test_cache_budget(self):
        t=lu.Tokenizer();e=lu.make_engine(t,'debug',42,'cpu',0,True)
        with self.assertRaises(MemoryError):ld.cache(e,t,[dict(prompt='a',answer='xy')],budget_mib=0)
    def test_readonly(self):
        d=ld.Decoder(260,8);t=lu.Tokenizer();e=lu.make_engine(t,'debug',42,'cpu',0,True);r=[dict(prompt='a',answer='x')];c=ld.cache(e,t,r);before={k:v.clone() for k,v in d.p.items()};ld.score(d,c);ld.generate(e,t,d,'a',3);self.assertTrue(all(torch.equal(v,d.p[k]) for k,v in before.items()));self.assertEqual(d.steps,0)
    def test_generation_baseline(self):
        t=lu.Tokenizer();e=lu.make_engine(t,'debug',42,'cpu',128,True);d=ld.Decoder(260,8);a=lu.generate(e,t,'test',6);b=ld.generate(e,t,d,'test',6,True);self.assertEqual(a,{k:b[k] for k in a})
if __name__=='__main__':unittest.main()

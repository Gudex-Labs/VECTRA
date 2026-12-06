import importlib.util, tempfile, unittest
from pathlib import Path
import torch, numpy as np
from trace_core import TraceCore, Tokenizer, BOS, SEP, EOS, PAD, encode, epoch, generate_batch

class TraceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);self.tok=Tokenizer.fit(['A B A C','Repeat the code A B.'],280)
    def core(self,mode='trace'):return TraceCore(self.tok,'debug',42,'cpu',mode,True)
    def seq(self,c,seq,training=False):
        s=c.state(1,training);valid=torch.ones(1,dtype=torch.bool)
        for x in seq:z,f,cache=c.forward(torch.tensor([x]),valid,s,training)
        return z,f,cache,s
    def test_prefix_freeze(self):
        c=self.core();s=c.state(1);v=torch.tensor([True]);a=self.tok.encode('A')[0];b=self.tok.encode('B')[0]
        for i in [BOS,a,SEP]:c.forward(torch.tensor([i]),v,s)
        old=[x['total'].clone() for x in s['layers']];cnt=s['count'].clone()
        for i in [b,a,b]:c.forward(torch.tensor([i]),v,s)
        self.assertTrue(torch.equal(s['count'],cnt));self.assertTrue(all(torch.equal(x['total'],y) for x,y in zip(s['layers'],old)))
    def test_prompt_credit(self):
        c=self.core();a=self.tok.encode('A')[0];b=self.tok.encode('B')[0];z,f,cache,s=self.seq(c,[BOS,a,SEP],True);c.reset_grad();c.accumulate(torch.tensor([SEP]),torch.tensor([b]),torch.tensor([True]),z,f,cache,s)
        self.assertGreater(float(c.grad['emb'][a].norm()),0.);self.assertGreater(float(c.grad['w0'].norm()),0.);self.assertGreater(float(c.grad['a0'].abs()),0.)
    def test_local_derivative(self):
        # Last layer's output-credit derivative is exact at fixed routing and
        # fixed inputs. Test a parameter of its recurrent decay and a weight.
        c=self.core();ids=[BOS]+self.tok.encode('A B')+[SEP];y=torch.tensor([self.tok.encode('A')[0]])
        z,f,cache,s=self.seq(c,ids,True);c.reset_grad();c.accumulate(torch.tensor([SEP]),y,torch.tensor([True]),z,f,cache,s)
        l=len(c.edges)-1
        for key in [f'a{l}',f'w{l}']:
            p=c.p[key];flat=p.view(-1);grad=c.grad[key].view(-1);i=int(grad.abs().argmax());old=float(flat[i]);eps=.005
            def objective():return float(-self.seq(c,ids)[0].log_softmax(-1)[0,y.item()])
            flat[i]=old+eps;hi=objective();flat[i]=old-eps;lo=objective();flat[i]=old
            self.assertAlmostEqual((hi-lo)/(2*eps),float(grad[i]),delta=.0004)
    def test_embedding_credit_single_layer(self):
        c=self.core();c.edges=c.edges[:1];a=self.tok.encode('A')[0];ids=[BOS,a,SEP];y=torch.tensor([self.tok.encode('B')[0]])
        z,f,cache,s=self.seq(c,ids,True);c.reset_grad();c.accumulate(torch.tensor([SEP]),y,torch.tensor([True]),z,f,cache,s)
        grad=c.grad['emb'][a];i=int(grad.abs().argmax());p=c.p['emb'][a];old=float(p[i]);eps=.001
        def objective():return float(-self.seq(c,ids)[0].log_softmax(-1)[0,y.item()])
        p[i]=old+eps;hi=objective();p[i]=old-eps;lo=objective();p[i]=old
        self.assertAlmostEqual((hi-lo)/(2*eps),float(grad[i]),delta=.0006)
    def test_frozen_and_training(self):
        rows=encode(self.tok,[dict(prompt='A',answer='B'),dict(prompt='B',answer='A')]);c=self.core('trace_frozen');old={k:v.clone() for k,v in c.p.items()};epoch(c,rows,2,.01)
        self.assertTrue(all(torch.equal(c.p[k],v) for k,v in old.items() if k not in ('head','hbias')));self.assertFalse(torch.equal(c.p['head'],old['head']))
        c=self.core();old={k:v.clone() for k,v in c.p.items()};epoch(c,rows,2,.01);self.assertFalse(torch.equal(c.p['w0'],old['w0']));self.assertFalse(torch.equal(c.p['emb'],old['emb']));self.assertFalse(torch.equal(c.p['a0'],old['a0']))
    def test_generation_and_readonly(self):
        c=self.core();prompts=['A','Repeat the code A B.'];old={k:v.clone() for k,v in c.p.items()};g=generate_batch(c,prompts,8)
        self.assertEqual(g,[generate_batch(c,[p],8)[0] for p in prompts]);epoch(c,encode(self.tok,[dict(prompt='A',answer='B')]),1);self.assertTrue(all(torch.equal(c.p[k],v) for k,v in old.items()))
    def test_checkpoint(self):
        c=self.core();rows=encode(self.tok,[dict(prompt='A',answer='B')]);epoch(c,rows,1,.01)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'core.npz';c.save(path);b=TraceCore.load(path);self.assertEqual(c.meta,b.meta);self.assertTrue(all(torch.equal(v,b.p[k]) for k,v in c.p.items()))
    def test_modes_parameter_count(self):
        a,b,c=[self.core(m) for m in ('instant','trace','trace_frozen')];self.assertEqual(list(a.p),list(b.p));self.assertTrue(all(torch.equal(v,b.p[k]) and torch.equal(v,c.p[k]) for k,v in a.p.items()))
    def test_padding_no_state_change(self):
        c=self.core();s=c.state(1);c.forward(torch.tensor([BOS]),torch.tensor([True]),s);old=[{k:v.clone() for k,v in l.items()} for l in s['layers']];c.forward(torch.tensor([PAD]),torch.tensor([False]),s)
        self.assertTrue(all(torch.equal(v,l[k]) for l,o in zip(s['layers'],old) for k,v in o.items()))
    def test_nonfinite(self):
        c=self.core();c.p['w0'][0,0,0]=float('nan');self.assertRaises(FloatingPointError,c.check)

@unittest.skipUnless(importlib.util.find_spec('vectra'),'Original SDK unavailable')
class SDKTraceTests(unittest.TestCase):
    def test_sdk_initialization(self):
        torch.set_num_threads(1);tok=Tokenizer.fit(['A B A B A B'],270);core=TraceCore(tok,'debug',42,'cpu','trace',False);rows=encode(tok,[dict(prompt='A',answer='B')]);epoch(core,rows,1,.001);core.check()
if __name__=='__main__':unittest.main()

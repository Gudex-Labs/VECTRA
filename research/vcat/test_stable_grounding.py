import unittest
import numpy as np
import torch
import stable_grounding as s
import grounding as g
import local_decoder as ld
import language_units as lu

class StableTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rows=[dict(prompt=t.format(w),answer=w,split='train',group='paraphrase:'+w) for w in ('Луна','Марс','Солнце','Нептун') for t in ('Что такое {}?','Расскажи о {}.','Дай определение {}.')]
        self.stats=s.fit(self.rows)
    def test_train_only(self):
        with self.assertRaises(ValueError):s.fit(self.rows+[dict(self.rows[0],split='val')])
        self.assertEqual(self.stats['groups'],4)
    def test_group_weights(self):
        w=self.stats['stable_weights'];self.assertGreater(w['луна'],w['что']);self.assertEqual(w['луна'],1.)
        changed=[dict(r,answer='different') for r in self.rows];self.assertEqual(s.fit(changed),self.stats)
    def test_stable_features(self):
        a=s.feature('Луна','stable',self.stats);b=s.feature('Разъясни значение термина Луна','stable',self.stats);c=s.feature('Марс','stable',self.stats)
        self.assertGreater(float(a@b),.99);self.assertGreater(float(a@b),float(a@c));np.testing.assert_array_equal(s.feature('ЛУНА','stable',self.stats),a);self.assertTrue(np.isfinite(s.feature('','stable',self.stats)).all())
    def test_idf_control(self):
        p=self.rows[0]['prompt'];np.testing.assert_array_equal(s.feature(p,'idf',self.stats),g.feature(p,'idf',self.stats['idf']))
    def test_no_core(self):
        d=s.NoCore(260,16,42);q=torch.ones(2,ld.DIM);prev=torch.tensor([1,2]);pos=torch.tensor([0,1]);base=torch.randn(2,260)
        a=d.forward(base,q,prev,prev,pos)[0];b=d.forward(base+100*torch.randn_like(base),q,prev,prev,pos)[0];torch.testing.assert_close(a,b,rtol=0,atol=0)
        grad,_=d.gradients(base,q,prev,prev,pos,prev);other,_=d.gradients(base*0,q,prev,prev,pos,prev)
        for k in grad:torch.testing.assert_close(grad[k],other[k],rtol=0,atol=0)
    def test_probes_disjoint(self):
        p=s.probes(self.rows,('Объясни {}','{} — поясни'));self.assertEqual([len(x) for x in p],[4,4]);self.assertEqual(len({r['prompt'] for x in p for r in x}),8)
        with self.assertRaises(ValueError):s.probes(self.rows,('Что такое {}?',))
    def test_generation_batch(self):
        tok=lu.Tokenizer();eng=lu.make_engine(tok,'debug',42,'cpu',256,fixture=True);d=ld.Decoder(tok.vocab,16,42)
        a=s.gen(eng,tok,d,self.rows[:2],'stable',self.stats,4)
        b=[s.gen(eng,tok,d,[r],'stable',self.stats,4)[0] for r in self.rows[:2]];self.assertEqual(a,b)
    def test_plan(self):
        import run_robustness as r
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        with TemporaryDirectory() as t:
            t=Path(t);b=t/'best.units.npz';a=SimpleNamespace(threads=4,epochs=20);self.assertEqual(len(r.plan(a,t,b)),2);b.touch();steps=r.plan(a,t,b);self.assertEqual(len(steps),1);self.assertIn('stable_grounding.py',str(steps[0][1]))
if __name__=='__main__':unittest.main()

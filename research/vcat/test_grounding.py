import unittest
import numpy as np
import torch
import grounding as g
import local_decoder as ld
import language_units as lu

class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(prompt=f'Что такое {w}?',answer=w,split='train') for w in ('Луна','Солнце','Марс','Нептун')]
    def test_fit_train_only(self):
        with self.assertRaises(ValueError):g.fit([dict(self.rows[0],split='val')])
        s=g.fit(self.rows);self.assertEqual(s['df']['что'],4);self.assertEqual(s['df']['луна'],1)
    def test_features(self):
        s=g.fit(self.rows);a=g.feature('Луна','idf',s);b=g.feature('Что такое Луна?','idf',s);c=g.feature('Что такое Марс?','idf',s)
        self.assertGreater(float(a@b),float(a@c));self.assertEqual(a.shape,(ld.DIM,));self.assertTrue(np.isfinite(a).all());self.assertTrue(np.array_equal(a,g.feature('ЛУНА','idf',s)))
    def test_audit(self):
        a=g.split_audit(self.rows+[dict(prompt='new',answer='Луна',split='test')]);self.assertEqual(a['test'],dict(records=1,answer_seen_in_train=1))
    def test_original_feature(self):
        p=self.rows[0]['prompt'];np.testing.assert_array_equal(g.feature(p,'original',g.fit(self.rows)),lu.features(p,ld.DIM))
    def test_batched_generation_parity(self):
        torch.set_num_threads(1);tok=lu.Tokenizer();e=lu.make_engine(tok,'debug',42,'cpu',256,fixture=True);d=ld.Decoder(tok.vocab,16,42);s=g.fit(self.rows);rows=self.rows[:2]
        a=g.generate(e,tok,d,rows,'original',s,max_new=6,batch=2)
        for r,x in zip(rows,a):
            y=ld.generate(e,tok,d,r['prompt'],max_new=6);self.assertEqual((x['text'],x['eos']),(y['text'],y['eos']))
    def test_recache(self):
        s=g.fit(self.rows);base=torch.zeros(2,3);x={'base':base,'q':torch.zeros(4,ld.DIM)};y=g.recache(x,self.rows,'idf',s);self.assertIs(x['base'],y['base']);self.assertEqual(float(x['q'].sum()),0.);self.assertGreater(float(y['q'].abs().sum()),0.)
if __name__=='__main__':unittest.main()

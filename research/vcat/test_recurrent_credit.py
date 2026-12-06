import unittest,tempfile,contextlib,io
from pathlib import Path
import numpy as np
import recurrent_credit as rc

class ZeroCore:
    def initial(self):return None
    def step(self,token,state):return np.zeros(260,np.float32),None

class RecurrentTests(unittest.TestCase):
    def test_forward_eligibility(self):
        m=rc.Recurrent(32);seq=['ABCDabc','Язык','']; h,ea,eg=m.encode(seq);eps=.0005
        for name,trace in [('a',ea),('g',eg)]:
            p=getattr(m,name); orig=p.copy();p[:]=orig+eps;plus=m.encode(seq)[0];p[:]=orig-eps;minus=m.encode(seq)[0];p[:]=orig
            np.testing.assert_allclose((plus-minus)/(2*eps),trace,rtol=.003,atol=.0006)
    def test_order_and_padding(self):
        m=rc.Recurrent(32);a=m.encode(['AB','BA','ABlong'])[0];self.assertGreater(np.linalg.norm(a[0]-a[1]),.01);np.testing.assert_array_equal(a[0],m.encode(['AB'])[0][0]);self.assertFalse(m.encode([''])[0].any())
    def test_full_local_credit(self):
        m=rc.Recurrent(16);rng=np.random.default_rng(9);m.w[:]=rng.normal(0,.2,m.w.shape);items=rc.cache(ZeroCore(),[dict(prompt='ABC',answer='AB'),dict(prompt='BCD',answer='Я')]); old=m.a.copy(); eps=.0005
        def loss():
            l,n,*_=rc.batch_run(m,items);return l/n
        expected=[]
        for j in range(m.dim):
            m.a[j]=old[j]+eps;p=loss();m.a[j]=old[j]-eps;q=loss();m.a[j]=old[j];expected.append((p-q)/(2*eps))
        rc.batch_run(m,items,lr=.1,credit_lr=.1)
        np.testing.assert_allclose((old-m.a)/.1,expected,atol=.002,rtol=.04)
    def test_validation_readonly(self):
        m=rc.Recurrent(32);p=[x.copy() for x in (m.a,m.g,m.w,m.b)];rc.batch_run(m,rc.cache(ZeroCore(),[dict(prompt='x',answer='a')]))
        for x,y in zip((m.a,m.g,m.w,m.b),p):np.testing.assert_array_equal(x,y)
    def test_roundtrip(self):
        m=rc.Recurrent(32);m.w[0,1,2]=.5
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'m.npz';m.save(path,'base');r=rc.Recurrent.load(path,'base');np.testing.assert_array_equal(r.w,m.w);np.testing.assert_array_equal(r.table,m.table)
            with self.assertRaises(ValueError):rc.Recurrent.load(path,'wrong')
    def test_nonfinite(self):
        m=rc.Recurrent();m.a[0]=np.nan
        with self.assertRaises(FloatingPointError):m.check()
    def test_order_probe(self):
        path=Path(__file__).resolve().parents[2]/'vcat_data/order_probe_v01.jsonl';rows=rc.vcat.read_jsonl(path)
        self.assertEqual(len(rows),144);self.assertEqual(len(set(r['prompt'] for r in rows)),144)
        for split,n in [('train',96),('val',24),('test',24)]:
            part=[r for r in rows if r['split']==split];self.assertEqual(len(part),n)
            self.assertEqual([sum(r['answer']==a for r in part) for a in 'ABCD'],[n//4]*4)
            for r in part:self.assertEqual(sorted(r['prompt']),sorted(r['counterfactual_prompt']));self.assertNotEqual(r['answer'],r['counterfactual_answer'])
        with contextlib.redirect_stdout(io.StringIO()):
            m,h=rc.fit(ZeroCore(),rows,128,43,60,8,2.,.1);v=rc.evaluate(ZeroCore(),m,[r for r in rows if r['split']=='test'])
        self.assertGreaterEqual(v['correct']['recurrent']['first_byte_accuracy'],.875);self.assertGreaterEqual(v['both_exact_sequence_accuracy'],.875);self.assertGreater(h['decay_change'],.001)

class SDKRecurrentTests(unittest.TestCase):
    def test_sdk_roundtrip(self):
        try: from vectra import VectraModel,VectraConfig
        except ImportError:self.skipTest('Original SDK not installed')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'base.vectra';VectraModel.initialize(VectraConfig.profile('debug')).save_checkpoint(p)
            h=rc.cm.digest(p);core=rc.cm.SDKCore(p);m=rc.Recurrent(32)
            items=rc.cache(core,[dict(prompt='AB',answer='A'),dict(prompt='BA',answer='B')]);rc.batch_run(m,items,lr=.5,credit_lr=.1)
            f=Path(d)/'recurrent.npz';m.save(f,h);n=rc.Recurrent.load(f,h)
            self.assertEqual(rc.generate(core,m,'AB',8),rc.generate(core,n,'AB',8));self.assertEqual(h,rc.cm.digest(p))

if __name__=='__main__':unittest.main()

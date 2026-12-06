import unittest,tempfile
from pathlib import Path
import numpy as np
import context_memory as cm
import context_probe as cp

class FakeCore:
    """Synthetic prompt-independent logits; not a trained SDK."""
    def initial(self): return None
    def step(self,token,state): return np.zeros(260,np.float32),None

class ContextMemoryTests(unittest.TestCase):
    def test_features(self):
        a=cm.sketch('Код A. Ответь.'); b=cm.sketch('Код B. Ответь.')
        self.assertTrue(np.isfinite(a).all());self.assertFalse(np.array_equal(a,b));np.testing.assert_array_equal(a,cm.sketch('Код A. Ответь.'));self.assertFalse(cm.sketch('').any())
    def test_zero_readout(self):
        z=np.arange(260,dtype=np.float32); m=cm.Memory();np.testing.assert_array_equal(z,m.logits(z,cm.sketch('test'),0))
    def test_local_update(self):
        m=cm.Memory(); x=cm.sketch('test')[None,:];z=np.zeros((1,260),np.float32); m.update(z,x,0,np.array([42]),1.)
        self.assertEqual(int(m.logits(z,x,0).argmax()),42);self.assertFalse(m.w[1].any())
    def test_checkpoint(self):
        m=cm.Memory(); m.w[0,12,15]=1
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.npz';m.save(p,'abc');n=cm.Memory.load(p,'abc');np.testing.assert_array_equal(n.w,m.w)
            with self.assertRaises(ValueError):cm.Memory.load(p,'different')
    def test_answer_boundary(self):
        z,y=cm.record_logits(FakeCore(),'Привет','Я');self.assertEqual(list(y),[4+b for b in 'Я'.encode()]+[2]);self.assertEqual(z.shape,(3,260))
    def test_probe_heldout(self):
        m=cm.Memory();core=FakeCore();rows=cp.records();tr=cm.prepare(core,[r for r in rows if r['split']=='train'],512);va=[r for r in rows if r['split']=='val'];rng=np.random.default_rng(43)
        before=cm.probe_metrics(core,m,va)
        for _ in range(100):cm.fit_epoch(m,tr,rng,2.,8)
        after=cm.probe_metrics(core,m,va)
        self.assertGreaterEqual(after['metrics']['correct']['full_vocab_accuracy'],.875);self.assertGreater(after['condition_gap'],.1);self.assertGreater(after['both_counterfactual_correct'],.75);self.assertEqual(before['metrics']['correct']['restricted_accuracy'],.125)
    def test_validation_readonly(self):
        m=cm.Memory();w=m.w.copy();items=cm.prepare(FakeCore(),[cp.records()[0]],512);cm.metrics(m,items);np.testing.assert_array_equal(m.w,w)

class SDKContextTests(unittest.TestCase):
    def test_sdk_checkpoint_roundtrip(self):
        try: from vectra import VectraConfig,VectraModel
        except ImportError:self.skipTest('Original SDK not installed')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'base.vectra'; model=VectraModel.initialize(VectraConfig.profile('debug'));model.save_checkpoint(p)
            h=cm.digest(p);core=cm.SDKCore(p);z,y=cm.record_logits(core,'test','a');self.assertEqual(z.shape,(2,260));mem=cm.Memory();x=cm.sketch('test');mem.update(z[:1],x[None,:],0,y[:1],1.)
            f=Path(d)/'memory.npz';mem.save(f,h);restored=cm.Memory.load(f,h);np.testing.assert_array_equal(mem.w,restored.w);self.assertEqual(h,cm.digest(p))

if __name__=='__main__':unittest.main()

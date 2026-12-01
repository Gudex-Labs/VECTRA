import os
import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from vectra import VectraConfig, VectraModel
from vectra.learning.codes import Codebook
try:
    import torch
except (ImportError, OSError, RuntimeError):
    torch = None


def config(**kw):
    return replace(VectraConfig.profile('debug'), **dict(code_mode='adaptive_semantic', allow_updates=True, **kw))

class AdaptiveSemanticTest(unittest.TestCase):
    def test_mean_and_batch_partition(self):
        for dtype in ('float32','float64'):
            c=config(dtype=dtype); a=Codebook(c); b=Codebook(c)
            x=np.random.default_rng(4).normal(size=(15,c.width)).astype(dtype)
            y=np.array([4,5,5,7,4]*3)
            initial=a.encode_targets(y); proposal=a.propose_semantic_update(y,x)
            np.testing.assert_array_equal(a.encode_targets(y),initial)
            a.apply_semantic_update(proposal)
            for sl in (slice(0,1),slice(1,6),slice(6,15)):
                b.apply_semantic_update(b.propose_semantic_update(y[sl],x[sl]))
            aa=a.arrays(); bb=b.arrays(); projected=np.tanh(x@aa['projection'])
            np.testing.assert_array_equal(aa['counts'],bb['counts'])
            np.testing.assert_allclose(aa['semantic'],bb['semantic'],atol=2e-7,rtol=1e-6)
            for k in np.unique(y):
                n=(y==k).sum(); expected=projected[y==k].mean(axis=0)
                np.testing.assert_allclose(aa['semantic'][k],expected,atol=2e-7)
                np.testing.assert_allclose(a.encode_targets([k])[0,9:],.5*n/(n+16)*expected,atol=2e-7)
            self.assertRaises(ValueError,a.apply_semantic_update,proposal)
            self.assertEqual(len(np.unique(a.encode_targets(np.arange(c.vocab_size)),axis=0)),c.vocab_size)
            self.assertTrue((a.encode_targets([200])[0,9:]==0).all())

    def test_streaming_checkpoint_and_mask(self):
        c=config(); m=VectraModel.initialize(c); state=m.initial_state(4)
        for _ in range(3):
            x=[4,0,5,9]; y=[7,8,7,9]; mask=[True,True,True,False]
            out,refstate,tr=m.forward_step(x,state,return_trace=True)
            ref=m.propose_update(tr,y,mask)
            got,state2,p=m.propose_streaming_step(x,state,y,target_mask=mask)
            other,_,_=m.propose_streaming_step(x,state,[10,11,12,13])
            np.testing.assert_array_equal(got,out); np.testing.assert_array_equal(got,other)
            for k,v in dict(ref.parameters).items(): np.testing.assert_array_equal(v,dict(p.parameters)[k])
            np.testing.assert_array_equal(ref.semantic.values,p.semantic.values)
            np.testing.assert_array_equal(p.semantic.ids,[7]); m.apply_update(p); state=state2
        self.assertEqual(m.codebook.arrays()['counts'][7],6)
        self.assertEqual(m.codebook.arrays()['counts'].sum(),6)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.vectra'; m.save_checkpoint(path,True,state=state)
            restored,rs=VectraModel.load_checkpoint(path,return_state=True)
            for k,v in m.codebook.arrays().items(): np.testing.assert_array_equal(v,restored.codebook.arrays()[k])
            np.testing.assert_array_equal(m.forward_step([5,6,7,8],state)[0],restored.forward_step([5,6,7,8],rs)[0])
        self.assertEqual(c.estimate(1)['semantic_bytes'],c.vocab_size*(c.semantic_size*c.itemsize+8))

    def test_validation(self):
        self.assertRaises(ValueError,config(context_code_size=4).validate)
        c=config(); a=Codebook(c); x=np.zeros((1,c.width),np.float32)
        a._counts[5]=np.iinfo(np.int64).max
        self.assertRaises(OverflowError,a.propose_semantic_update,[5],x)
        self.assertEqual(a.version,0)

    def compare_native(self,device):
        for dtype in ('float32','float64'):
            c=config(dtype=dtype); m=VectraModel.initialize(c,backend='torch',device=device); s=m.initial_state(4); b=m.backend
            for step in range(3):
                _,_,tr=m.forward_step([4,5,0,6],s,return_trace=True)
                ref=m.propose_update(tr,[9,9,10,11]); _,ns,got=m.propose_streaming_step([4,5,0,6],s,[9,9,10,11],native=True)
                tol=3e-6 if dtype=='float32' else 2e-11
                for k,v in got.parameters: np.testing.assert_allclose(b.to_numpy(v),dict(ref.parameters)[k],atol=tol,rtol=tol)
                np.testing.assert_allclose(got.semantic.values,ref.semantic.values,atol=tol,rtol=tol)
                np.testing.assert_array_equal(got.semantic.counts,ref.semantic.counts)
                m.apply_update(got); s=ns
    @unittest.skipIf(torch is None,'optional Torch unavailable')
    def test_native_cpu(self): self.compare_native('cpu')
    @unittest.skipUnless(torch is not None and os.getenv('VECTRA_TORCH_SMOKE_DEVICE','').startswith('cuda'),'CUDA not selected')
    def test_native_cuda(self): self.compare_native(os.environ['VECTRA_TORCH_SMOKE_DEVICE'])

if __name__=='__main__': unittest.main()

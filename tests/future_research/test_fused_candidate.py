from dataclasses import replace
import os
import unittest
from unittest.mock import patch
import numpy as np
from vectra import VectraConfig,VectraModel
from vectra.config import MemoryConfig
from vectra.learning.fused_candidate import candidate

class FusedCandidateTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv('VECTRA_FUSED_CPU_LIB'),'CPU library not selected')
    def test_cpu_kernel(self):
        rng=np.random.default_rng(33)
        a=rng.normal(size=(113,291)).astype('float32'); p=rng.normal(size=a.shape).astype('float32')
        old=a.copy()
        for n in (1,3,17,32):
            np.testing.assert_array_equal(candidate(a,p,.03,n),a+.03*p/n)
        np.testing.assert_array_equal(a,old)
        with self.assertRaises(ValueError): candidate(a.T,p.T,.03,3)

    def parity(self,kind):
        key='VECTRA_FUSED_'+kind.upper()+'_LIB'; path=os.environ[key]
        for rule in ('code_sgd','lce01','lce02','lce03'):
            c=replace(VectraConfig.profile('nano'),width=64,layers=2,groups=4,active_groups=2,batch_size=4,allow_updates=True,local_rule=rule,memory=MemoryConfig(enabled=True,protection=True),usage_balance=True,frozen_topology=False,max_reason_steps=2,code_mode='adaptive_semantic')
            kw=dict(backend='torch',device='cuda:0') if kind=='cuda' else {}
            a,b=VectraModel.initialize(c,**kw),VectraModel.initialize(c,**kw); sa,sb=a.initial_state(),b.initial_state()
            for i in range(3):
                x=np.array([4+i,6,7,0]); y=np.array([5,8+i,9,0]); mask=np.array([True,True,True,False]); native=kind=='cuda'
                with patch.dict(os.environ,{key:''}):
                    la,sa,pa=a.propose_streaming_step(x,sa,y,target_mask=mask,native=native,compact=not native)
                    a.apply_update(pa,compact=not native)
                with patch.dict(os.environ,{key:path}):
                    lb,sb,pb=b.propose_streaming_step(x,sb,y,target_mask=mask,native=native,compact=not native)
                    b.apply_update(pb,compact=not native)
                compare=lambda v,w: np.testing.assert_allclose(v if isinstance(v,np.ndarray) else a.backend.to_numpy(v),w if isinstance(w,np.ndarray) else b.backend.to_numpy(w),rtol=2e-5,atol=2e-6) if native else np.testing.assert_array_equal(v,w)
                compare(la,lb)
                for k,v in a.parameter_arrays().items(): compare(v,b.parameter_arrays()[k])
                for k,v in sa.arrays().items(): compare(v,sb.arrays()[k])
                for k,v in a.codebook.arrays().items(): compare(v,b.codebook.arrays()[k])
                if not native: self.assertEqual(a._topology.statistics,b._topology.statistics)
                self.assertEqual(a.version,b.version)
    @unittest.skipUnless(os.getenv('VECTRA_FUSED_CPU_LIB'),'CPU library not selected')
    def test_cpu_model(self): self.parity('cpu')
    @unittest.skipUnless(os.getenv('VECTRA_FUSED_CUDA_LIB'),'CUDA library not selected')
    def test_cuda_model(self): self.parity('cuda')

if __name__=='__main__': unittest.main()

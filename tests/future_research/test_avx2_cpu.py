from dataclasses import replace
import os
import unittest
from unittest.mock import patch
import numpy as np
from vectra import VectraConfig, VectraModel
from vectra.config import MemoryConfig
from vectra.avx2_cpu import KEY, load, all_finite
from vectra.numerics import finite
from vectra.learning.fused_candidate import candidate

@unittest.skipUnless(os.environ.get(KEY), 'AVX2 CPU library not selected')
class AVX2Test(unittest.TestCase):
    def test_native_scan(self):
        lib=load(os.environ[KEY])
        for dtype, fn in ((np.float32,lib.vectra_finite32),(np.float64,lib.vectra_finite64)):
            for n in (0,1,3,4,7,8,9,15,16,17,4099):
                x=np.zeros(n,dtype=dtype)
                self.assertEqual(fn(x.ctypes.data,n),1)
                if n:
                    for i in {0,n//2,n-1}:
                        for bad in (np.nan,np.inf,-np.inf):
                            x[i]=bad; self.assertEqual(fn(x.ctypes.data,n),0); x[i]=0
            # Signaling NaN, subnormals, negative zero, maximum finite exponent.
            u=np.uint32 if dtype==np.float32 else np.uint64
            x=np.array([1, 0x7f800001 if dtype==np.float32 else 0x7ff0000000000001],dtype=u).view(dtype)
            self.assertEqual(fn(x.ctypes.data,1),1)
            self.assertEqual(fn(x.ctypes.data,2),0)
            x=np.array([-0.,np.finfo(dtype).max,-np.finfo(dtype).max],dtype=dtype)
            self.assertEqual(fn(x.ctypes.data,3),1)
    def test_numpy_validation(self):
        for dtype in ('float32','float64'):
            x=np.zeros((80,80),dtype=dtype)
            for a in (x,x.T,x[::2],x[:,::-1],x.astype(np.dtype(dtype).newbyteorder('>')),x.astype('complex128')):
                self.assertTrue(all_finite(a)); a[-1,-1]=np.inf
                self.assertFalse(all_finite(a));
                with self.assertRaises(ValueError): finite('test',a)
                a[-1,-1]=0
    @unittest.skipUnless(os.environ.get('VECTRA_FUSED_CPU_LIB'), 'S.2 library not selected')
    def test_candidate(self):
        rng=np.random.default_rng(8); path=os.environ[KEY]
        for n in (17,4096,4099,9001):
            w=rng.normal(size=n).astype('float32'); p=rng.normal(size=n).astype('float32')
            for eta,m in ((.03,1),(.03,13),(.1,32),(0.,7)):
                with patch.dict(os.environ,{KEY:''}): a=candidate(w,p,eta,m)
                with patch.dict(os.environ,{KEY:path}): b=candidate(w,p,eta,m)
                np.testing.assert_array_equal(a.view('uint32'),b.view('uint32'))
                np.testing.assert_array_equal(b,w+eta*p/m)
                self.assertFalse(np.shares_memory(w,b))
    @unittest.skipUnless(os.environ.get('VECTRA_FUSED_CPU_LIB'), 'S.2 library not selected')
    def test_model(self):
        path=os.environ[KEY]
        for rule in ('code_sgd','lce01','lce02','lce03'):
            c=replace(VectraConfig.profile('nano'),width=320,layers=2,groups=4,active_groups=2,batch_size=4,allow_updates=True,local_rule=rule,memory=MemoryConfig(enabled=True,protection=True),usage_balance=True,frozen_topology=False,max_reason_steps=3,code_mode='adaptive_semantic')
            a,b=VectraModel.initialize(c),VectraModel.initialize(c); sa,sb=a.initial_state(),b.initial_state()
            for i in range(3):
                x=np.array([4+i,6,7,0]); y=np.array([5,8+i,9,0]); mask=np.array([True,True,True,False])
                with patch.dict(os.environ,{KEY:''}):
                    la,sa,pa=a.propose_streaming_step(x,sa,y,target_mask=mask,compact=True); a.apply_update(pa,compact=True)
                with patch.dict(os.environ,{KEY:path}):
                    lb,sb,pb=b.propose_streaming_step(x,sb,y,target_mask=mask,compact=True); b.apply_update(pb,compact=True)
                np.testing.assert_array_equal(la,lb)
                for obj1,obj2 in ((a.parameter_arrays(),b.parameter_arrays()),(sa.arrays(),sb.arrays()),(a.codebook.arrays(),b.codebook.arrays())):
                    for k,v in obj1.items(): np.testing.assert_array_equal(v,obj2[k],err_msg=k)
                self.assertEqual(a._topology.statistics,b._topology.statistics)
                self.assertEqual(a.version,b.version)
    def test_reject_nonfinite_proposal(self):
        c=replace(VectraConfig.profile('nano'),width=320,layers=1,groups=4,active_groups=2,batch_size=4,allow_updates=True)
        a=VectraModel.initialize(c); s=a.initial_state(); ids=np.arange(4,8)
        _,_,p=a.propose_streaming_step(ids,s,ids+1,compact=True)
        name,v=next((name,v) for name,v in p.parameters if v.size>=4096)
        bad=v.copy(); bad.flat[-1]=np.nan
        p=replace(p,parameters=tuple((k,bad if k==name else x) for k,x in p.parameters))
        before={k:v.copy() for k,v in a.parameter_arrays().items()}
        with self.assertRaises(ValueError): a.apply_update(p,compact=True)
        self.assertEqual(a.version,0)
        for k,v in a.parameter_arrays().items(): np.testing.assert_array_equal(v,before[k])

if __name__=='__main__': unittest.main()

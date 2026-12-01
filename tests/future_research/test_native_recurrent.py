from dataclasses import replace
import os
import unittest
from unittest.mock import patch
import numpy as np
from vectra import VectraConfig,VectraModel
from vectra.config import MemoryConfig

from vectra.network.native_recurrent import gather, residual, load, KEY
from vectra.network.block import block_forward, Work
from vectra.backend.numpy_backend import NumPyBackend
from vectra.network.group import initialize_group

@unittest.skipUnless(os.getenv(KEY), 'Recurrent CPU library not selected')
class NativeRecurrentTest(unittest.TestCase):
    def test_pack_and_residual(self):
        rng=np.random.default_rng(11); lib=load(os.environ[KEY])
        for d in (1,7,32,832):
            x=rng.normal(size=(5,4,d)).astype('float32'); h=x[::-1].copy()
            rows=np.array([0,3,4]); edges=(0,2,3)
            q=gather(lib,x,h,rows,edges,1)
            np.testing.assert_array_equal(q,np.concatenate([x[rows,e] for e in edges]+[h[rows,1]],axis=-1))
            active=rng.random((5,4))>.5
            ref=x.copy(); ref[active]=x[active]+.5*h[active]
            np.testing.assert_array_equal(residual(lib,x,h,active),ref)
            with self.assertRaises(RuntimeError): gather(lib,x,h,np.array([5]),edges,1)
    def test_block(self):
        rng=np.random.default_rng(7); path=os.environ[KEY]
        for width in (64,320, 6656):
            c=replace(VectraConfig.profile('nano'),width=width,layers=1,groups=4,active_groups=2,batch_size=5,max_reason_steps=3)
            b=NumPyBackend('cpu','float32'); edges=((0,1,2),(0,1),(2,),(0,1,2,3)); groups=tuple(initialize_group(c.d,len(e),c.code_size,rng,b) for e in edges)
            x=rng.normal(size=(5,width)).astype('float32')*.1; old=x.copy(); old[0]=0; usage=np.zeros((5,4),np.float32)
            for fixed in (None,(0,2)):
                for trace in (False,True):
                    w1,w2=Work(),Work()
                    with patch.dict(os.environ,{KEY:''}): a=block_forward(x,old,usage,groups,edges,c,b,fixed,trace,w1)
                    with patch.dict(os.environ,{KEY:path}): z=block_forward(x,old,usage,groups,edges,c,b,fixed,trace,w2)
                    for u,v in zip(a[:3],z[:3]): np.testing.assert_array_equal(u,v)
                    self.assertEqual(w1,w2)
                    if trace:
                        np.testing.assert_array_equal(a[3].steps,z[3].steps); np.testing.assert_array_equal(a[3].residual_norm,z[3].residual_norm)
                        for u,v in zip(a[3].groups,z[3].groups):
                            if u is None: self.assertIsNone(v)
                            else:
                                for key in ('rows','inputs','activation'): np.testing.assert_array_equal(getattr(u,key),getattr(v,key))
    def test_model(self):
        path=os.environ[KEY]
        for rule in ('code_sgd','lce01','lce02','lce03'):
            c=replace(VectraConfig.profile('nano'),width=64,layers=2,groups=4,active_groups=2,batch_size=4,allow_updates=True,local_rule=rule,memory=MemoryConfig(enabled=True,protection=True),usage_balance=True,frozen_topology=False,max_reason_steps=3,code_mode='adaptive_semantic')
            a,b=VectraModel.initialize(c),VectraModel.initialize(c); sa,sb=a.initial_state(),b.initial_state()
            for i in range(4):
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

if __name__=='__main__': unittest.main()

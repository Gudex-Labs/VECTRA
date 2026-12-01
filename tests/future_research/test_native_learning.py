"""Native Torch vs historical NumPy proposal path, without model training loops."""
import os
import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from vectra import VectraModel,VectraConfig
from vectra.learning.local_credit import LocalRule
from vectra.learning.native import local_deltas
from vectra.backend import resolve_backend
from test_streaming import configuration
try:
    import torch
except (ImportError,OSError,RuntimeError):
    torch=None

@unittest.skipIf(torch is None,'optional Torch unavailable')
class NativeLearningTest(unittest.TestCase):
    def compare(self,device):
        for dtype in ('float32','float64'):
            atol,rtol=(3e-6,4e-5) if dtype=='float32' else (2e-12,2e-10)
            for mode in ('code_sgd','lce01','lce02','lce03'):
                for code in ('binary','binary_context_ema','permuted_binary','context'):
                    with self.subTest(dtype=dtype,mode=mode,code=code,device=device):
                        cfg=configuration(dtype=dtype,local_rule=mode,code_mode=("binary" if code=="context" else code),context_code_size=(4 if code=="context" else 0))
                        model=VectraModel.initialize(cfg,backend='torch',device=device)
                        b=model.backend; state=model.initial_state(5)
                        tokens=[1,0,1,8,12]; targets=[9,7,9,0,17]; mask=[True,True,True,True,False]
                        a,sa,tr=model.forward_step(tokens,state,return_trace=True,fixed_route=(0,2))
                        ref=model.propose_update(tr,targets,mask)
                        old=model.parameter_arrays(); old_codes=model.codebook.arrays()
                        out,end,actual=model.propose_streaming_step(tokens,state,targets,target_mask=mask,fixed_route=(0,2),native=True)
                        torch.testing.assert_close(out,a,rtol=0,atol=0)
                        for k,v in end.arrays().items(): torch.testing.assert_close(v,sa.arrays()[k],rtol=0,atol=0)
                        direct=model.propose_update(tr,targets,mask,native=True)
                        expected=dict(ref.parameters); got=dict(actual.parameters)
                        self.assertEqual(expected.keys(),got.keys())
                        for k,v in got.items():
                            self.assertTrue(b.owns(v)); self.assertFalse(v.requires_grad); self.assertIsNone(v.grad_fn)
                            np.testing.assert_allclose(b.to_numpy(v),expected[k],rtol=rtol,atol=atol,err_msg=k)
                            torch.testing.assert_close(v,dict(direct.parameters)[k],rtol=0,atol=0)
                        for (key,r),(key2,g) in zip(ref.topology_statistics,actual.topology_statistics):
                            self.assertEqual(key,key2)
                            self.assertEqual(replace(r,edges=(),candidates=()),replace(g,edges=(),candidates=()))
                            for pairs,pairs2 in ((r.edges,g.edges),(r.candidates,g.candidates)):
                                self.assertEqual([i for i,_ in pairs],[i for i,_ in pairs2])
                                np.testing.assert_allclose([v for _,v in pairs],[v for _,v in pairs2],rtol=rtol,atol=atol)
                        if ref.semantic is not None:
                            for name in ('ids','counts'): np.testing.assert_array_equal(getattr(ref.semantic,name),getattr(actual.semantic,name))
                            np.testing.assert_allclose(ref.semantic.values,actual.semantic.values,rtol=rtol,atol=atol)
                        for k,v in old.items(): np.testing.assert_array_equal(v,model.parameter_arrays()[k])
                        for k,v in old_codes.items(): np.testing.assert_array_equal(v,model.codebook.arrays()[k])
                        model.apply_update(actual)
                        for k,v in got.items(): torch.testing.assert_close(model._named_arrays()[k][1],v,rtol=0,atol=0)
                        self.assertRaises(ValueError,model.apply_update,actual)
                        # Proposals are tensor-backed and writable, but never alias committed weights.
                        v=got['head.bias']; v.add_(1)
                        self.assertFalse(torch.equal(model._head_bias,v))
    def test_parity_cpu(self): self.compare('cpu')
    @unittest.skipUnless(os.getenv('VECTRA_TORCH_SMOKE_DEVICE','').startswith('cuda'),'CUDA not selected')
    def test_parity_cuda(self): self.compare(os.environ['VECTRA_TORCH_SMOKE_DEVICE'])

    def no_transfer(self,device):
        cfg=configuration(code_mode='binary',frozen_topology=False)
        m=VectraModel.initialize(cfg,backend='torch',device=device); b=m.backend; s=m.initial_state(3)
        tokens=b.array([1,2,0],b.int64); targets=b.array([4,4,5],b.int64)
        def blocked(*args,**kwargs): raise AssertionError('CPU bulk transfer in native path')
        with patch.object(b,'to_numpy',blocked),patch.object(torch.Tensor,'cpu',blocked),patch.object(torch.Tensor,'numpy',blocked):
            out,end,p=m.propose_streaming_step(tokens,s,targets,native=True)
            m.apply_update(p)
            self.assertEqual(m.version,1)
            out,end,p=m.propose_streaming_step(tokens,end,b.zeros((3,),b.int64),native=True)
            m.apply_update(p); self.assertEqual(m.version,1)
            self.assertTrue(m._topology.statistics)
    def test_no_bulk_transfer_cpu(self): self.no_transfer('cpu')
    @unittest.skipUnless(os.getenv('VECTRA_TORCH_SMOKE_DEVICE','').startswith('cuda'),'CUDA not selected')
    def test_no_bulk_transfer_cuda(self): self.no_transfer(os.environ['VECTRA_TORCH_SMOKE_DEVICE'])
    def test_atomic_rejection(self):
        m=VectraModel.initialize(configuration(code_mode='binary'),backend='torch'); s=m.initial_state(2)
        _,_,p=m.propose_streaming_step([1,2],s,[3,4],native=True)
        old=m.parameter_arrays(); dict(p.parameters)['head.bias'][0]=float('nan')
        self.assertRaises(ValueError,m.apply_update,p); self.assertEqual(m.version,0)
        for k,v in old.items(): np.testing.assert_array_equal(v,m.parameter_arrays()[k])
        self.assertEqual(m._topology.statistics,{})
        with patch('vectra.learning.native.local_deltas',side_effect=RuntimeError('injected failure')):
            self.assertRaisesRegex(RuntimeError,'injected failure',m.propose_streaming_step,[1,2],s,[3,4],native=True)
        self.assertEqual(m.version,0)
    def test_local_edges(self):
        rng=np.random.default_rng(123)
        b=resolve_backend('torch','cpu','float32')
        for mode in ('code_sgd','lce01','lce02','lce03'):
            rule=LocalRule(mode)
            for rows in (0,4):
                x=rng.normal(size=(rows,6)).astype('float32'); h=np.ones((rows,3),np.float32)
                target=np.zeros((rows,2),np.float32); p=rng.normal(size=(3,2)).astype('float32'); bias=np.zeros(2,np.float32)
                ref=rule.deltas(x,h,target,p,bias); got=local_deltas(rule,b,*(b.array(v) for v in (x,h,target,p,bias)))
                for k in ('weight','bias','decoder','decoder_bias','delta'):
                    np.testing.assert_allclose(getattr(ref,k),b.to_numpy(getattr(got,k)),rtol=1e-5,atol=1e-6)
    def test_numpy_native_rejected(self):
        m=VectraModel.initialize(configuration()); self.assertRaises(ValueError,m.propose_streaming_step,[1],m.initial_state(1),[2],native=True)

if __name__=='__main__': unittest.main()

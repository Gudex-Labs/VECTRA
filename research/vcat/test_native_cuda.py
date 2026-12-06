import os, unittest
import numpy as np
import torch
from cuda_engine import NativeCUDA
from test_fast import fixture, reference
from fast import Packed, run_packed, export_sdk
import vcat

class CUDAContract(unittest.TestCase):
    def test_cpu_rejected(self):
        c,a,e=fixture()
        with self.assertRaises(ValueError): NativeCUDA(c,a,e,'cpu')

@unittest.skipUnless(torch.cuda.is_available() and os.environ.get('VCAT_CUDA_LIB'),'CUDA and native DLL required')
class CUDAParity(unittest.TestCase):
    def setUp(self): torch.backends.cuda.matmul.allow_tf32=False
    def test_multistep_reference(self):
        c,a,e=fixture(); m=NativeCUDA(c,a,e); state=m.state(4); rs=[np.zeros((4,4,4),np.float32) for _ in range(2)]
        for t in range(12):
            ids=np.array([10,10,12+t,0]); y=np.array([11,13,14+t,0]); valid=np.array([1,1,1,0],bool); target=np.array([t>0,1,t%2==0,0],bool); soft=np.array([1,0,1,0],bool); probs=np.zeros((4,260),np.float32); probs[:,44]=.7; probs[:,45]=.3
            z,state=m.step(*(torch.from_numpy(v).cuda() for v in (ids,y,valid,target,probs,soft)),state,.5,True); zr,rs=reference(c,a,e,ids,y,valid,target,probs,soft,rs,.5,True)
            np.testing.assert_allclose(z.cpu().numpy(),zr,atol=5e-6,rtol=5e-5)
            for s,r in zip(state,rs):np.testing.assert_allclose(s.cpu().numpy().transpose(1,0,2),r,atol=5e-6,rtol=5e-5)
            for k,v in m.arrays().items():np.testing.assert_allclose(v.cpu().numpy(),a[k],atol=5e-6,rtol=5e-5,err_msg=k)
        m.check()
    def test_matched_epoch_and_partial_batch(self):
        c,a,e=fixture(); p=Packed(c,a,e,'cuda'); n=NativeCUDA(c,a,e); rows=[vcat.encode_record(dict(prompt='a',answer='Привет')),vcat.encode_record(dict(prompt='b',answer='abc',soft=[[0,[[101,.7],[102,.3]]]])),vcat.encode_record(dict(prompt='c',answer='да'))]
        l=run_packed(p,rows,2,.5,True,0); r=run_packed(n,rows,2,.5,True,0)
        self.assertEqual(l['bytes'],r['bytes']); self.assertEqual(l['updates'],r['updates']);self.assertAlmostEqual(l['ce_nats'],r['ce_nats'],places=5)
        for k,v in p.arrays().items():np.testing.assert_allclose(v.cpu().numpy(),n.arrays()[k].cpu().numpy(),atol=5e-6,rtol=5e-5,err_msg=k)
    def test_readonly_all_active(self):
        c,a,e=fixture(); c.active_groups=c.groups; n=NativeCUDA(c,a,e); p=Packed(c,a,e,'cuda'); rows=[vcat.encode_record(dict(prompt='a',answer='Привет'))]
        m=run_packed(n,rows,1,0,False,0);r=run_packed(p,rows,1,0,False,0)
        self.assertEqual(n.updates,0);self.assertAlmostEqual(m['ce_nats'],r['ce_nats'],places=5)
        for k,v in n.arrays().items():np.testing.assert_array_equal(v.cpu().numpy(),a[k])
    def test_stable_route_tie(self):
        c,a,e=fixture(); a['embedding'].fill(0); n=NativeCUDA(c,a,e); p=Packed(c,a,e,'cuda')
        ids=torch.tensor([4],device='cuda'); mask=torch.ones(1,device='cuda',dtype=torch.bool); probs=torch.zeros((1,260),device='cuda')
        z,s=n.step(ids,ids,mask,mask,probs,~mask,n.state(1),0,True);zr,sr=p.step(ids,ids,mask,mask,probs,~mask,p.state(1),0,True)
        np.testing.assert_allclose(z.cpu(),zr.cpu(),atol=5e-6,rtol=5e-5)
        for x,y in zip(s,sr):np.testing.assert_allclose(x.cpu(),y.cpu(),atol=5e-6,rtol=5e-5)
    def test_invalid_layout(self):
        c,a,e=fixture();n=NativeCUDA(c,a,e); ids=torch.ones(2,dtype=torch.int32,device='cuda');y=ids.long();mask=torch.ones(2,dtype=torch.bool,device='cuda');probs=torch.zeros((2,260),device='cuda')
        with self.assertRaises(ValueError):n.step(ids,y,mask,mask,probs,mask,n.state(2),0,False)
    def test_nonfinite_rejected(self):
        c,a,e=fixture();n=NativeCUDA(c,a,e);n.emb[0,0]=float('nan')
        with self.assertRaises(FloatingPointError):n.check()
    def test_sdk_roundtrip(self):
        try:from vectra import VectraConfig,VectraModel
        except ImportError:self.skipTest('SDK not installed')
        from dataclasses import replace
        from pathlib import Path
        from tempfile import TemporaryDirectory
        c=replace(VectraConfig.profile('debug'),batch_size=2,allow_updates=True);m=VectraModel.initialize(c,backend='torch',device='cuda');ref=VectraModel.initialize(c,backend='torch',device='cuda')
        rows=[vcat.encode_record(dict(prompt='a',answer='Луна')),vcat.encode_record(dict(prompt='b',answer='abc',soft=[[0,[[101,.7],[102,.3]]]]))]
        e=NativeCUDA(c,m.parameter_arrays(),m.neighbors); a=run_packed(e,rows,2,.5,True,0); export_sdk(m,e,0);b=vcat.run_epoch(ref,rows,2,.5,True,0)
        self.assertEqual(m.version,ref.version);self.assertAlmostEqual(a['ce_nats'],b['ce_nats'],places=5)
        for k,v in m.parameter_arrays().items():np.testing.assert_allclose(v,ref.parameter_arrays()[k],atol=2e-5,rtol=2e-4,err_msg=k)
        with TemporaryDirectory() as d:
            path=Path(d)/'test.vectra';m.save_checkpoint(path);r=VectraModel.load_checkpoint(path)
            for k,v in m.parameter_arrays().items():np.testing.assert_array_equal(v,r.parameter_arrays()[k])

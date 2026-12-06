import unittest, os
import numpy as np
import torch
from test_fast import fixture, reference
from fast import Packed, run_packed
from native_engine import NativeCPU
import vcat

class NativeTests(unittest.TestCase):
    def setUp(self):
        if not os.environ.get('VCAT_NATIVE_LIB'): self.skipTest('Native library not built')
        torch.set_num_threads(1)
    def test_multistep(self):
        c,a,e=fixture(); m=NativeCPU(c,a,e); state=m.state(4); rs=[np.zeros((4,4,4),np.float32) for _ in range(2)]
        for t in range(8):
            ids=np.array([10,10,12+t,0]); y=np.array([11,13,14+t,0]); valid=np.array([1,1,1,0],bool); target=np.array([t>0,1,t%2==0,0],bool); soft=np.array([1,0,1,0],bool); probs=np.zeros((4,260),np.float32); probs[:,44]=.7; probs[:,45]=.3
            z,state=m.step(*(torch.from_numpy(v) for v in (ids,y,valid,target,probs,soft)),state,.5,True); zr,rs=reference(c,a,e,ids,y,valid,target,probs,soft,rs,.5,True)
            np.testing.assert_allclose(z.numpy(),zr,atol=3e-6,rtol=2e-5)
            for s,r in zip(state,rs): np.testing.assert_allclose(s.numpy().transpose(1,0,2),r,atol=3e-6,rtol=2e-5)
            for k,v in m.arrays().items(): np.testing.assert_allclose(v.numpy(),a[k],atol=3e-6,rtol=2e-5,err_msg=k)
    def test_matched_epoch(self):
        c,a,e=fixture(); p=Packed(c,a,e); n=NativeCPU(c,a,e); rows=[vcat.encode_record(dict(prompt='a',answer='Привет')),vcat.encode_record(dict(prompt='b',answer='abc',soft=[[0,[[101,.7],[102,.3]]]]))]
        l=run_packed(p,rows,2,.5,True,0); r=run_packed(n,rows,2,.5,True,0)
        self.assertEqual(l['bytes'],r['bytes']); self.assertEqual(l['updates'],r['updates']); self.assertAlmostEqual(l['ce_nats'],r['ce_nats'],places=5)
        for k,v in p.arrays().items(): np.testing.assert_allclose(v.numpy(),n.arrays()[k].numpy(),atol=3e-6,rtol=2e-5,err_msg=k)
    def test_readonly(self):
        c,a,e=fixture(); n=NativeCPU(c,a,e); rows=[vcat.encode_record(dict(prompt='a',answer='Привет'))]; run_packed(n,rows,1,0,False,0)
        self.assertEqual(n.updates,0)
        for k,v in n.arrays().items(): np.testing.assert_array_equal(v.numpy(),a[k])
    def test_device_rejected(self):
        c,a,e=fixture()
        with self.assertRaises(ValueError): NativeCPU(c,a,e,'cuda')
    def test_all_active(self):
        c,a,e=fixture(); c.active_groups=c.groups; p=Packed(c,a,e); n=NativeCPU(c,a,e); rows=[vcat.encode_record(dict(prompt='x',answer='Я'))]; run_packed(p,rows,1,0,True,0); run_packed(n,rows,1,0,True,0)
        for k,v in p.arrays().items(): np.testing.assert_allclose(v.numpy(),n.arrays()[k].numpy(),atol=3e-6,rtol=2e-5,err_msg=k)
    def test_invalid_layout(self):
        c,a,e=fixture(); n=NativeCPU(c,a,e); ids=torch.ones(2,dtype=torch.int32); y=ids.long(); mask=torch.ones(2,dtype=torch.bool); probs=torch.zeros((2,260))
        with self.assertRaises(ValueError): n.step(ids,y,mask,mask,probs,mask,n.state(2),0,False)

    def test_sdk_checkpoint(self):
        try: from vectra import VectraConfig,VectraModel
        except ImportError: self.skipTest('Original SDK not installed')
        from dataclasses import replace
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from fast import export_sdk
        c=replace(VectraConfig.profile('debug'),batch_size=2,allow_updates=True)
        p=VectraModel.initialize(c,backend='torch',device='cpu'); n=VectraModel.initialize(c,backend='torch',device='cpu')
        rows=[vcat.encode_record(dict(prompt='a',answer='Луна')),vcat.encode_record(dict(prompt='b',answer='abc',soft=[[0,[[101,.7],[102,.3]]]]))]
        ref=vcat.run_epoch(p,rows,2,.5,True,0)
        e=NativeCPU(c,n.parameter_arrays(),n.neighbors,eta=n.local_rule.eta,mu=n.local_rule.mu); result=run_packed(e,rows,2,.5,True,0); export_sdk(n,e,0)
        self.assertEqual(p.version,n.version); self.assertEqual(ref['bytes'],result['bytes']); self.assertAlmostEqual(ref['ce_nats'],result['ce_nats'],places=5)
        for k,v in p.parameter_arrays().items():np.testing.assert_allclose(v,n.parameter_arrays()[k],atol=2e-5,rtol=2e-4,err_msg=k)
        with TemporaryDirectory() as d:
            path=Path(d)/'native.vectra';n.save_checkpoint(path); restored=VectraModel.load_checkpoint(path)
            self.assertEqual(n.version,restored.version)
            for k,v in n.parameter_arrays().items():np.testing.assert_array_equal(v,restored.parameter_arrays()[k])

class Corpus03Tests(unittest.TestCase):
    def test_dataset(self):
        from pathlib import Path
        p=Path(__file__).resolve().parents[2]/'vcat_data'/'teacher_ru_v03.jsonl'; rows=vcat.read_jsonl(p)
        self.assertEqual(len(rows),278);self.assertEqual(len({r['prompt'] for r in rows}),278)
        self.assertEqual(sum(r['split']=='train' for r in rows),238)
        self.assertEqual(sum(r['split']=='val' for r in rows),40)
        for r in rows:
            self.assertFalse(r['soft']);self.assertTrue(r['answer'].strip()); vcat.encode_record(r)

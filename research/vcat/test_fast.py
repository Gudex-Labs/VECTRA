"""Local math tests and optional full SDK parity tests (run in Colab)."""
from types import SimpleNamespace
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
import vcat
from fast import Packed, run_packed, from_sdk, export_sdk


def fixture():
    c=SimpleNamespace(vocab_size=260,external_tokenizer_sha256=None,dtype='float32',local_rule='code_sgd',code_mode='binary',context_code_size=0,max_reason_steps=1,frozen_topology=True,usage_balance=False,memory=SimpleNamespace(enabled=False),groups=4,active_groups=2,width=16,layers=2)
    rng=np.random.default_rng(17); d=4
    def r(s): return rng.normal(0,.2,s).astype(np.float32)
    a={'embedding':r((260,16)),'head.weight':r((16,260)),'head.bias':r((260,))}
    edges=tuple(tuple(tuple(sorted({j,(j-1)%4})) for j in range(4)) for _ in range(2))
    for l in range(2):
        for j in range(4):
            for k,s in [('weight',(d,3*d)),('bias',(d,)),('decoder',(d,9)),('decoder_bias',(9,))]: a[f'group.{l}.{j}.{k}']=r(s)
    return c,a,edges


def reference(c,a,edges,ids,y,valid,target,probs,soft,state,alpha,update):
    # Independent straightforward NumPy group-wise equations from SDK.
    g,d=c.groups,c.width//c.groups; n=len(ids); x=a['embedding'][ids].reshape(n,g,d).copy(); credit=np.zeros_like(x); pending={}
    code=(2*((y[:,None]>>np.arange(9))&1)-1).astype(np.float32)
    for l in range(c.layers):
        old=state[l].copy(); out=x.copy()
        scores=np.sqrt(np.mean(x*x,axis=-1)+1e-8)+.25*np.sqrt(np.mean((x-old)**2,axis=-1)+1e-8)
        chosen=np.argsort(-scores,axis=1,kind='stable')[:,:c.active_groups]
        for j,ne in enumerate(edges[l]):
            rows=np.where(valid & (chosen==j).any(1))[0]
            if not len(rows): continue
            k=f'group.{l}.{j}.'; w,b,p,cb=[a[k+s] for s in ('weight','bias','decoder','decoder_bias')]
            q=np.concatenate([x[rows,i] for i in ne]+[old[rows,j]],1); h=np.tanh(q@w.T+b)
            state[l][rows,j]=h; out[rows,j]+=.5*h
            if update:
                use=target[rows]; q,h,rows=q[use],h[use],rows[use]
                if not len(rows): continue
                e=code[rows]-h@p-cb; delta=(e@p.T)*(1-h*h); count=len(rows)
                for name,change in [('weight',.03*(delta.T@q)/count),('bias',.03*delta.mean(0)),('decoder',.03*(h.T@e)/count),('decoder_bias',.03*e.mean(0))]: pending[k+name]=a[k+name]+change
                if l==0:
                    for i,source in enumerate(ne): credit[rows,source]+=delta@w[:,i*d:(i+1)*d]
        x=out
    f=x.reshape(n,-1); logits=f@a['head.weight']+a['head.bias']; logits[~valid]=0
    if update:
        z=logits[target]; v=np.exp(z-z.max(1,keepdims=True)); v/=v.sum(1,keepdims=True)
        desired=np.eye(260,dtype=np.float32)[y[target]]; use=soft[target]; desired[use]=(1-alpha)*desired[use]+alpha*probs[target][use]; err=desired-v
        pending['head.weight']=a['head.weight']+.03*(f[target].T@err)/len(err); pending['head.bias']=a['head.bias']+.03*err.mean(0)
        for token in np.unique(ids[target]):
            m=credit[target & (ids==token)].reshape(-1,c.width).mean(0); a['embedding'][token]+=.01*m/max(1,np.linalg.norm(m))
        a.update(pending)
    return logits,state


class PackedTests(unittest.TestCase):
    def test_multistep_math(self):
        c,a,edges=fixture(); engine=Packed(c,a,edges); state=engine.state(4); rs=[np.zeros((4,4,4),np.float32) for _ in range(2)]
        for t in range(7):
            ids=np.array([10,10,12+t,0]); y=np.array([11,13,14+t,0]); valid=np.array([1,1,1,0],bool); target=np.array([t>0,1,t%2==0,0],bool); soft=np.array([1,0,1,0],bool); probs=np.zeros((4,260),np.float32); probs[:,44]=.7; probs[:,45]=.3
            inp=[torch.from_numpy(v) for v in (ids,y,valid,target,probs,soft)]
            z,state=engine.step(*inp,state,.5,True); zr,rs=reference(c,a,edges,ids,y,valid,target,probs,soft,rs,.5,True)
            np.testing.assert_allclose(z.numpy(),zr,atol=2e-6,rtol=1e-5)
            for s,r in zip(state,rs): np.testing.assert_allclose(s.numpy().transpose(1,0,2),r,atol=2e-6,rtol=1e-5)
            for k,v in engine.arrays().items(): np.testing.assert_allclose(v.numpy(),a[k],atol=2e-6,rtol=1e-5,err_msg=k)
        self.assertEqual(engine.updates,7)
    def test_validation_no_updates(self):
        c,a,e=fixture(); engine=Packed(c,a,e); rows=[vcat.encode_record({'prompt':'x','answer':'abc'}),vcat.encode_record({'prompt':'y','answer':'Привет'})]
        m=run_packed(engine,rows,2,.5,False,0); self.assertEqual(m['bytes'],17); self.assertEqual(engine.updates,0)
        for k,v in engine.arrays().items(): np.testing.assert_array_equal(v.numpy(),a[k])
    def test_nonfinite_rejected(self):
        c,a,e=fixture(); engine=Packed(c,a,e); engine.emb[0,0]=float('nan')
        with self.assertRaises(FloatingPointError): engine.check()
    def test_unsupported_rejected(self):
        c,a,e=fixture(); c.memory.enabled=True
        with self.assertRaises(ValueError): Packed(c,a,e)


try:
    from vectra import VectraConfig,VectraModel
    SDK=True
except ImportError: SDK=False

@unittest.skipUnless(SDK,'Original SDK not installed')
class SDKParity(unittest.TestCase):
    def test_cpu(self): self.compare('cpu')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA not available')
    def test_cuda(self): self.compare('cuda')
    def compare(self,device):
        torch.backends.cuda.matmul.allow_tf32=False
        c=replace(VectraConfig.profile('debug'),batch_size=3,allow_updates=True)
        a=VectraModel.initialize(c,backend='torch',device=device); b=VectraModel.initialize(c,backend='torch',device=device)
        rows=[vcat.encode_record({'prompt':'x','answer':'abc','soft':[[0,[[101,.7],[102,.3]]]]}),vcat.encode_record({'prompt':'xy','answer':'Я'}),vcat.encode_record({'prompt':'x','answer':'abd'})]
        old=vcat.run_epoch(a,rows,3,.5,True,0)
        with patch.dict("os.environ", {"VCAT_ENGINE":"packed"}): p=from_sdk(b)
        new=run_packed(p,rows,3,.5,True,0); export_sdk(b,p,0)
        self.assertEqual(a.version,b.version); self.assertEqual(old['bytes'],new['bytes']); self.assertAlmostEqual(old['ce_nats'],new['ce_nats'],places=5)
        ar,br=a.parameter_arrays(),b.parameter_arrays()
        for k in ar: np.testing.assert_allclose(ar[k],br[k],atol=2e-5,rtol=2e-4,err_msg=k)
        with TemporaryDirectory() as d:
            path=Path(d)/'fast.vectra'; b.save_checkpoint(path); restored=VectraModel.load_checkpoint(path,backend='torch',device=device)
            self.assertEqual(b.version,restored.version)
            for k,v in restored.parameter_arrays().items(): np.testing.assert_array_equal(v,br[k])

if __name__=='__main__': torch.set_num_threads(1); unittest.main()

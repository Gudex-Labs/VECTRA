import io, unittest, tempfile, json
from pathlib import Path
import numpy as np
import torch
from fast import Packed,run_packed
from sparse import Sparse
from monitor import Monitor,duration
from test_fast import fixture
import vcat

class PreviewTests(unittest.TestCase):
    def compare(self,device):
        c,a,edges=fixture(); dense=Packed(c,a,edges,device); sparse=Sparse(c,a,edges,device)
        rows=[vcat.encode_record(dict(prompt='x',answer='abc',soft=[[0,[[101,.7],[102,.3]]]])),vcat.encode_record(dict(prompt='a',answer='Привет')),vcat.encode_record(dict(prompt='longer question',answer='z'))]
        d=run_packed(dense,rows,3,.5,True,0); s=run_packed(sparse,rows,3,.5,True,0)
        self.assertEqual(d['bytes'],s['bytes']); self.assertEqual(d['updates'],s['updates']); self.assertAlmostEqual(d['ce_nats'],s['ce_nats'],places=5)
        for k,x in dense.arrays().items(): np.testing.assert_allclose(x.cpu().numpy(),sparse.arrays()[k].cpu().numpy(),atol=3e-6,rtol=1e-5,err_msg=k)
        d=run_packed(dense,rows,3,0,False,0); s=run_packed(sparse,rows,3,0,False,0); self.assertAlmostEqual(d['ce_nats'],s['ce_nats'],places=5)
    def test_sparse_cpu(self): self.compare('cpu')
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_sparse_cuda(self): self.compare('cuda')
    def test_monitor(self):
        c,a,e=fixture(); model=Packed(c,a,e); output=io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            m=Monitor(output); m.event('setup',epochs=2,train_records=3,val_records=1,out=tmp,device='cpu',batch=3); m.event('phase',epoch=1,phase='training'); m.progress(model,True,0,12,0,0,0,0); m.progress(model,True,6,12,2,12,3,1); m.event('epoch',epoch=1,validation={'ce_nats':2,'perplexity':7.39,'accuracy':.5},checkpoint='epoch-0001.vectra',train={}); m.event('epoch',epoch=2,validation={'ce_nats':3,'perplexity':20.1,'accuracy':.3},checkpoint='epoch-0002.vectra',train={}); m.close()
            data=[json.loads(x) for x in (Path(tmp)/'monitor.jsonl').read_text().splitlines()]; self.assertEqual(data[3]['bytes_per_second'],6); self.assertEqual(data[3]['phase_eta_seconds'],1); self.assertEqual(json.loads((Path(tmp)/'best_checkpoint.json').read_text())['checkpoint'],'epoch-0001.vectra'); self.assertIn('50.0%',output.getvalue())
    def test_duration(self): self.assertEqual(duration(3661),'01:01:01'); self.assertEqual(duration(None),'--:--:--')
    def test_dataset(self):
        data=Path(__file__).resolve().parents[2]/'vcat_data'/'teacher_ru_v02.jsonl'
        rows=vcat.read_jsonl(data); self.assertEqual(len(rows),206); self.assertEqual(len(set(x['prompt'] for x in rows)),206)
        for row in rows:
            self.assertFalse(row['soft']); self.assertTrue(row['answer'].strip()); self.assertIn(row['split'],('train','val')); vcat.encode_record(row)
    def test_progress_matches_answer_bytes(self):
        import fast
        c,a,e=fixture(); m=Packed(c,a,e); rows=[vcat.encode_record(dict(prompt='long prompt',answer='Я'))]; events=[]
        old=fast.PROGRESS; fast.PROGRESS=lambda *x: events.append(x)
        try: result=run_packed(m,rows,1,0,True,0)
        finally: fast.PROGRESS=old
        self.assertEqual(events[0][2:4],(0,3)); self.assertEqual(events[-1][2:4],(3,3)); self.assertEqual(result['bytes'],3)

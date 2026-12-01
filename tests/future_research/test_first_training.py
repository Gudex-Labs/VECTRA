import json
import sqlite3
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
import io
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SCRIPT=ROOT/'research/stage02_3_1/train.py'

class FirstTrainingTest(unittest.TestCase):
    def test_resume_and_baselines(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder); train=d/'train.txt'; val=d/'val.txt'
            train.write_text('abcd efgh. '*32,encoding='utf-8'); val.write_text('efgh abcd? '*8,encoding='utf-8')
            args=[sys.executable,'-B',str(SCRIPT),'--train',str(train),'--val',str(val),'--profile','debug','--batch','4','--threads','1','--max-tokens','64','--eval-tokens','32','--eval-every','4','--save-every','4','--log-every','4','--sample-tokens','4']
            def run(out,*extra):
                return subprocess.run(args+['--out',str(out),*extra],capture_output=True,text=True,check=True,timeout=60)
            full=d/'full'; split=d/'split'; run(full); run(split,'--stop-after','8')
            pointer = split / 'latest.json'
            saved_cursor = pointer.read_bytes()
            lock = sqlite3.connect(split / '.vectra-trainer.lock')
            try:
                lock.execute('BEGIN EXCLUSIVE')
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    run(split, '--resume')
                self.assertIn('Another trainer is writing', error.exception.stderr)
                self.assertEqual(pointer.read_bytes(), saved_cursor)
            finally:
                lock.close()
            run(split,'--resume')
            def report(out): return json.loads((out/'report.json').read_text())
            r,s=report(full),report(split)
            self.assertEqual(r['final'],s['final']); self.assertEqual(r['history'],s['history']); self.assertEqual(r['generated_ids'],s['generated_ids']); self.assertEqual(r['train_tokens'],64)
            self.assertEqual(r['baseline'],s['baseline']); self.assertTrue(s['complete'])
            def arrays(out):
                with zipfile.ZipFile(out/'step_000000016.vectra') as z:
                    with np.load(io.BytesIO(z.read('arrays.npz')),allow_pickle=False) as archive:
                        return {k:archive[k] for k in archive.files}
            x,y=arrays(full),arrays(split); self.assertEqual(x.keys(),y.keys())
            for k in x: np.testing.assert_array_equal(x[k],y[k],err_msg=k)
            val.write_text('changed! '*16,encoding='utf-8')
            with self.assertRaises(subprocess.CalledProcessError): run(split,'--resume')

if __name__=='__main__': unittest.main()

"""Small integration check for the resource harness, no corpus or quality training."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'research/stage02_2_4/benchmark.py'


class ResourceBenchmarkTest(unittest.TestCase):
    def test_isolated_numpy_cases(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'resource.json'
            result = subprocess.run([sys.executable,'-B',str(SCRIPT),'--modes','numpy-buffered','numpy-streaming',
                                     '--profile','debug','--batches','2','--steps','3','--warmup','1','--out',str(out)],
                                    capture_output=True,text=True,timeout=90)
            self.assertEqual(result.returncode,0,result.stderr)
            rows=json.loads(out.read_text(encoding='utf8'))['results']
            self.assertEqual(len(rows),2)
            for row in rows:
                self.assertEqual(row['status'],'ok'); self.assertEqual(row['measured_commits'],3)
                self.assertEqual(row['final_version'],4); self.assertIsNone(row['gpu'])
                self.assertGreater(row['tokens_per_second'],0)
                self.assertEqual(len(row['step_seconds']),3)
                self.assertGreaterEqual(row['ram']['sampled_phase_peak_rss_bytes'],row['ram']['baseline_rss_bytes'])
                self.assertAlmostEqual(row['tokens_per_second'],6/row['elapsed_seconds'],places=8)
            self.assertEqual(rows[0]['last_preupdate_loss'],rows[1]['last_preupdate_loss'])
            self.assertEqual(rows[0]['parameter_inventory_bytes'],rows[1]['parameter_inventory_bytes'])

if __name__=='__main__': unittest.main()

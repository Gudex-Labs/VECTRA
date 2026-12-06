import argparse, tempfile, unittest, sys, io
from pathlib import Path
import run_stage as r

class RunnerTests(unittest.TestCase):
    def test_plan_new_base(self):
        with tempfile.TemporaryDirectory() as t:
            run=Path(t);base=run/'base/best.units.npz';p=r.plan(argparse.Namespace(threads=4,epochs=20),run,base)
            self.assertEqual(len(p),5);self.assertIn('train',p[0][1]);self.assertIn('evaluate',p[-2][1]);self.assertIn('chat',p[-1][1])
    def test_plan_reuses_base(self):
        with tempfile.TemporaryDirectory() as t:
            run=Path(t);base=run/'best.units.npz';base.touch();p=r.plan(argparse.Namespace(threads=4,epochs=20),run,base)
            self.assertEqual(len(p),4);self.assertIn('--micro',p[0][1]);self.assertNotIn('--micro',p[1][1])
    def test_command_fails_and_logs(self):
        log=io.StringIO()
        with self.assertRaises(RuntimeError):r.command([sys.executable,'-c','print("test failure",flush=True);raise SystemExit(7)'],log)
        self.assertIn('test failure',log.getvalue())
if __name__=='__main__':unittest.main()

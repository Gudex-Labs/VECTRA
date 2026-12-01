import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from vectra import VectraConfig, VectraModel
from vectra.config import MemoryConfig
ROOT=Path(__file__).resolve().parents[2]
SCRIPT=ROOT/'research/stage02_4_scale/probe.py'
spec=importlib.util.spec_from_file_location('capacity_probe',SCRIPT)
probe=importlib.util.module_from_spec(spec); spec.loader.exec_module(probe)
class CapacityProbeTest(unittest.TestCase):
    def test_compact_matches_existing_with_optional_features(self):
        for rule in ('code_sgd','lce01','lce02','lce03'):
            for full in (False,True):
                c=replace(VectraConfig.profile('nano'),width=64,layers=2,groups=4,active_groups=2,batch_size=4,allow_updates=True,local_rule=rule)
                if full:
                    c=replace(c,memory=MemoryConfig(enabled=True,protection=True),usage_balance=True,frozen_topology=False,max_reason_steps=2,code_mode='adaptive_semantic')
                a,b=VectraModel.initialize(c),VectraModel.initialize(c)
                sa,sb=a.initial_state(),b.initial_state()
                for i in range(3):
                    x=np.array([4+i,6,7,0]); y=np.array([5,8+i,9,0])
                    la,sa,pa=a.propose_streaming_step(x,sa,y)
                    lb,sb,pb=b.propose_streaming_step(x,sb,y,compact=True)
                    np.testing.assert_array_equal(la,lb)
                    a.apply_update(pa); b.apply_update(pb,compact=True)
                    aa,bb=a.parameter_arrays(),b.parameter_arrays()
                    for key,v in aa.items(): np.testing.assert_array_equal(v,bb[key],err_msg=key)
                    for key,v in sa.arrays().items(): np.testing.assert_array_equal(v,sb.arrays()[key])
                    for key,v in a.codebook.arrays().items(): np.testing.assert_array_equal(v,b.codebook.arrays()[key])
                    self.assertEqual(a._topology.statistics,b._topology.statistics)
                    with self.assertRaises(ValueError): b.apply_update(pb,compact=True)
                    del pa,pb
    def test_capacity_plans(self):
        a=argparse.Namespace(features='nano',layers=6,groups=8,active_groups=4,batch=32,seed=5301,max_parameters=0,legacy=False)
        c=probe.plan(a,5<<30); self.assertTrue(c)
        a.legacy=True; old=probe.plan(a,5<<30)
        self.assertGreater(c[-1]['learned_upper'],old[-1]['learned_upper'])
        self.assertTrue(all(x['eligible'] for x in c+old))
        a.features='full'; a.legacy=False
        full=probe.plan(a,5<<30)[-1]
        self.assertTrue(full['config']['memory']['protection']); self.assertFalse(full['config']['frozen_topology'])
    def test_isolated_worker(self):
        if probe.available_ram()<1536<<20: self.skipTest('low available RAM')
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d); out=folder/'result.json'
            r=subprocess.run([sys.executable,'-B',str(SCRIPT),'--max-parameters','1000000','--budget-mib','256','--reserve-mib','1024','--steps','2','--batch','4','--threads','1','--scratch',str(folder),'--out',str(out)],capture_output=True,text=True,timeout=120)
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            result=json.loads(out.read_text()); self.assertTrue(result['best']['result']['checkpoint_roundtrip']); self.assertEqual(result['best']['result']['commits'],2)
            self.assertTrue((folder/'result_best_config.json').is_file())
if __name__=='__main__': unittest.main()

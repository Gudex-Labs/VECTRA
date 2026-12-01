from dataclasses import replace
import unittest
import numpy as np
from vectra import VectraConfig, VectraModel
from vectra.learning.local_credit import LocalRule

class LCE03Test(unittest.TestCase):
    def test_linearized_objective(self):
        rng=np.random.default_rng(9001)
        for dtype in (np.float32,np.float64):
            h=np.tanh(rng.normal(size=(32,11))).astype(dtype)
            p=rng.normal(size=(11,4)).astype(dtype)
            e=rng.normal(size=(32,4)).astype(dtype)
            rule=LocalRule('lce03',damping=.5,credit_clip=None,normalize_input=False)
            slope=1-h*h; direction=(e@p.T)*slope
            delta=rule.credit(e,p,h)*slope
            for i in range(len(e)):
                j=p.T*slope[i]; d=direction[i]; q=j@d
                a=d@d; b=q@q+.5*a; t=min(4,a/b) if b else 0
                np.testing.assert_allclose(delta[i],t*d,rtol=2e-5,atol=2e-6)
                self.assertLessEqual(np.sum((e[i]-j@delta[i])**2)+.5*(delta[i]@delta[i]),np.sum(e[i]**2)+1e-5)
    def test_zero_and_saturation(self):
        rule=LocalRule('lce03'); p=np.ones((4,2),np.float32); e=np.ones((3,2),np.float32)
        np.testing.assert_array_equal(rule.credit(e,p,np.ones((3,4),np.float32)),0)
        np.testing.assert_array_equal(rule.credit(e*0,p,np.zeros((3,4),np.float32)),0)
        self.assertEqual(rule.credit(e[:0],p,np.empty((0,4),np.float32)).shape,(0,4))
    def test_sdk_proposal_commit(self):
        config=replace(VectraConfig.profile('debug'),local_rule='lce03',allow_updates=True)
        model=VectraModel.initialize(config)
        _,_,trace=model.forward_step([4],model.initial_state(),return_trace=True)
        before=model.parameter_arrays(); proposal=model.propose_update(trace,[5])
        for k,v in before.items(): np.testing.assert_array_equal(v,model.parameter_arrays()[k])
        model.apply_update(proposal); after=model.parameter_arrays()
        self.assertTrue(any(not np.array_equal(v,after[k]) for k,v in before.items() if k.endswith('.weight') and k.startswith('group.')))
        self.assertRaises(ValueError,model.apply_update,proposal)

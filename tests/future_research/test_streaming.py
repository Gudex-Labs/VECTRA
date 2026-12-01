"""Bounded one-step local trace lifetime, equivalence and transactional behavior."""
from dataclasses import replace
from unittest.mock import patch
import os
import unittest
import weakref

import numpy as np
from vectra import VectraConfig, VectraModel
from vectra.config import MemoryConfig
import vectra.model as implementation


def configuration(**kwargs):
    c = replace(VectraConfig.profile('debug'), width=24, layers=6, groups=3,
                active_groups=2, allow_updates=True, frozen_topology=False,
                usage_balance=True, max_reason_steps=3, code_mode='binary_context_ema',
                memory=MemoryConfig(enabled=True, key_size=4, value_size=4, protection=True))
    return replace(c, **kwargs)


def compare_arrays(test, left, right):
    test.assertEqual(left.keys(), right.keys())
    for name in left:
        np.testing.assert_array_equal(left[name], right[name], err_msg=name)


def compare_proposals(test, ref, actual):
    test.assertEqual(ref.version, actual.version)
    compare_arrays(test, dict(ref.parameters), dict(actual.parameters))
    test.assertEqual(ref.topology_statistics, actual.topology_statistics)
    test.assertEqual(ref.semantic is None, actual.semantic is None)
    if ref.semantic is not None:
        for name in ('ids','values','counts'):
            np.testing.assert_array_equal(getattr(ref.semantic,name), getattr(actual.semantic,name))


class StreamingTest(unittest.TestCase):
    def equivalence(self, backend='numpy', device='cpu'):
        for dtype in ('float32','float64'):
            for rule in ('code_sgd','lce01','lce02','lce03'):
                with self.subTest(dtype=dtype, rule=rule, backend=backend):
                    c = configuration(dtype=dtype, local_rule=rule)
                    model = VectraModel.initialize(c, backend=backend, device=device)
                    b = model.backend
                    state = model.initial_state(5)
                    for step in range(3):
                        before = model.parameter_arrays()
                        old = {k:b.to_numpy(v).copy() for k,v in state.arrays().items()}
                        old_codes = model.codebook.arrays()
                        stats = dict(model._topology.statistics)
                        version = model.version
                        tokens = [1+step,0,1+step,8,12]
                        target = [9,7,9,0,17]
                        mask = [True,True,True,True,True]
                        target_mask = [True,True,True,True,False] if step == 0 else [True]*5
                        fixed = (0,2) if step == 0 else None
                        a, sa, trace = model.forward_step(tokens,state,mask,True,fixed_route=fixed)
                        ref = model.propose_update(trace,target,target_mask)
                        out, end, actual = model.propose_streaming_step(tokens,state,target,mask,
                            target_mask=target_mask,fixed_route=fixed)
                        np.testing.assert_array_equal(b.to_numpy(out),b.to_numpy(a))
                        compare_arrays(self,{k:b.to_numpy(v) for k,v in sa.arrays().items()},
                                       {k:b.to_numpy(v) for k,v in end.arrays().items()})
                        compare_proposals(self,ref,actual)
                        compare_arrays(self,before,model.parameter_arrays())
                        compare_arrays(self,old_codes,model.codebook.arrays())
                        compare_arrays(self,old,{k:b.to_numpy(v) for k,v in state.arrays().items()})
                        self.assertEqual(stats,model._topology.statistics)
                        self.assertEqual(version,model.version)
                        model.apply_update(actual)
                        self.assertRaises(ValueError,model.apply_update,ref)
                        compare_arrays(self,dict(actual.parameters),model.parameter_arrays(dict(actual.parameters)))
                        state = end

    def test_equivalence_numpy(self):
        self.equivalence()

    @unittest.skipUnless(os.getenv('VECTRA_TORCH_SMOKE_DEVICE'),'optional Torch device was not selected')
    def test_equivalence_torch(self):
        self.equivalence('torch',os.environ['VECTRA_TORCH_SMOKE_DEVICE'])

    def test_trace_lifetime(self):
        model = VectraModel.initialize(configuration(layers=12))
        original = implementation.block_forward
        refs = []
        def watch(*args, **kwargs):
            # All previous training trace arrays must be released by the next block.
            self.assertTrue(all(ref() is None for ref in refs))
            result = original(*args, **kwargs)
            trace = result[3]
            refs.extend(weakref.ref(v) for g in trace.groups if g is not None
                        for v in (g.inputs,g.activation,g.rows))
            refs.extend(weakref.ref(v) for v in (trace.steps,trace.residual_norm))
            return result
        with patch.object(implementation,'block_forward',watch):
            model.propose_streaming_step([1,4],model.initial_state(2),[9,8])
        self.assertGreater(len(refs),24)
        self.assertTrue(all(ref() is None for ref in refs))

    def test_failure_does_not_mutate(self):
        model = VectraModel.initialize(configuration())
        state = model.initial_state(2)
        before = model.parameter_arrays()
        codes = model.codebook.arrays()
        old = {k:v.copy() for k,v in state.arrays().items()}
        version = model.version
        original = implementation.block_forward
        calls = 0
        def fail(*args,**kwargs):
            nonlocal calls
            calls += 1
            if calls == 4:
                raise RuntimeError('injected failure')
            return original(*args,**kwargs)
        with patch.object(implementation,'block_forward',fail):
            with self.assertRaisesRegex(RuntimeError,'injected failure'):
                model.propose_streaming_step([1,2],state,[3,4])
        self.assertEqual(calls,4)
        compare_arrays(self,before,model.parameter_arrays())
        compare_arrays(self,codes,model.codebook.arrays())
        compare_arrays(self,old,state.arrays())
        self.assertEqual(version,model.version)
        self.assertEqual({},model._topology.statistics)

    def test_empty_and_target_independence(self):
        model = VectraModel.initialize(configuration())
        state = model.initial_state(2)
        a, sa, p = model.propose_streaming_step([1,2],state,[4,5])
        b, sb, q = model.propose_streaming_step([1,2],state,[7,8])
        np.testing.assert_array_equal(a,b)
        compare_arrays(self,sa.arrays(),sb.arrays())
        self.assertFalse(np.array_equal(dict(p.parameters)['head.bias'],dict(q.parameters)['head.bias']))
        for tokens,targets in (([0,0],[4,5]),([1,2],[0,0])):
            out, end, empty = model.propose_streaming_step(tokens,state,targets)
            expected, exp_state, trace = model.forward_step(tokens,state,return_trace=True)
            np.testing.assert_array_equal(out,expected)
            compare_arrays(self,end.arrays(),exp_state.arrays())
            compare_proposals(self,model.propose_update(trace,targets),empty)
            version = model.version
            model.apply_update(empty)
            self.assertEqual(model.version,version)
        read_only = VectraModel.initialize(replace(configuration(),allow_updates=False))
        self.assertRaises(ValueError,read_only.propose_streaming_step,[1],read_only.initial_state(),[2])
        self.assertRaises(ValueError,model.propose_streaming_step,[1,2],state,[1])


if __name__ == '__main__':
    unittest.main()

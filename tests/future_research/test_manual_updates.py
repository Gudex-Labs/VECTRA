"""Tests for explicit SDK updates and ownership."""
from dataclasses import replace
import unittest

import numpy as np

from vectra import VectraConfig, VectraModel
from vectra.cells import ComputeCell
from vectra.learning.codes import Codebook
from vectra.learning.continual import SnapshotBank, StabilityAnchor
from vectra.learning.local_credit import LocalRule
from vectra.network.topology import Topology


class ManualUpdateResearchTest(unittest.TestCase):
    def test_linear_fixed_bias_scalar_reference(self):
        w = np.array([0.2, -0.3])
        x = np.array([2., 1.])
        cell = ComputeCell(w, bias=0.5)
        proposal = cell.propose_update(x, 10.)
        self.assertAlmostEqual(cell.predict(x), 0.6)
        expected = w + 0.1*2*x/(5+1e-12)
        np.testing.assert_allclose(proposal.weights, expected)
        cell.apply_update(proposal)
        np.testing.assert_allclose(cell.weights, expected)
        self.assertRaises(ValueError, cell.apply_update, proposal)

    def test_decoder_and_weight_finite_difference_with_frozen_targets(self):
        x = np.array([[0.1, -0.3], [0.2, 0.5]])
        y = np.array([[-1, 1], [1, 1]], np.float64)
        w = np.array([[0.4, -0.1], [0.3, 0.2]])
        b = np.array([0.1, -0.3])
        p = np.array([[0.5, 0.3], [-0.4, 0.2]])
        c = np.array([0.05, 0.2])
        h = np.tanh(x @ w.T + b)
        rule = LocalRule(eta=0.03, parameters=(w,b,p,c))
        proposal = rule.propose_update(x, h, y)

        def loss(w, b, p, c):
            error = np.tanh(x @ w.T + b) @ p + c - y
            return 0.5*np.square(error).sum()/len(x)

        numerical = []
        for index in range(4):
            params = [w.copy(), b.copy(), p.copy(), c.copy()]
            grad = np.empty_like(params[index])
            for pos in np.ndindex(grad.shape):
                old = params[index][pos]
                params[index][pos] = old+1e-6
                high = loss(*params)
                params[index][pos] = old-1e-6
                low = loss(*params)
                params[index][pos] = old
                grad[pos] = -(high-low)/2e-6
            numerical.append(0.03*grad)
        proposal_delta = (proposal.delta.weight, proposal.delta.bias,
                          proposal.delta.decoder, proposal.delta.decoder_bias)
        for actual, expected in zip(proposal_delta, numerical):
            np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)
        rule.apply_update(proposal)
        for actual, previous, change in zip(rule.parameters(), (w,b,p,c), numerical):
            np.testing.assert_allclose(actual, previous+change, rtol=1e-8, atol=1e-10)
        self.assertRaises(ValueError, rule.apply_update, proposal)

    def test_lce_limits_and_independent_projection(self):
        p = np.array([[2.,0.],[1.,2.],[-1.,1.]])
        x = np.array([[3.,4.], [0.,0.]])
        h = np.array([[0.2,0.1,-0.35], [0.,0.2,0.]])
        c = np.array([0.2,0.3])
        target = np.array([[1.,-1.], [0.,0.]])
        default = LocalRule("code_sgd").deltas(x, h, target, p, c)
        limit = LocalRule("lce02", alpha=0., mu=0.03, credit_clip=None,
                          normalize_input=False).deltas(x, h, target, p, c)
        for attr in ("weight", "bias", "decoder", "decoder_bias", "delta"):
            np.testing.assert_array_equal(getattr(limit, attr), getattr(default, attr))
        unequal_mu = LocalRule("lce02", alpha=0., credit_clip=None,
                               normalize_input=False).deltas(x, h, target, p, c)
        for attr in ("weight", "bias", "delta"):
            np.testing.assert_array_equal(getattr(unequal_mu, attr), getattr(default, attr))
        for attr in ("decoder", "decoder_bias"):
            np.testing.assert_allclose(getattr(unequal_mu, attr), (0.1/0.03)*getattr(default, attr))
        e = target-(h@p+c)
        g = e @ p.T
        v = np.linalg.solve(p @ p.T + 0.5*np.eye(3), g.T).T
        norm_g = np.linalg.norm(g,axis=1,keepdims=True)
        norm_v = np.linalg.norm(v,axis=1,keepdims=True)
        u = 0.75*g + 0.25*v*norm_g/(norm_v+1e-12)
        self.assertTrue(np.all(np.sum(e*(u@p),axis=1) >= 0))
        u *= np.minimum(1,1/np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-12))
        delta = u*(1-h*h)
        bound = np.maximum(1,np.square(x).mean(axis=1,keepdims=True))
        actual = LocalRule("lce02").deltas(x, h, target, p, c)
        np.testing.assert_allclose(actual.weight, 0.03*((delta/bound).T@x)/len(x))
        np.testing.assert_allclose(actual.decoder, 0.1*(h.T@e)/len(x))
        np.testing.assert_allclose(LocalRule("lce01").credit(e,p), v)

    def test_versioned_growth_and_swap(self):
        config = replace(VectraConfig.profile("debug"), groups=4, frozen_topology=False)
        x = np.ones((128,4,4), np.float32)
        delta = np.ones((128,4), np.float32)
        old_weight = np.zeros((4,12), np.float32)
        topology = Topology(config)
        self.assertIsNone(topology.propose_rewire(0,2))
        before = topology.neighbors[0][2]
        stats = topology.record_observations(0,2,x,delta,old_weight)
        self.assertEqual(stats.candidate_products, 2*128*4*4)
        swap = topology.propose_rewire(0,2)
        growth = topology.propose_rewire(0,2,"grow")
        self.assertIsNotNone(swap)
        self.assertIsNotNone(growth)
        after = topology.apply_rewire(swap)
        self.assertIn(2,after)
        self.assertEqual(len(after),len(before))
        self.assertRaises(ValueError, topology.apply_rewire, growth)
        self.assertIsNone(topology.propose_rewire(0,2))

    def test_semantic_duplicates_and_commit_order(self):
        config = replace(VectraConfig.profile("debug"), code_mode="binary_context_ema",
                         allow_updates=True)
        book = Codebook(config)
        y = [4,4,5]
        x = np.arange(48, dtype=np.float32).reshape(3,16)/16
        old = book.encode_targets(y)
        draft = book.propose_semantic_update(y,x)
        np.testing.assert_array_equal(book.encode_targets(y), old)
        book.apply_semantic_update(draft)
        self.assertRaises(ValueError, book.apply_semantic_update, draft)
        arrays = book.arrays()
        encoded = np.tanh(x@arrays["projection"])
        np.testing.assert_allclose(arrays["semantic"][4], 0.05*encoded[:2].mean(axis=0))
        self.assertEqual(arrays["counts"][4], 2)
        np.testing.assert_array_equal(book.encode_targets(y)[:,:9], old[:,:9])

    def test_explicit_model_commit_filters_padding_and_stale_proposals(self):
        config = replace(VectraConfig.profile("debug"), allow_updates=True,
                         code_mode="binary_context_ema")
        model = VectraModel.initialize(config)
        start = model.initial_state(2)
        _, _, trace = model.forward_step([1,0], start, return_trace=True)
        before = model.parameter_arrays()
        draft = model.propose_update(trace,[7,9])
        np.testing.assert_array_equal(before["embedding"],model.parameter_arrays()["embedding"])
        model.apply_update(draft)
        after = model.parameter_arrays()
        changed = np.flatnonzero(np.any(before["embedding"] != after["embedding"], axis=1))
        np.testing.assert_array_equal(changed,[1])
        self.assertEqual(model.codebook.arrays()["counts"][7],1)
        self.assertEqual(model.codebook.arrays()["counts"][9],0)
        self.assertRaises(ValueError,model.apply_update,draft)
        self.assertRaises(ValueError,model.propose_update,trace,[7,9])

    def test_continual_importance_consolidation_and_snapshot(self):
        weights = np.array([[1.,2.],[3.,4.]])
        g = np.array([[1.,0.],[0.,2.]])
        anchor = StabilityAnchor(weights)
        first = anchor.propose_update(weights,g,0.03)
        np.testing.assert_array_equal(first.delta,0.03*g)
        anchor.apply_update(first)
        new = weights+first.delta
        importance = 0.01*g*g
        ihat = importance/(importance.mean()+1e-12)
        proposal = anchor.propose_update(new,g,0.03)
        np.testing.assert_allclose(proposal.delta,0.03*(g-0.01*ihat*(new-weights))/(1+0.1*ihat))
        anchor.consolidate(new)
        self.assertRaises(ValueError,anchor.apply_update,proposal)
        np.testing.assert_array_equal(anchor.arrays()[1],0.)
        bank = SnapshotBank()
        bank.put("first", {"weight":weights}, "config")
        bank.put("second", {"weight":new}, "config")
        bank.get("first")
        bank.put("third", {"weight":new}, "config")
        self.assertRaises(KeyError,bank.get,"second")
        np.testing.assert_array_equal(bank.restore("first",{"weight":new},"config")["weight"],weights)



if __name__ == "__main__":
    unittest.main()

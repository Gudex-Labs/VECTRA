from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from vectra import ModelState, VectraConfig, VectraModel
from vectra.backend.numpy_backend import NumPyBackend
from vectra.config import MemoryConfig
from vectra.network.block import Work, block_forward
from vectra.network.group import Group
from vectra.network.router import route


def digest(model):
    digest = sha256(repr((model.neighbors, model.version, model.topology_events)).encode())
    for name, value in sorted({**model.parameter_arrays(), **model.codebook.arrays()}.items()):
        digest.update(name.encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def state_equal(test, left, right):
    test.assertEqual(left.arrays().keys(), right.arrays().keys())
    for key in left.arrays():
        np.testing.assert_array_equal(left.arrays()[key], right.arrays()[key])


class RecurrentModelTest(unittest.TestCase):
    def setUp(self):
        self.config = VectraConfig.profile("debug")

    def test_config_and_preflight(self):
        self.assertRaises(ValueError, VectraConfig.from_dict, {"unknown": 1})
        self.assertRaises(ValueError, VectraConfig.from_dict, {"width": 127})
        self.assertRaises(ValueError, VectraConfig.from_dict, {"seed": True})
        self.assertRaises(ValueError, VectraConfig.from_dict, {"memory": {"tau": 0}})
        self.assertRaises(ValueError, VectraConfig.from_dict, {"max_reason_steps": 9})
        self.assertRaises(ValueError, VectraConfig.from_dict, {"width": 2**20, "groups": 1})
        self.assertRaises(ValueError, self.config.preflight, 50_000, 50_000, True)
        model = VectraModel.initialize(self.config)
        with self.assertRaises(ValueError):
            model.initial_state(1 << 24)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"invalid.json"
            path.write_text('{"seed":0,"seed":1}', encoding="utf-8")
            self.assertRaises(ValueError, VectraConfig.from_json, path)
            path.write_text('{"memory":{"tau":1e999}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Non-finite JSON number"):
                VectraConfig.from_json(path)

    def test_inventory_seed_and_profiles(self):
        for profile in ("debug", "small"):
            with self.subTest(profile=profile):
                config = VectraConfig.profile(profile)
                a, b = (VectraModel.initialize(config) for _ in range(2))
                self.assertEqual(digest(a), digest(b))
                self.assertNotEqual(digest(a), digest(VectraModel.initialize(config, seed=43)))
                prediction, state = a.forward_sequence([[1, 10, 2]], a.initial_state(), return_all_logits=True)
                self.assertEqual(prediction.shape, (1, 3, 260))
                self.assertEqual(prediction.dtype, np.float32)
                self.assertEqual(state.hidden.shape, (1, config.layers, config.width))
                self.assertTrue(np.isfinite(prediction).all())
                self.assertTrue(np.isfinite(state.hidden).all())
                inventory, estimate = a.parameter_inventory(), a.estimate_work()
                self.assertEqual(sum(row["numel"] for row in inventory if row["category"] == "trainable"),
                                 estimate["trainable_numel_upper"])
                self.assertEqual(state.nbytes(), estimate["runtime_state_bytes"])
                self.assertEqual(digest(a), digest(b))
        self.assertGreater(VectraConfig.profile("nano").estimate(1)["budget_estimate_bytes"], 0)

    def test_causality_chunk_and_pad(self):
        config = replace(self.config, usage_balance=True)
        model = VectraModel.initialize(config)
        start = model.initial_state(2)
        before = digest(model)
        tokens = np.array([[1, 252, 0, 99, 2], [1, 41, 29, 2, 0]])
        valid = np.array([[True, True, True, False, True], [True, False, True, True, True]])
        full, end = model.forward_sequence(tokens, start, valid, True, chunk_size=1)
        prefix, intermediate = model.forward_sequence(tokens[:, :2], start, valid[:, :2], True, chunk_size=8)
        tail, grouped = model.forward_sequence(tokens[:, 2:], intermediate, valid[:, 2:], True, chunk_size=2)
        np.testing.assert_array_equal(full, np.concatenate((prefix, tail), axis=1))
        state_equal(self, end, grouped)
        streamed = start
        for i in range(tokens.shape[1]):
            logits, streamed, trace = model.forward_step(tokens[:, i], streamed, valid[:, i], True)
            np.testing.assert_array_equal(logits, full[:, i])
            self.assertEqual(trace.batch_size, 2)
        state_equal(self, streamed, end)
        state_equal(self, start, model.initial_state(2))
        for row in range(2):
            solo, solo_state = model.forward_sequence(tokens[row:row+1], model.initial_state(),
                                                      valid[row:row+1], True)
            np.testing.assert_allclose(solo, full[row:row+1], atol=1e-6, rtol=1e-5)
            np.testing.assert_allclose(solo_state.hidden, end.hidden[row:row+1], atol=1e-6, rtol=1e-5)
        padded, unchanged, trace = model.forward_step([0, 5], end, [True, False], True)
        self.assertFalse(padded.any())
        self.assertEqual(trace.work["executed_group_rows"], 0)
        state_equal(self, unchanged, end)
        unchanged.reset([True, False])
        np.testing.assert_array_equal(unchanged.hidden[0], 0)
        np.testing.assert_array_equal(unchanged.routing_usage[0], 0.5)
        np.testing.assert_array_equal(unchanged.hidden[1], end.hidden[1])
        self.assertEqual(before, digest(model))

    def test_zero_sizes_and_validation(self):
        model = VectraModel.initialize(self.config)
        zero = model.initial_state(0)
        self.assertIsInstance(zero, ModelState)
        logits, empty, _ = model.forward_step([], zero)
        self.assertEqual((logits.shape, empty.nbytes()), ((0, 260), 0))
        logits, _ = model.forward_sequence(np.empty((0, 4), np.int64), zero, return_all_logits=True)
        self.assertEqual(logits.shape, (0, 4, 260))
        logits, _ = model.forward_sequence([[]], model.initial_state(), return_all_logits=True)
        self.assertEqual(logits.shape, (1, 0, 260))
        for invalid in ([-1], [260], [1.0], [True], [[1]], np.array([2**64-1], np.uint64)):
            self.assertRaises(ValueError, model.forward_step, invalid, model.initial_state())
        self.assertRaises(ValueError, model.forward_step, [1], model.initial_state(2))
        self.assertRaises(ValueError, model.forward_step, [1], model.initial_state(), [1])
        self.assertRaises(ValueError, model.forward_step, [1], model.initial_state().to(dtype="float64"))

    def test_dense_independent_reference(self):
        config = replace(self.config, active_groups=2, dtype="float64")
        model = VectraModel.initialize(config)
        parameters = model.parameter_arrays()
        start = model.initial_state()
        start.hidden[:] = np.arange(32).reshape(1, 2, 16)/64
        actual, state, trace = model.forward_step([12], start, return_trace=True)
        x = parameters["embedding"][12].copy()
        for layer in range(config.layers):
            new = []
            for j in range(config.groups):
                q = np.concatenate((x, start.hidden[0, layer, 8*j:8*(j+1)]))
                prefix = f"group.{layer}.{j}."
                w = parameters[prefix+"weight"]
                bias = parameters[prefix+"bias"]
                h = np.array([np.tanh(sum(w[row, i]*q[i] for i in range(len(q)))+bias[row])
                              for row in range(8)])
                new.append(h)
            update = np.concatenate(new)
            np.testing.assert_allclose(state.hidden[0, layer], update, rtol=1e-13, atol=1e-13)
            x += 0.5*update
        expected = parameters["head.weight"].T @ x + parameters["head.bias"]
        np.testing.assert_allclose(actual[0], expected, rtol=1e-13, atol=1e-13)
        self.assertEqual(trace.work["executed_group_rows"], 4)
        self.assertEqual(trace.work["active_edges"], 8)
        self.assertEqual(trace.work["logical_matmul_flops"], 2*4*8*24 + 2*16*260)

    def test_sparse_route_does_not_touch_inactive_weight(self):
        class InactiveWeight:
            @property
            def T(self):
                raise AssertionError("Inactive group multiply happened")

        x = np.zeros((1, 16), np.float32)
        old = np.zeros_like(x)
        old[:, 8:] = 0.2
        backend = NumPyBackend("cpu", "float32")
        mask, _ = route(x.reshape(1, 2, 8), x.reshape(1, 2, 8), None, 1, backend)
        np.testing.assert_array_equal(mask, [[True, False]])
        working = Group(np.ones((8, 24), np.float32), np.ones(8, np.float32), None, None)
        inactive = Group(InactiveWeight(), None, None, None)
        work = Work()
        output, state, _, _ = block_forward(x, old, None, (working, inactive), ((0, 1), (0, 1)),
                                            self.config, backend, (0,), False, work)
        np.testing.assert_array_equal(state[:, 8:], old[:, 8:])
        np.testing.assert_array_equal(output[:, 8:], x[:, 8:])
        self.assertEqual(work.executed_group_rows, 1)
        self.assertEqual(work.logical_matmul_flops, 2*8*24)

    def test_adaptive_reasoning_matches_last_iteration(self):
        config = replace(self.config, max_reason_steps=4)
        model = VectraModel.initialize(config)
        start = model.initial_state(2)
        ids = [1, 41]
        logits, out, trace = model.forward_step(ids, start, return_trace=True, fixed_route=(0,))
        x = model.parameter_arrays()["embedding"][ids]
        parameters = model.parameter_arrays()
        for layer, record in enumerate(trace.blocks):
            w = parameters[f"group.{layer}.0.weight"]
            bias = parameters[f"group.{layer}.0.bias"]
            for i in range(len(ids)):
                previous = start.hidden[i, layer, :8]
                for step in range(1, 5):
                    q = np.concatenate((x[i], previous))
                    h = np.tanh(w @ q+bias)
                    residual = np.linalg.norm(h-previous)/np.sqrt(8)
                    previous = h
                    if residual <= 0.05:
                        break
                self.assertEqual(record.steps[i], step)
                self.assertAlmostEqual(record.residual_norm[i], residual, places=6)
                np.testing.assert_allclose(record.groups[0].inputs[i], q, atol=1e-6)
                np.testing.assert_allclose(out.hidden[i, layer, :8], h, atol=1e-6)
                x[i, :8] += 0.5*h
        extended, _ = model.forward_sequence([[1, 4], [41, 7]], start,
                                             return_all_logits=True, fixed_route=(0,))
        np.testing.assert_array_equal(extended[:, 0], logits)

    def test_distinct_sessions_and_generation_readonly(self):
        config = replace(self.config, code_mode="binary_context_ema",
                         memory=MemoryConfig(enabled=True, key_size=4, value_size=4, protection=True))
        m = VectraModel.initialize(config)
        before = digest(m)
        initial = m.initial_state()
        ids, end = m.generate([1, 42], state=initial, max_new_tokens=4, sampling_seed=17)
        ids2, end2 = m.generate([1, 42], state=initial, max_new_tokens=4, sampling_seed=17)
        self.assertEqual(ids, ids2)
        self.assertTrue(1 <= len(ids) <= 4)
        self.assertTrue(all(value >= 2 for value in ids))
        state_equal(self, end, end2)
        state_equal(self, initial, m.initial_state())
        _, padded, _ = m.forward_step([0], end)
        state_equal(self, padded, end)
        end.reset()
        state_equal(self, end, initial)
        self.assertEqual(before, digest(m))


if __name__ == "__main__":
    unittest.main()

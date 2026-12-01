from dataclasses import replace
import os
import unittest

import numpy as np

from vectra import VectraConfig, VectraModel
from vectra.config import MemoryConfig
from vectra.memory.protection import update_bank


@unittest.skipUnless(os.getenv("VECTRA_TORCH_SMOKE_DEVICE"), "optional Torch device was not selected")
class OptionalBackendTest(unittest.TestCase):
    def test_torch_device_forward_optional_paths(self):
        device = os.environ["VECTRA_TORCH_SMOKE_DEVICE"]
        config = replace(VectraConfig.profile("debug"), max_reason_steps=3, usage_balance=True,
                         memory=MemoryConfig(enabled=True, key_size=4, value_size=4, protection=True))
        reference = VectraModel.initialize(config)
        actual = VectraModel.initialize(config, backend="torch", device=device)
        start = actual.initial_state(2)
        tokens = [[1,31,0,22],[1,8,2,0]]
        expected, ref_state = reference.forward_sequence(tokens, reference.initial_state(2),
                                                         return_all_logits=True)
        before = actual.parameter_arrays()
        output, end = actual.forward_sequence(tokens, start, return_all_logits=True)
        self.assertEqual(str(output.device), actual.backend.device)
        self.assertFalse(output.requires_grad)
        np.testing.assert_allclose(actual.backend.to_numpy(output),expected,atol=1e-6,rtol=1e-5)
        moved = end.to("cpu",backend="numpy")
        for name,tensor in moved.arrays().items():
            np.testing.assert_allclose(tensor,ref_state.arrays()[name],atol=1e-6,rtol=1e-5)
        for key,value in actual.parameter_arrays().items():
            np.testing.assert_array_equal(value,before[key])
        ids, next_state = actual.generate([1,31], max_new_tokens=2, temperature=0)
        self.assertTrue(ids and all(id >= 2 for id in ids))
        self.assertEqual(next_state.backend.device, actual.backend.device)


    def test_torch_protection_subunit_rows(self):
        model = VectraModel.initialize(VectraConfig.profile("debug"), backend="torch", device=os.environ["VECTRA_TORCH_SMOKE_DEVICE"])
        b = model.backend
        anchors = b.zeros((2, 2, 2))
        usage = b.zeros((2, 2))
        query = b.array(np.array([[0.5, 0.], [0., 1.]], np.float32), b.dtype)
        a, u = update_bank(anchors, usage, query, b)
        np.testing.assert_array_equal(b.to_numpy(a[0]), np.zeros((2, 2)))
        np.testing.assert_array_equal(b.to_numpy(a[1, :, 0]), [0., 1.])
        np.testing.assert_array_equal(b.to_numpy(u), [[0., 0.], [1., 0.]])

from contextlib import closing
from dataclasses import replace
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np

from vectra import VectraConfig, VectraModel
from vectra.backend.numpy_backend import NumPyBackend
from vectra.config import MemoryConfig
from vectra.language.sampling import distribution
from vectra.language.session import Message, Session, serialize_prompt
from vectra.language.tokenizer import BOS, EOS, PAD, UNK, ByteTokenizer, causal_pairs
from vectra.learning.codes import Codebook, cosine
from vectra.memory.apmu import direction, read, write
from vectra.memory.protection import ProtectionDomainError, update_bank
from vectra.memory.store import KnowledgeStore


class ComponentTest(unittest.TestCase):
    def test_utf8_streaming_and_token_validation(self):
        t = ByteTokenizer()
        self.assertEqual((PAD, BOS, EOS, UNK, t.vocab_size), (0, 1, 2, 3, 260))
        for value in ("", "Строка\n🙂 English\0", "é e\u0301 𐍈"):
            ids = t.encode(value, True, True)
            self.assertEqual(ids[1:-1], [4+b for b in value.encode("utf-8")])
            self.assertEqual(t.decode(ids, errors="strict"), value)
            decoder = t.incremental(errors="strict")
            self.assertEqual("".join(decoder.decode([token]) for token in ids)+decoder.decode([], final=True),
                             value)
        with self.assertRaises(UnicodeDecodeError):
            t.decode([259], errors="strict")
        self.assertEqual(t.decode([259]), "\ufffd")
        self.assertEqual(t.decode([0, 1, 2, 3], special="show"), "<PAD><BOS><EOS><UNK>")
        for invalid in (-1, 260, 1.1, True, "4"):
            self.assertRaises(ValueError, t.decode, [invalid])
        self.assertEqual(causal_pairs([1, 4, 2, 0]), ([1, 4, 2], [4, 2, 0], [True, True, False]))

    def test_binary_codes_and_features(self):
        c = VectraConfig.profile("debug")
        book = Codebook(c)
        arrays = book.arrays()
        self.assertEqual(arrays["binary"].shape, (260, 9))
        np.testing.assert_array_equal(book.encode_targets([0, 5])[:, :4], [[-1,-1,-1,-1], [1,-1,1,-1]])
        self.assertEqual(len(np.unique(arrays["binary"], axis=0)), 260)
        shuffle = Codebook(replace(c, code_mode="permuted_binary"))
        match = Codebook(replace(c, code_mode="permuted_binary", seed=99))
        np.testing.assert_array_equal(shuffle.arrays()["binary"], match.arrays()["binary"])
        self.assertFalse(np.array_equal(shuffle.arrays()["binary"], arrays["binary"]))
        semantic = Codebook(replace(c, code_mode="binary_context_ema"))
        self.assertFalse(semantic.encode_targets([5])[:, 9:].any())
        self.assertEqual(cosine(np.zeros(2), np.ones(2)), 0)
        self.assertAlmostEqual(cosine(np.array([1.,1.]), np.array([-1.,-1.])), -1)

    def test_protected_direction_and_runtime_matrix_bounds(self):
        key = np.array([0.6, 0.8, 0.])
        anchors = np.array([[1., 0., 0.], [0., 0.6, 0.], [0., 0.8, 0.]])
        strengths = np.array([9., 2., 0.])
        matrix = np.array([[1.,0.,0.],[0.,1.,0.]])
        val = np.array([0., 2.])
        for release in (0., 0.4, 1.):
            coeff = strengths*(1-release*np.abs(anchors.T @ key))
            expected = np.linalg.solve(np.eye(3) + (anchors*coeff) @ anchors.T, key)
            np.testing.assert_allclose(direction(key, anchors, strengths, release), expected, atol=1e-14)
            denominator = max(0.1 + key @ expected, np.linalg.norm(expected)/2)
            updated = write(matrix, key, val, anchors, strengths, release=release)
            error = val - matrix @ key
            np.testing.assert_allclose(updated, matrix + 0.5*np.outer(error,expected)/denominator, atol=1e-14)
            self.assertLessEqual(np.linalg.norm(val-read(updated,key)), np.linalg.norm(error))
            self.assertLessEqual(np.linalg.norm(updated-matrix), np.linalg.norm(error))
        one = anchors[:, :1]
        np.testing.assert_allclose(direction(key, one), key-0.9*one[:, 0]*(key @ one[:, 0]))
        np.testing.assert_array_equal(write(matrix, np.zeros(3), val), matrix)
        np.testing.assert_allclose(write(matrix, key, val, mode="delta"),
                                   matrix + 0.5*np.outer(val-matrix@key, key))
        self.assertRaises(ValueError, write, matrix, key, val, anchors, strengths, release=-0.1)

    def test_causal_bank_and_subunit_domain(self):
        b = NumPyBackend("cpu", "float64")
        a = np.zeros((1, 2, 2))
        usage = np.zeros((1, 2))
        query = np.array([[1., 0.]])
        next_a, next_usage = update_bank(a, usage, query, b)
        np.testing.assert_array_equal(next_a[0, :, 0], query[0])
        np.testing.assert_array_equal(next_usage, [[1, 0]])
        self.assertFalse(a.any())
        stable, scored = update_bank(next_a, next_usage, -query, b)
        np.testing.assert_array_equal(stable, next_a)
        np.testing.assert_allclose(scored, [[1.99, 0]])
        for dtype in (np.float32, np.float64):
            backend = NumPyBackend("cpu", np.dtype(dtype).name)
            for q in ([0.5, 0.], [0., 0.], [0.9, 0.]):
                for old_a, old_usage in ((a, usage), (next_a, next_usage)):
                    old_a, old_usage = old_a.astype(dtype), old_usage.astype(dtype)
                    actual_a, actual_usage = update_bank(old_a, old_usage, np.array([q], dtype=dtype), backend)
                    np.testing.assert_array_equal(actual_a, old_a)
                    np.testing.assert_array_equal(actual_usage, old_usage)
            self.assertRaises(ProtectionDomainError, update_bank, a.astype(dtype), usage.astype(dtype), np.array([[1.1, 0.]], dtype=dtype), backend)
        mixed_a, mixed_usage = update_bank(np.repeat(a, 2, axis=0), np.repeat(usage, 2, axis=0), np.array([[0.5, 0.], [0., 1.]]), b)
        np.testing.assert_array_equal(mixed_a[0], a[0])
        np.testing.assert_array_equal(mixed_a[1, :, 0], [0., 1.])
        np.testing.assert_array_equal(mixed_usage, [[0, 0], [1, 0]])
        n = MemoryConfig(enabled=True, key_size=4, value_size=4, protection=True)
        c = replace(VectraConfig.profile("debug"), memory=n, dtype="float64")
        m = VectraModel.initialize(c)
        start = m.initial_state()
        _, state, trace = m.forward_step([31], start, return_trace=True)
        x = trace.context[0]
        key = x[:4]/np.linalg.norm(x[:4])
        np.testing.assert_allclose(trace.final, trace.context)
        np.testing.assert_allclose(state.memory[0], write(start.memory[0], key, np.tanh(x[4:8])))
        self.assertFalse(start.protection.any())
        enabled, _, second = m.forward_step([97], state, return_trace=True)
        x = second.context[0]
        q = x[:4]/np.linalg.norm(x[:4])
        expected = state.memory[0] @ q
        expected *= min(1,2/max(np.linalg.norm(expected),1e-12))
        np.testing.assert_allclose(second.final[:, 4:8], second.context[:, 4:8]+0.25*expected)
        self.assertTrue(np.isfinite(enabled).all())

    def test_sampling_filters_and_ties(self):
        x = np.array([20, 30, 1, 1, 1, -3], np.float32)
        ids, p = distribution(x, temperature=0)
        np.testing.assert_array_equal(ids, [2])
        np.testing.assert_array_equal(p, [1])
        ids, p = distribution(x, top_k=2, top_p=0.5)
        np.testing.assert_array_equal(ids, [2])
        np.testing.assert_array_equal(p, [1])
        ids, p = distribution(x, top_p=0.63)
        np.testing.assert_array_equal(ids, [2, 3])
        np.testing.assert_allclose(p, [0.5, 0.5])
        ids, p = distribution(x, 1, 0, 1)
        np.testing.assert_array_equal(ids, [2, 3, 4, 5])
        np.testing.assert_allclose(p, np.array([1,1,1,np.exp(-4)])/(3+np.exp(-4)))
        self.assertRaises(ValueError, distribution, np.array([0,0,np.inf]))
        self.assertRaises(ValueError, distribution, x, top_k=7)

    def test_checkpoints_and_rejections(self):
        config = replace(VectraConfig.profile("debug"), code_mode="binary_context_ema", usage_balance=True)
        m = VectraModel.initialize(config)
        _, state, _ = m.forward_step([31], m.initial_state())
        with TemporaryDirectory() as directory:
            path = Path(directory)/"weights.vectra"
            m.save_checkpoint(path, True, state=state)
            restored, saved_state = VectraModel.load_checkpoint(path, return_state=True)
            self.assertEqual(restored.checkpoint_status, "unknown_external")
            self.assertEqual(restored.config, config)
            for name, value in m.parameter_arrays().items():
                np.testing.assert_array_equal(value, restored.parameter_arrays()[name])
            np.testing.assert_array_equal(m.forward_step([19], state)[0],
                                          restored.forward_step([19], saved_state)[0])
            with zipfile.ZipFile(path) as source:
                manifest = source.read("manifest.json")
                stream = bytearray(source.read("arrays.npz"))
            stream[20] ^= 1
            corrupt = Path(directory)/"corrupt.vectra"
            with zipfile.ZipFile(corrupt, "w") as archive:
                archive.writestr("manifest.json", manifest)
                archive.writestr("arrays.npz", stream)
            self.assertRaisesRegex(ValueError, "NPZ checksum", VectraModel.load_checkpoint, corrupt)
            m.save_checkpoint(path)
            _, missing = VectraModel.load_checkpoint(path, return_state=True)
            self.assertIsNone(missing)

    def test_store_bm25_fts_and_fallback(self):
        with TemporaryDirectory() as directory:
            for enable_fts in (False, True):
                with self.subTest(fts=enable_fts):
                    path = Path(directory)/f"index-{enable_fts}.sqlite"
                    with KnowledgeStore(path, max_bytes=1 << 20, enable_fts=enable_fts) as store:
                        with closing(sqlite3.connect(":memory:")) as probe:
                            fts_supported = bool(probe.execute(
                                "SELECT sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[0])
                        self.assertEqual(store.fts, enable_fts and fts_supported)
                        store.put("b", "слово слово", {"field": 3})
                        store.put("a", "слово текст")
                        store.put("c", "text")
                        hits = store.search("СЛОВО")
                        self.assertEqual([entry.id for entry in hits], ["b", "a"])
                        expected = math.log1p(1.5/2.5)*2*2.2/(2+1.2*(0.25+0.75*2/(5/3)))
                        self.assertAlmostEqual(hits[0].score, expected, places=14)
                        self.assertEqual(store.get("b"), ("слово слово", {"field": 3}))
                        self.assertTrue(store.delete("b"))
                        self.assertEqual([entry.id for entry in store.search("слово")], ["a"])
                        self.assertFalse(store.search("отсутствует"))
                        self.assertRaises(ValueError, store.search, "x"*4097)

    def test_checkpoint_save_checks_restore_budget_before_replace(self):
        config = VectraConfig.profile("debug")
        budget = config.estimate(1)
        limited = replace(config, ram_budget_bytes=budget["budget_estimate_bytes"]
                          + budget["parameter_bytes_upper"])
        model = VectraModel.initialize(limited)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.vectra"
            VectraModel.initialize(config).save_checkpoint(path)
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "allocation budget"):
                model.save_checkpoint(path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(directory).iterdir()), [path])
            VectraModel.load_checkpoint(path)

    def test_external_tokenizer_identity(self):
        config = replace(VectraConfig.profile("debug"), vocab_size=32, external_tokenizer_sha256="a"*64)
        m = VectraModel.initialize(config)
        self.assertEqual(m.tokenizer_metadata()["sha256"], "a"*64)
        self.assertEqual(m.forward_step([31], m.initial_state())[0].shape, (1,32))
        self.assertRaises(ValueError, Session, m)
        self.assertRaises(ValueError, replace(config, external_tokenizer_sha256=None).validate)

    def test_session_serialization_only(self):
        self.assertEqual(serialize_prompt([Message("user", "hello")]), "User: hello\nAssistant: ")
        m = VectraModel.initialize(VectraConfig.profile("debug"))
        session = Session(m)
        session.add("user", "текст")
        self.assertEqual(session.messages[0].role, "user")
        self.assertRaises(ValueError, session.infer)


if __name__ == "__main__":
    unittest.main()

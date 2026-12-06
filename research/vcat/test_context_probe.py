import unittest
from pathlib import Path
import vcat
from context_probe import records,check_data,MAP,TRAIN,VAL
class ContextProbeTests(unittest.TestCase):
    def test_fixed_dataset(self):
        rows=vcat.read_jsonl(Path(__file__).resolve().parents[2]/'vcat_data/context_probe_v01.jsonl');check_data(rows)
        self.assertEqual(len(rows),128);self.assertEqual(len({r['prompt'] for r in rows}),128)
        self.assertEqual(sum(r['split']=='train' for r in rows),96);self.assertEqual(sum(r['split']=='val' for r in rows),32)
        self.assertFalse(set(TRAIN)&set(VAL))
    def test_balanced_first_byte_and_eos(self):
        for r in records():
            seq,q,start=vcat.encode_record(r);self.assertEqual(len(seq)-1-start,2);self.assertEqual(seq[start+1],4+ord(MAP[r['probe_key']]));self.assertEqual(seq[-1],2);self.assertFalse(q)

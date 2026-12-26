"""CPU-only checks using synthetic vectors and a temporary token inventory."""
from array import array
from hashlib import sha256
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import score


class LogitGateTest(unittest.TestCase):
    def test_softmax_kl_and_ranks(self):
        # Ref probabilities 2/3,1/3; candidate 1/3,2/3, with the rest underflowed.
        ref = [-1000.0] * score.VOCAB
        ref[:2] = [math.log(2.0), 0.0]
        alt = ref.copy()
        alt[:2] = list(reversed(ref[:2]))
        row = score.metrics(ref,alt)
        self.assertAlmostEqual(row["kl_ref_candidate_nats"],math.log(2.0)/3)
        self.assertEqual(row["failed_checks"],"kl_nats")
        self.assertEqual(row["ref_top1_candidate_rank"],2)
        self.assertEqual(row["candidate_top1_ref_rank"],2)

    def test_nonfinite_and_maximum(self):
        ref = [0.0] * score.VOCAB
        alt = ref.copy()
        alt[167] = 2.0
        row = score.metrics(ref,alt)
        self.assertEqual(row["verdict"],"FAIL")
        self.assertEqual(row["max_abs_vocab_id"],167)
        self.assertIn("max_abs",row["failed_checks"])
        self.assertIn("candidate_top1_in_ref_top5",row["failed_checks"])
        alt[167] = math.inf
        self.assertEqual(score.metrics(ref,alt)["failed_checks"],"finite")

    def test_full_capture_sizes_and_consumed_ids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a,b = root/"reference",root/"candidate"
            a.mkdir()
            b.mkdir()
            tokens = root/"frozen.csv"
            text = "position,input_token\n"+"".join(f"{p},{128000 if not p else p}\n" for p in range(score.TOKEN_COUNT))
            tokens.write_text(text)
            (a/"tokens.csv").write_text(text)
            (b/"tokens.csv").write_text(text)
            raw = array("f",[0.0]) * score.VOCAB
            raw[37] = 3.0
            if sys.byteorder!="little":
                raw.byteswap()
            fixture = root/"blob"
            fixture.write_bytes(raw.tobytes())
            for p in score.POSITIONS:
                for d in (a,b):
                    os.link(fixture,d/f"logits-{p}.f32")
            fake_digest = sha256(tokens.read_bytes()).hexdigest()
            with patch.object(score,"TOKEN_SHA256",fake_digest):
                out = root/"results"
                report = score.score(a,b,tokens,out)
                self.assertEqual(report["verdict"],"PASS")
                self.assertEqual(report["top1_matches"],9)
                (b/"tokens.csv").write_text(text.replace("1,1\n","1,7\n",1))
                report=score.score(a,b,tokens,out)
                self.assertEqual(report["verdict"],"INCOMPLETE")
                self.assertIn("position 1",report["error"])
                (b/"tokens.csv").write_text(text)
                wrong = b/"logits-0.f32"
                wrong.unlink()
                wrong.write_bytes(b"abcdefgh")
                report=score.score(a,b,tokens,out)
                self.assertEqual(report["verdict"],"INCOMPLETE")
                self.assertIn("expected 513024 bytes",report["error"])


if __name__=="__main__":
    unittest.main()

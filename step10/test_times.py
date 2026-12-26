"""Check timing pairing, quantiles, fixed history and the numerical prerequisite with synthetic spans."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import times


class TimingTest(unittest.TestCase):
    def test_full_trajectory_and_gates(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            trials,tokens,gate,out = (root/n for n in ("trials.csv","tokens.csv","gate.json","results"))
            body=["round,order,engine,pp512_ns,tg128_ns"]
            steps=["round,order,engine,step,position,ns"]
            for r,order in enumerate(times.ORDERS):
                for j,engine in enumerate(order):
                    scale=2 if engine=="nnjava" else 1
                    tick=3000*scale
                    body.append(f"{r},{j},{engine},{1000*scale},{tick*128}")
                    steps.extend(f"{r},{j},{engine},{i},{4096+i},{tick}" for i in range(128))
            trials.write_text("\n".join(body)+"\n")
            tokens.write_text("\n".join(steps)+"\n")
            gate.write_text(json.dumps(dict(verdict="PASS",passing_positions=9,finite_positions=9,
                                            positions=times.POSITIONS,vocab=times.VOCAB,gate_sha256=times.GATE_DIGEST,
                                            token_file_sha256={"frozen":times.TOKEN_SHA256})))
            stats=times.score(trials,tokens,gate,out)
            self.assertTrue(all(r["paired_ratio_p50"]==2 and r["aggregate_nnjava_over_llama_time"]==2 for r in stats))
            with (out/"engines.csv").open() as f:
                arms=list(csv.DictReader(f))
            self.assertEqual([int(r["timed_decode_tokens"]) for r in arms],[512,512])
            self.assertEqual([float(r["token_p90_ms"]) for r in arms],[.006,.003])
            tokens.write_text(tokens.read_text().replace(",4223,",",4222,",1))
            with self.assertRaisesRegex(ValueError,"Invalid advancing"):
                times.score(trials,tokens,gate,out)
            gate.write_text('{"verdict":"FAIL"}')
            with self.assertRaisesRegex(ValueError,"must pass first"):
                times.score(trials,tokens,gate,out)


if __name__=="__main__":
    unittest.main()

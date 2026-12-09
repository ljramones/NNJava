"""Committed evidence must carry ~, never the local home directory (tools/benchmark_support.py)."""
import json
from pathlib import Path
import tempfile
import unittest

from benchmark_support import portable_evidence


class PortableEvidenceTest(unittest.TestCase):
    def test_home_prefix_becomes_tilde_in_text_files_only(self):
        home = "/home/someone"  # any home directory; the Hygiene check refuses macOS home paths in tracked files
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run").mkdir()
            (root / "run/report.json").write_text(json.dumps({
                home + "/m2/a.jar": "sha", "command": ["java", "--module-path=" + home + "/m2/a.jar:" + home + "/m2/b.jar"],
                "home": home, "neighbour": home + "z/kept"}))
            (root / "run/log.txt").write_text(f"file:{home}/repo/target/x.jar\n")
            (root / "logits.f32").write_bytes(b"\xff\xfe" + home.encode())
            self.assertEqual(portable_evidence(root, home), 2)
            report = json.loads((root / "run/report.json").read_text())
            self.assertEqual(set(report), {"~/m2/a.jar", "command", "home", "neighbour"})
            self.assertEqual(report["command"][1], "--module-path=~/m2/a.jar:~/m2/b.jar")
            self.assertEqual((report["home"], report["neighbour"]), ("~", home + "z/kept"))
            self.assertEqual((root / "run/log.txt").read_text(), "file:~/repo/target/x.jar\n")
            self.assertEqual((root / "logits.f32").read_bytes(), b"\xff\xfe" + home.encode())   # binary left alone
            self.assertEqual(portable_evidence(root, home), 0)   # idempotent


if __name__ == "__main__":
    unittest.main()

"""Verify the previous evidence and the reserved evaluation byte for byte."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home()
ARCHIVE = HOME / "Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step26/NNJava-Step26-review.zip"
ORIGINAL = Path("/private/tmp/nnjava-step26")
def digest(data):
    return hashlib.sha256(data).hexdigest()
def main():
    runtime = json.loads((ORIGINAL / "model/runtime.json").read_text())
    expected = ARCHIVE.with_name(ARCHIVE.name + ".sha256").read_text().split()[0]
    assert digest(ARCHIVE.read_bytes()) == expected
    with ZipFile(ARCHIVE) as z:
        rows = z.read("SHA256SUMS").decode().splitlines()
        reserved = {}
        for row in rows:
            sha, key = row.split("  ", 1)
            assert digest(z.read(key)) == sha
            if key.startswith("next-evaluation/"):
                assert digest((ORIGINAL / key).read_bytes()) == sha
                reserved[key] = sha
        assert len(reserved) >= 7
    base = subprocess.check_output(["git", "-C", str(ROOT / "checkout"), "rev-parse", "HEAD"],text=True).strip()
    assert base == "36f862e66aee639fcea5417ebfe5ab993921e441"
    result = dict(step26_packet=expected, step26_verified_members=len(rows), base=base, original_reserved_sha256=reserved, runtime=runtime, platform=platform.platform(), cpu=platform.machine(), trained_adapter_location="Final normalized hidden activation to output logits")
    (ROOT/"audit/origin.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__ == "__main__":
    main()

"""Verify the exact pinned model, runtime, Bell-only materials and original adapter hashes."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
S31=Path('/private/tmp/nnjava-step31')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    c=ROOT/'control/inputs'
    pin=json.loads((c/'runtime.json').read_text())
    files={**pin['jars'],pin['fixed_model']:pin['checkpoint_sha256']}
    adapters=json.loads((c/'adapter-hashes.json').read_text())['pairs']['bell']
    for name,expected in adapters.items():
        files[str(S31/'runs/bell-fit'/name)]=expected
    for path,digest in files.items():
        if sha(Path(path))!=digest:raise ValueError(path)
    for filename,saved in [('data/bell/eval.jsonl','bell-questions.jsonl'),('runs/bell-fit/paths.jsonl','bell-object-paths.jsonl')]:
        assert sha(S31/filename)==sha(c/saved)
    print(f"{len(set(adapters.values()))} unique adapter snapshots, base checkpoint and {len(pin['jars'])} runtime JARs verified")
if __name__=='__main__':main()

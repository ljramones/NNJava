"""Verify the compact research packet, including the membership of its manifest."""
import hashlib,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=root/'SHA256SUMS';entries=set()
for line in manifest.read_text().splitlines():
    digest,name=line.split('  ',1);p=(root/name).resolve()
    assert p.is_relative_to(root) and p.is_file() and name not in entries and sha(p)==digest,name
    entries.add(name)
allfiles={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p!=manifest}
assert entries==allfiles
print(f'{len(entries)} entries verified.')

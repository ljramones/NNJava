"""Verify a review packet's SHA-256 manifest, including completeness."""
import hashlib, sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
manifest=root/'SHA256SUMS'
entries={}
for line in manifest.read_text().splitlines():
    sha,name=line.split('  ',1)
    p=(root/name).resolve()
    assert p.is_relative_to(root) and name not in entries and p.is_file(),name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sha,name
    entries[name]=sha
actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p!=manifest}
assert set(entries)==actual, sorted(actual.symmetric_difference(entries))
print(f'{len(entries)} packet members passed SHA-256 verification.')

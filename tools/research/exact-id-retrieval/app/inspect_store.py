"""Independently compare each durable Java record with the direct evidence manifest."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct


def read_record(path):
    raw = path.read_bytes()
    if len(raw) < 12:
        raise ValueError(f"Truncated header in {path}")
    magic, revision, id_size = struct.unpack_from(">III", raw)
    if magic != 0x4E4E5231 or revision < 1 or id_size < 1 or 12 + id_size >= len(raw):
        raise ValueError(f"Invalid record header in {path}")
    identity = raw[12:12 + id_size]
    source = raw[12 + id_size:]
    if path.name != hashlib.sha256(identity).hexdigest() + ".record":
        raise ValueError(f"Filename and embedded identity disagree in {path}")
    return identity.decode("utf-8"), revision, source.decode("utf-8")


def compare(store, manifest):
    expected = {}
    for row in manifest.read_text(encoding="utf-8").splitlines():
        ident, revision, source = row.split("\t")
        if ident in expected:
            raise ValueError(f"Duplicate record in independent manifest: {ident}")
        expected[ident] = (int(revision), base64.b64decode(source, validate=True).decode("utf-8"))
    observed = {}
    for path in sorted(store.glob("*.record")):
        ident, revision, source = read_record(path)
        if ident in observed:
            raise ValueError(f"Duplicate stored identity: {ident}")
        observed[ident] = (revision, source)
    if expected != observed:
        different = sorted(k for k in expected.keys() | observed.keys() if expected.get(k) != observed.get(k))
        raise ValueError(f"Physical evidence disagrees with the direct manifest for {different}")
    return dict(records=len(observed), revisions={k: observed[k][0] for k in sorted(observed)},
                manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("store", type=Path)
    p.add_argument("direct_manifest", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    output = json.dumps(compare(args.store, args.direct_manifest), indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(output)
    print(output, end="")

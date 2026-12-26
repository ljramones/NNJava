"""Record source provenance without inspecting any prior campaign's reserved questions."""
import hashlib,json,platform,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path

r=Path(__file__).resolve().parents[1]
durable=Path.home()/"Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step27"
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
archives={}
for p in durable.glob("*.zip"):
    value=sha(p)
    assert value==p.with_suffix(".zip.sha256").read_text().split()[0]
    archives[p.name]=value
base=subprocess.check_output(["git","-C",str(r/"checkout"),"rev-parse","HEAD"],text=True).strip()
assert base=="b1cc208937c5c7999cd217d97c8ae835865cda3f"
out=dict(base=base,utc=datetime.now(timezone.utc).isoformat(),platform=platform.platform(),processor=platform.machine(),input_archives=archives,m4_model=json.loads((r/"model/runtime.json").read_text())["checkpoint_sha256"],fixture_sha256=sha(r/"data/SHA256SUMS"),commission_sha256=sha(r/"control/commission.md"),excluded_data="No prior reserved evaluation imported into Step 28. Prior review ZIPs hashed without extraction.")
(r/"audit/provenance.json").write_text(json.dumps(out,indent=2)+"\n")

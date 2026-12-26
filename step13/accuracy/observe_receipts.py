"""Low-resource watcher for the externally locked overnight GPU jobs. This process never launches a GPU task."""
import hashlib,json,sys,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path('/private/tmp/step13-20261128')
A=ROOT/'accuracy'
OUT=A/'trace-ready.json'
end=time.monotonic()+16*3600
def h(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
while time.monotonic()<end:
    stages=[json.loads(x) for x in (ROOT/'control/stages.jsonl').read_text().splitlines() if x.strip()]
    found={r['stage']:r['exit'] for r in stages if r['stage'] in ('native-trace','nn-trace')}
    if len(found)==2:
        rows=[];missing=[]
        for doc,target in [('legal',388),('technical',102)]:
            for pos in [63,target]:
                for arm,trace,old in [('packed',A/'nn-trace',A/'nn-all'/doc/'packed'),('native',A/'native-trace',A/'native-all'/doc)]:
                    files=[base/f'logits-{pos}.f32' for base in [old,trace/doc/'ordinary',trace/doc/'trace']]
                    if all(f.is_file() for f in files):
                        digests=[h(f) for f in files]
                        rows.append(dict(document=doc,position=pos,engine=arm,identical=len(set(digests))==1,sha256=digests))
                    else:missing.extend(str(f) for f in files if not f.is_file())
        o=dict(time=datetime.now(timezone.utc).isoformat(),stage_exit=found,controls=rows,missing=missing,
               broad_trace_verified=not any(found.values()) and not missing and all(r['identical'] for r in rows) and len(rows)==8)
        tmp=OUT.with_suffix('.tmp');tmp.write_text(json.dumps(o,indent=2)+'\n');tmp.replace(OUT);break
    time.sleep(10)

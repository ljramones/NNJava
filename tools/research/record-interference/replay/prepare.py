"""Build against the pinned Step 28 JVM runtime."""
from pathlib import Path
import json,hashlib,subprocess,os
root=Path(__file__).resolve().parent
cfg=json.loads((root/'pinned-runtime.json').read_text())
classes=root/'classes';classes.mkdir(exist_ok=True)
java=Path(cfg['java']);cp=os.pathsep.join(cfg['jars'])
src=[root/k for k in ['Adapter.java','Step28.java','Replay29.java']]
subprocess.run([str(java.with_name('javac')),'--release','25','-cp',cp,'-d',str(classes),*map(str,src)],check=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert all(sha(Path(f))==h for f,h in cfg['jars'].items())
(root/'runtime.json').write_text(json.dumps({'sources':{p.name:sha(p) for p in src},'classes':{p.name:sha(p) for p in sorted(classes.glob('*.class'))},'pinned_checkpoint_sha256':cfg['checkpoint_sha256']},indent=2)+'\n')

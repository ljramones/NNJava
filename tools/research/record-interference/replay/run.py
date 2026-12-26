"""One measured process for both orders and their midpoint counterfactuals."""
import hashlib,json,os,subprocess,sys,tempfile,time,shutil
from datetime import datetime,timezone
from pathlib import Path

root=Path(__file__).resolve().parent
old=Path('/private/tmp/nnjava-step28/runs')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
def save(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
def verify_reference(d):
    manifest=read(root/'reference-sha256.json')
    for name,want in manifest.items():
        if sha(d/name)!=want:raise RuntimeError(f'Changed Step 28 reference file {name}')
    return d

def reference():
    d=root/'reference'
    if not (old/'fix-two/positions.jsonl').is_file():return verify_reference(d)
    d.mkdir(exist_ok=True)
    shutil.copyfile(old/'fix-two/jobs.tsv',d/'jobs.tsv')
    assert read(old/'fix-two/command.json')['jobs_sha256']==sha(d/'jobs.tsv')
    meta=read(old/'fix-two/complete.json')
    save(d/'snapshots.json',meta['snapshot_sha256'])
    inp=rows(old/'fix-two/positions.jsonl')
    fields=['id','update_before','rollout','pos','token','base_logits_sha256','source_logits_sha256','student_logits_sha256']
    with (d/'positions.tsv').open('w') as f:
        f.write('\t'.join(fields)+'\n')
        for item in inp:f.write('\t'.join(str(item[k]) for k in fields)+'\n')
    mid=next(v for v in rows(old/'mid-fix-two/positions.jsonl') if v['id']=='q00b-two-teach' and v['pos']==3)
    late=next(v for v in inp if v['update_before']==49 and v['rollout']==0 and v['pos']==3)
    assert mid['token']==1589 and late['token']==1206 and mid['base_logits_sha256']==late['base_logits_sha256']
    save(d/'anchor.json',{'mid':mid,'next':late,'step28_commit':'0112155ef64597916083e05811318d1f259a1099','training_ledger_sha256':sha(old/'fix-two/positions.jsonl'),'cold_mid_ledger_sha256':sha(old/'mid-fix-two/positions.jsonl')})
    return verify_reference(d)
def run():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    d=reference(); cfg=read(root/'pinned-runtime.json')
    out=root/'results'
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):raise RuntimeError('Existing replay output, retain before retry')
    runtime=read(root/'runtime.json')
    assert all(sha(root/'classes'/p)==h for p,h in runtime['classes'].items())
    cp=os.pathsep.join([str(root/'classes'),*cfg['jars']])
    args=[cfg['java'],'--enable-native-access=ALL-UNNAMED','-Xmx3g','-cp',cp,'Replay29',cfg['fixed_model'],str(d/'jobs.tsv'),str(out)]
    save(out/'command.json',dict(argv=args,utc=datetime.now(timezone.utc).isoformat(),runtime_sha256=sha(root/'runtime.json'),step28_ledger_sha256=read(d/'anchor.json')['training_ledger_sha256'],phase='capture and replay'))
    t=time.monotonic()
    with (out/'java.log').open('w') as log:
        rc=subprocess.run(['/usr/bin/time','-l',*args],cwd=root,stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,)).returncode
    elapsed=time.monotonic()-t
    peak={}
    for line in (out/'java.log').read_text().splitlines():
        for key in ['maximum resident set size','peak memory footprint']:
            if line.strip().endswith(key):peak[key]=int(line.strip().split()[0])
    save(out/'process.json',dict(exit=rc,java_wall_seconds=elapsed,peak_bytes=peak))
    if rc:
        print((out/'java.log').read_text()[-2000:]);raise SystemExit(rc)
    subprocess.run([sys.executable,'-B',str(root/'verify.py'),str(root)],check=True)
if __name__=='__main__':run()

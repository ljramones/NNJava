"""Verify cold-process identity, checkpoint hashes, and source-free, matched test inputs."""
from pathlib import Path
import hashlib,json,base64
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(r):
    out={}
    bytask={};pidset=set()
    for d in sorted((r/'runs').iterdir()):
        if not (d/'complete.json').exists():continue
        m=read(d/'model.json');pid=m['pid']
        assert pid not in pidset
        pidset.add(pid)
        cmd=read(d/'command.json');options=cmd['options']
        if options['mode']!='student':continue
        observations=[]
        for line in (d/'jobs.tsv').read_text().splitlines():
            id,fmt,student,teacher,quota=line.split('\t')
            assert student and teacher==''
            s=base64.b64decode(student).decode()
            assert '\nReference: (none provided)\nQuestion: ' in s
            observations.append(id)
        completed=read(d/'complete.json')
        assert completed['totals']['source_prefills']==0 and completed['totals']['source_decode_calls']==0
        checkpoint=None
        if options['load']:
            raw=Path(options['load']);fit=r/'runs'/raw.parent.name
            if (fit/'complete.json').exists():
                checkpoint=read(fit/'complete.json')['snapshot_sha256'][raw.name]
                assert checkpoint==cmd['input_adapter_sha256']
                if (fit/raw.name).exists():assert sha(fit/raw.name)==checkpoint
        digest=sha(d/'jobs.tsv')
        if d.name not in ('qual-parent',) and d.name.startswith(('cold-','mid-','qual-test-')):
            task='two' if any('two' in i for i in observations) else 'short'
            assert digest==bytask.setdefault(task,digest),d.name
        out[d.name]=dict(pid=pid,inputs=len(observations),source_contexts=0,input_hash=digest,checkpoint_sha256=checkpoint)
    return dict(separate_processes=len(pidset),checks=out)
if __name__=='__main__':
    import sys
    root=Path(sys.argv[1]).resolve();out=run(root)
    Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n')
    print(len(out['checks']),'source-free evaluation processes')

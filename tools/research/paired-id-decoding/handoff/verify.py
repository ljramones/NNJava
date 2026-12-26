"""Extract and independently rescore the compact packet in an empty directory."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
from zipfile import ZipFile
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(path):
    with tempfile.TemporaryDirectory(prefix='step33-verify-') as directory:
        root=Path(directory)
        with ZipFile(path) as z:
            entries={key:digest for digest,key in [l.split('  ',1) for l in z.read('SHA256SUMS').decode().splitlines()]}
            assert set(z.namelist())==set(entries)|{'SHA256SUMS'} and len(z.namelist())==len(entries)+1
            for k,digest in entries.items():
                rel=PurePosixPath(k)
                assert not rel.is_absolute() and '..' not in rel.parts and rel.as_posix()==k
                p=root/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(k))
                assert sha(p)==digest,k
        for stage in ('fork','free'):
            ticket=json.loads((root/f'control/{stage}-ready.json').read_text())
            for k,digest in ticket['source_hashes'].items():assert sha(root/k)==digest,k
        for k,digest in json.loads((root/'score/scoring-freeze.json').read_text()).items():
            assert sha(root/'score'/k)==digest,k
        for command,outputs in [
            (['fork/analyze.py'],['fork/out/'+x for x in ['checks.json','forced-forks.csv','forced-continuations.csv']]),
            (['score/score.py','evaluate'],['score/'+x for x in ['free-answers.csv','paired-answers.csv','outcomes.csv','verdict.json']]),
            (['audit/crosscheck.py'],['audit/crosscheck.json']),
            (['audit/primary.py'],['audit/primary-paths.csv']),
            (['free/verify.py','check'],['free/'+x for x in ['checks.json','work.csv','divergences.csv']])
        ]:
            for out in outputs:(root/out).unlink()
            subprocess.run([sys.executable,'-B',*command],cwd=root,stdout=subprocess.DEVNULL,check=True)
            for out in outputs:assert sha(root/out)==entries[out],out
        stages=[json.loads(l) for l in (root/'control/stages.jsonl').read_text().splitlines()]
        assert [r['phase'] for r in stages]==['fork','free'] and all(r['exit']==0 for r in stages)
        assert stages[0]['end']<=stages[1]['start']
        print(f'Verified {len(entries)} files and reproduced the forced results, free scoring and shared-prefix checks.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('packet',type=Path)
    main(p.parse_args().packet)

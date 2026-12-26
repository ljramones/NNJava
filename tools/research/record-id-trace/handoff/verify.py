"""Verify all files in the review, replay the head arithmetic, and optionally check the local raw vectors."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
from zipfile import ZipFile

def read_archive(path, expected=None, dest=None):
    with ZipFile(path) as z:
        names=z.namelist()
        assert len(names)==len(set(names))
        manifest=dict((name,digest) for digest,name in [v.split('  ',1) for v in z.read('SHA256SUMS').decode().splitlines()])
        assert set(names)==set(manifest)|{'SHA256SUMS'}
        if expected is not None:assert manifest==expected
        for k,digest in manifest.items():
            local=PurePosixPath(k)
            assert not local.is_absolute() and '..' not in local.parts and local.as_posix()==k
            raw=z.read(k)
            assert hashlib.sha256(raw).hexdigest()==digest,k
            if dest is not None:
                p=dest/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
        return manifest
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('packet',type=Path)
    parser.add_argument('--residuals',type=Path)
    a=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        manifest=read_archive(a.packet,dest=root)
        inventory=json.loads((root/'inventory.json').read_text())
        assert {k:v['sha256'] for k,v in inventory.items() if v['group']=='review'}=={k:v for k,v in manifest.items() if k!='inventory.json'}
        if a.residuals:
            raw=read_archive(a.residuals,{k:v['sha256'] for k,v in inventory.items() if v['group']=='residuals'},dest=root)
            print(f'Checked {len(raw)} raw residual vectors.')
        recalculations=[('analysis/offset.py',['analysis/shared-offset.json','analysis/shared-offset.csv']),
                                ('head/analyze.py',['head/out/contributions.csv','head/out/id-effect.csv','head/out/checks.json']),
                        ('head/neutral.py',['head/out/neutral-checks.json','head/out/neutral-summary.csv','head/out/neutral-contrasts.csv'])]
        if a.residuals:
            recalculations.append(('landmarks/analyze.py',['landmarks/out/'+k for k in ('stage-summary.md','stage-displacements.csv','neutral-controls.csv','same-id-repeats.csv','cross-wording.csv','patch-effects.csv','raw-vector-hashes.json','readback-parity.json')]))
        for program,outputs in recalculations:
            for out in outputs:(root/out).unlink()
            subprocess.run([sys.executable,'-B',program],cwd=root,check=True,stdout=subprocess.DEVNULL)
            for out in outputs:
                assert hashlib.sha256((root/out).read_bytes()).hexdigest()==manifest[out],out
        marks=json.loads((root/'landmarks/out/validation.json').read_text())
        assert marks['sham_exact']==marks['full_swap_exact']==marks['patch_directions']==6
        replay=json.loads((root/'replay/comparison.json').read_text())
        assert replay['free_responses']==174 and replay['forced_complete_path_scores']==216
        assert replay['closed_book_correct_pairs']==0 and replay['source_correct_replies']==12
        jobs=[json.loads(r) for r in (root/'control/stages.jsonl').read_text().splitlines()]
        assert all(a['ended']<=b['started'] for a,b in zip(jobs,jobs[1:]))
        print(f'Checked {len(manifest)} review entries. Reproduced head decomposition and counterfactual bounds.')
if __name__=='__main__':main()

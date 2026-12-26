"""Validate all completed phases and field coverage after the common lock is released."""
import argparse
import json
from pathlib import Path
from audit_runs import audit
from coverage import score

def run(root):
    report = audit(root/'runs')
    qual_coverage = {}
    for d in sorted((root/'runs').iterdir()):
        if not (d/'complete.json').is_file():
            continue
        cmd=json.loads((d/'command.json').read_text())['options']
        if cmd['mode']!='train':
            continue
        ids={json.loads(line)['id'] for line in (d/'answers.jsonl').read_text().splitlines()}
        qual_keys=root/'data/qual/baseline-keys.jsonl'
        available={json.loads(line)['id'] for line in qual_keys.read_text().splitlines()}
        if ids<=available:
            qual_coverage[d.name]=score(d,qual_keys,root/'runs/qual-source')
    return report,qual_coverage

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    report,coverage=run(a.root)
    for name,obj in [('native-verification',report),('qual-loss-coverage',coverage)]:
        (a.out/(name+'.json')).write_text(json.dumps(obj,indent=2)+'\n')
    print(f"Verified {len(report['checked_phases'])} phases and {report['checked_positions']} positions.")

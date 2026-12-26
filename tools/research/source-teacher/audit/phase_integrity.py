"""Prove calibration timing, treatment separation, single-job operation and frozen input membership."""
import hashlib,json
from pathlib import Path
r=Path(__file__).resolve().parent.parent
j=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
queue=sorted((j(p) for p in (r/'control/queue').glob('*.done.json')),key=lambda x:x['start'])
tau=j(r/'score/frozen-tau.json');rate=j(r/'score/frozen-rate.json')
start={job['phase']:job['start'] for job in queue}
assert len(queue)==8 and all(x['exit']==0 for x in queue)
assert all(a['end']<=b['start'] for a,b in zip(queue,queue[1:]))
assert tau['utc']<start['devswitch'] and rate['utc']<start['fresh']
snap=j(r/'audit/snapshot-pre-fresh.json')
assert snap['utc']<start['fresh'] and not any(s.startswith('fresh') or s.startswith('keyfresh') for s in snap['results_already_present'])
inputs={}
for phase in ['smoke','dev','keydev','devswitch','devrandom','fresh','keyfresh']:
    d=r/'model/results'/phase;cmd=j(d/'command.json');selected=cmd['inputs'];names=[]
    for raw,expected in selected.items():
        name=Path(raw).name;p=r/'data/inputs'/name
        assert sha(p)==expected;names.append(name)
    key=phase in ('keyfresh','keydev')
    assert all(n.endswith('-key.jsonl')==key for n in names)
    assert not any('next-evaluation' in n or 'sealed' in n or 'step25' in n for n in names)
    inputs[phase]=sorted(names)
assert start['keyfresh']>next(x['end'] for x in queue if x['phase']=='fresh')
assert j(r/'model/runtime.json')['checkpoint_sha256']=='667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
out={'all_jobs_exit_zero':True,'serial':True,'tau_before_devswitch':True,'random_p_before_fresh':True,'pre_fresh_seal_preceded_confirmation':True,'per_phase_inputs':inputs,'no_key_input_in_rollouts':True,'key_confirmation_after_mixed_confirmation':True,'checkpoint_verified':True}
(r/'audit/phase-integrity.json').write_text(json.dumps(out,indent=2)+'\n')

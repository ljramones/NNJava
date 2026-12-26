"""Verify the shared-prefix identity in native free and forced executions, without task labels."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
ROOT=Path(__file__).resolve().parents[1]
def rows(path):
    return [json.loads(line) for line in (ROOT/path).read_text().splitlines()]
def f32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    with (ROOT/'free/prompts.tsv').open() as f:
        assert len(f.readlines())==6
    # A given head, ID and emitted history must give precisely one native forward digest,
    # including when the history is observed from the other target's independent sessions.
    observed={}
    paired_by_prefix={}
    reused=0
    positions=rows('free/out/positions.jsonl')
    for row in positions:
        key=(row['side'],row['wording'],row['head'],tuple(row['target_prefix']))
        def record(k,values):
            before=observed.setdefault(k,values)
            assert before==values, ('base logits changed at same history',k)
        record(key,(row['base_sha256'],row['adapted_sha256']))
        if row['mode']!='ordinary':
            side=row['side']
            if row['mode']=='paired':
                side='a' if side=='b' else 'b'
                paired_by_prefix[key]=row
            assert row['target_prefix']==row['other_prefix'] and len(key[-1])==row['pos']
            other_key=(side,*key[1:])
            if other_key in observed:reused+=1
            record(other_key,(row['other_base_sha256'],row['other_adapted_sha256']))
    for row in positions:
        key=(row['side'],row['wording'],row['head'],tuple(row['target_prefix']))
        assert observed[key]==(row['base_sha256'],row['adapted_sha256'])
        if row['mode']=='paired':
            other=('b' if key[0]=='a' else 'a',*key[1:])
            if other in paired_by_prefix:
                peer=paired_by_prefix[other]
                assert peer['adapted_sha256']==row['other_adapted_sha256'] and peer['other_adapted_sha256']==row['adapted_sha256']
    forks=rows('fork/out/native.jsonl')
    first=(96447,5097,279)
    path_tokens={'clapper':(1206,3183,13,128009),'cradle':(1589,72455,13,128009)}
    expected={}
    for r in forks:
        _,side,wording=r['id'].split('-',2)
        idx=r['position']
        assert r['wanted']==path_tokens[r['branch']][idx]
        logit=r['own_logit'] if r['gain']==1 else f32(3*r['own_logit']-2*r['other_logit'])
        assert logit==r['logit']
        k=(side,wording,r['head'],r['gain'],first+path_tokens[r['branch']][:idx])
        value=(r['top'],r['runner'],r['top_logit'],r['runner_logit'],r['ties'])
        assert expected.setdefault(k,value)==value
    counted=Counter()
    for row in positions:
        gain=5 if row['mode']=='paired' else 1
        k=(row['side'],row['wording'],row['head'],gain,tuple(row['target_prefix']))
        if k in expected:
            assert expected[k]==(row['token'],row['runner'],f32(row['winner_logit']),f32(row['runner_logit']),row['ties_at_maximum']),k
            counted[row['mode']]+=1
    assert all(counted[k]>0 for k in ('paired','ordinary','same_id'))
    captured_inputs={}
    for st in ('fork','free'):
        ticket=json.loads((ROOT/f'control/{st}-ready.json').read_text())
        for name,digest in ticket['source_hashes'].items():
            if not name.endswith('.class'):
                assert sha(ROOT/name)==digest,name
        captured_inputs[st]=len(ticket['source_hashes'])
    result=dict(native_positions=len(positions),unique_head_wording_ID_prefixes=len(observed),
                conditional_positions_recomputed_from_both_ordinary_logits=len(forks),
                independent_forced_and_free_top2_logit_matches=dict(counted),
                reciprocal_paired_positions=sum(('a' if k[0]=='b' else 'b',*k[1:]) in paired_by_prefix for k in paired_by_prefix),
                frozen_stage_entries=captured_inputs)
    (ROOT/'audit/crosscheck.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()

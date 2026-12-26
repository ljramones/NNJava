"""Independent development-only comparison. No reserved-panel paths are read."""
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(t) for t in p.read_text().splitlines() if t.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def exact(text,answer):
    return re.fullmatch(r'[\s\W]*'+re.escape(answer)+r'[\s\W]*',text,re.I) is not None

def analyze(teach,fit,cold,case,answer):
    tmeta=read(fit/'complete.json');emeta=read(cold/'complete.json')
    assert tmeta['exit']==emeta['exit']==0 and tmeta['updates']==24
    assert sha(fit/'adapter.bin')==tmeta['adapter_sha256']==read(cold/'command.json')['input_adapter_sha256']
    assert read(fit/'model.json')['pid']!=read(cold/'model.json')['pid']
    def positions(f,name):return [x for x in rows(f/name) if x['id']==case]
    teacher_ids=[p['token'] for p in teach]
    assert teach[-1]['eog'] and not any(p['eog'] for p in teach[:-1])
    steps=positions(fit,'positions.jsonl')
    groups=defaultdict(list)
    for p in steps:groups[p['update_before'],p['rollout']].append(p)
    count=[dict(position=i,teacher_piece=p['piece'],teacher_eog=p['eog'],reached_teacher_prefix=0,
                emitted_teacher_token_on_teacher_prefix=0,source_top_matches_teacher_at_teacher_prefix=0) for i,p in enumerate(teach)]
    train_eog=sum(p['eog'] for p in steps)
    per_update=defaultdict(list)
    for (update,roll),p in sorted(groups.items()):
        assert all(row['pos']==j for j,row in enumerate(p))
        prev=[]
        for pos,row in enumerate(p):
            assert row['loss_position']==len(per_update[update])
            per_update[update].append(row)
            if pos<len(teach) and prev==teacher_ids[:pos]:
                c=count[pos];c['reached_teacher_prefix']+=1
                c['emitted_teacher_token_on_teacher_prefix']+=row['token']==teacher_ids[pos]
                c['source_top_matches_teacher_at_teacher_prefix']+=row['source_top']==teacher_ids[pos]
                assert row['source_logits_sha256']==teach[pos]['source_logits_sha256']
            prev.append(row['token'])
    assert set(per_update)==set(range(24))
    assert len(steps)==tmeta['totals']['loss_positions']
    ap=positions(fit,'inprocess-positions.jsonl');bp=positions(cold,'positions.jsonl')
    arow=positions(fit,'inprocess-answers.jsonl')[0];brow=positions(cold,'answers.jsonl')[0]
    assert arow['generated']==brow['generated']
    seq=lambda dat: [(p['token'],p['eog'],p['base_logits_sha256'],p['student_logits_sha256']) for p in dat]
    assert seq(ap)==seq(bp)
    for row in bp:assert len(row['base_logits_sha256'])==len(row['student_logits_sha256'])==64
    return dict(updates=tmeta['updates'],positions=len(steps),end_of_generation_emissions=train_eog,
                on_teacher_prefix_by_position=count,matched_source_full_logit_hashes_at_teacher_prefixes=sum(c['reached_teacher_prefix'] for c in count),
                final_update=[(p['pos'],p['piece'],p['kl']) for p in per_update[23]],
                in_process_answer=arow['generated'],cold_answer=brow['generated'],
                warm_lexical_pass=exact(arow['generated'],answer),cold_lexical_pass=exact(brow['generated'],answer),
                terminated_at_eog=bp[-1]['eog'] and brow['stop']=='eog',
                cold_emitted_sequence_matches_source=[r['token'] for r in bp]==teacher_ids,
                reload_base_and_adapter_hashes_match_positions=len(bp),adapter_sha256=sha(fit/'adapter.bin'),
                fresh_process=True,training=dict(wall_s_with_jvm_start=tmeta['elapsed_seconds'],
                    model_loop_s=tmeta['totals']['elapsed_ns']/1e9,peak_RSS=tmeta['peak_bytes']['maximum resident set size'],
                    peak_footprint=tmeta['peak_bytes']['peak memory footprint'],student_prefills=tmeta['totals']['student_prefills'],
                    source_prefills=tmeta['totals']['source_prefills'],student_decodes=tmeta['totals']['student_decode_calls'],
                    source_decodes=tmeta['totals']['source_decode_calls']),
                eval=dict(wall_s_with_jvm_start=emeta['elapsed_seconds'],model_loop_s=emeta['totals']['elapsed_ns']/1e9,
                    peak_RSS=emeta['peak_bytes']['maximum resident set size']))
def main(root,out):
    case=read(root/'control/development-gate.json')['canary'];answer=next(q['answer'] for q in rows(root/'data/dev/canary-keys.jsonl') if q['id']==case);d=root/'runs'
    teach=[r for r in rows(d/'dev-source/positions.jsonl') if r['id']==case]
    old=analyze(teach,d/'dev-train',d/'dev-reload',case,answer);new=analyze(teach,d/'diagnostic-full-dev-train',d/'diagnostic-full-dev-reload',case,answer)
    result=dict(case_id=case,source_answer=answer,original=old,diagnostic=new,
                local_training_extra_seconds=new['training']['wall_s_with_jvm_start']-old['training']['wall_s_with_jvm_start'],
                local_extra_training_loop_seconds=new['training']['model_loop_s']-old['training']['model_loop_s'],
                local_extra_teacher_positions=new['positions']-old['positions'],
                diagnostic_pass=bool(new['cold_lexical_pass'] and new['warm_lexical_pass'] and new['terminated_at_eog']),
                purpose='Post-stop diagnostic on the same repeated development example. The original preregistered gate remains failed and the reserved panel sealed.')
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('diagnostic_pass','local_training_extra_seconds','local_extra_teacher_positions')}))
if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

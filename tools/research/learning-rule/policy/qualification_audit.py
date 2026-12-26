"""Independent equal-work check and first divergent-token trace from the closed qualification runs."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json

def rows(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line]
def read(p):return json.loads(p.read_text())
def dig(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit_fit(root):
    runs=root/'runs';full=runs/'diag-coverage';early=runs/'diag-early'
    a,b=rows(full/'positions.jsonl'),rows(early/'positions.jsonl')
    ca,cb=read(full/'complete.json'),read(early/'complete.json')
    assert ca['updates']==cb['updates'] and len(a)==len(b)
    by_early=Counter();by_full=Counter();teachers={};at=[]
    for u,v in zip(a,b):
        for k in ('id','pos','epoch','update_before','rollout','token','source_top','source_logits_sha256','base_logits_sha256','teacher','eog'):
            assert u[k]==v[k],(k,u[k],v[k])
        assert u['loss_weight']==1
        assert u['teacher'] and u['token']==u['source_top']
        if u['epoch']==0: teachers[u['pos']]={'piece':u['piece'],'eog':u['eog'],'token':u['token']}
        by_early[u['pos']]+=v['loss_weight'];by_full[u['pos']]+=u['loss_weight']
        at.append((u['epoch'],u['pos']))
    assert sum(by_early.values())==sum(by_full.values())==len(a)
    n=len(teachers);half=(n+1)//2
    expected=[sum(1 for k in range(n) if k%half==i)*ca['updates'] for i in range(n)]
    assert [by_early[i] for i in range(n)]==expected
    matched=['positions','loss_positions','rollouts','teacher_selections','student_prefills','source_prefills','student_prefill_tokens','source_prefill_tokens',
            'student_decode_calls','source_decode_calls']
    for k in matched:assert ca['totals'][k]==cb['totals'][k],k
    assert dig(full/'start.bin')==dig(early/'start.bin')
    return dict(updates=ca['updates'],identical_initial_adapter_sha256=dig(full/'start.bin'),matched_frozen_prefix_comparisons=len(a),
                matched_work={k:ca['totals'][k] for k in matched},
                losses_by_position=[dict(pos=i,**teachers[i],full=by_full[i],early=by_early[i]) for i in sorted(teachers)],
                wall_seconds={'full':ca['elapsed_seconds'],'early':cb['elapsed_seconds']},
                max_RSS_bytes={'full':ca['peak_bytes']['maximum resident set size'],'early':cb['peak_bytes']['maximum resident set size']})
def grouping(phase):
    a=defaultdict(list)
    for p in rows(phase/'positions.jsonl'):a[p['id']].append(p)
    return a
def audit_cold(root,name):
    runs=root/'runs';d=runs/name
    a=grouping(d);reference=grouping(runs/'qual-source')
    from sys import path as imports
    imports.insert(0,str(root/'data'))
    from grade import analyze
    task='two' if name.endswith('two') else 'short'
    dat=root/'data/selected'/task;keys=rows(dat/'eval-keys.jsonl')
    preds=rows(d/'answers.jsonl')
    scored=analyze(keys,preds)
    trace=[]
    for r in scored['items']:
        i=r['id'];tokens=a[i]
        rec={k:r[k] for k in ('id','view','side','task','correct','fields_correct','field_values','gold','eog','generated')}
        if i in reference:
            source=reference[i];candidate=[q['token'] for q in tokens];target=[q['token'] for q in source]
            mismatch=next((j for j in range(min(len(candidate),len(target))) if candidate[j]!=target[j]),None)
            rec['first_source_token_difference']=None if mismatch is None else dict(position_zero_based=mismatch,student=tokens[mismatch]['piece'],teacher=source[mismatch]['piece'],student_eog=tokens[mismatch]['eog'],source_eog=source[mismatch]['eog'],prior_tokens_identical=mismatch)
            rec['teacher_ids']=target
        wrong=next((j for j,correct in enumerate(r['fields_correct']) if not correct),None)
        if wrong is not None:rec['first_incorrect_semantic_field']=dict(ordinal=wrong+1,expected=r['gold'][wrong],extracted=r['field_values'][wrong])
        trace.append(rec)
    return dict(complete_pairs=scored['complete_pairs'],total_pairs=scored['total_pairs'],cold_process_digest=read(d/'command.json')['input_adapter_sha256'],
        rows=trace)
def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--fit-only',action='store_true');a=p.parse_args()
    result={'equal_work_control':audit_fit(a.root)}
    if not a.fit_only:
        result['cold']={n:audit_cold(a.root,n) for n in ('qual-test-short','cold-coverage','cold-early','cold-short','qual-test-two','cold-two')}
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'matched_prefixes':result['equal_work_control']['matched_frozen_prefix_comparisons'],'cold':{s:(c['complete_pairs'],c['total_pairs']) for s,c in result.get('cold',{}).items()}}))
if __name__=='__main__':main()

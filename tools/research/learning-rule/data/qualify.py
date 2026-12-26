"""Compare frozen-semantic and token-level results after both fixed fits are closed."""
from pathlib import Path
import json
import argparse
import hashlib
from grade import analyze,rows,save
ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent/'runs'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def complete(path):assert json.loads((path/'complete.json').read_text())['exit']==0
def first_delta(a,b):
    for k in range(max(len(a),len(b))):
        x=a[k] if k<len(a) else None;y=b[k] if k<len(b) else None
        if x is None or y is None or x['token']!=y['token']:
            return dict(position_zero_based=k,source_token=x['token'] if x else None,learner_token=y['token'] if y else None,
                source_piece=x['piece'] if x else None,learner_piece=y['piece'] if y else None)
    return None
def view(res, id_):
    return next(v for v in res['items'] if v['id']==id_)
def swapped(res, id_):
    r=view(res,id_)
    return next(v for v in res['pairs'] if (v['document_pair'],v['task'],v['view'])==(r['document_pair'],r['task'],r['view']))
def classify(task,candidate):
    sel=json.loads((ROOT/'selected/selection.json').read_text())[task]['chosen']
    target=sel['target']; test_id=target.replace('-teach','-test')
    keys=rows(ROOT/'selected'/task/'eval-keys.jsonl')
    base=RUNS/('qual-test-'+task);cold=RUNS/('cold-'+candidate);source=RUNS/'qual-source'
    for d in (base,cold,source):complete(d)
    pb=analyze(keys,rows(base/'answers.jsonl'));pc=analyze(keys,rows(cold/'answers.jsonl'))
    ss=lambda d:[r for r in rows(d/'positions.jsonl') if r['id']==target]
    delta=first_delta(ss(source),ss(cold))
    if delta is not None:
        delta['interpretation']='First greedy token that differs on identical generated prefix, relative to source on the exact teaching question. A lexical mismatch need not be a factual error.'
    failures=[]
    for item in pc['items']:
        if item['correct'] or item['task']=='retention':continue
        key=next(k for k in keys if k['id']==item['id'])
        bad=next(f['role'] for f,passed in zip(key['fields'],item['fields_correct']) if not passed)
        teach_tokens=None
        if item['view']=='teach':
            rr=lambda d:[r for r in rows(d/'positions.jsonl') if r['id']==item['id']]
            teach_tokens=first_delta(rr(source),rr(cold))
        failures.append(dict(id=item['id'],task=item['task'],side=item['side'],view=item['view'],field=bad,
             correct_prior_fields=next(i for i,b in enumerate(item['fields_correct']) if not b),expected=item['gold'],actual=item['field_values'],
             response=item['generated'],first_teaching_token_different_from_source=teach_tokens))
    others=[r['id'] for r in pb['items'] if r['document_pair'] and r['side']!=sel['side']]
    losses=[r['id'] for r in pb['retention'] if r['correct'] and not view(pc,r['id'])['correct']]
    gains=[r['id'] for r in pb['retention'] if not r['correct'] and view(pc,r['id'])['correct']]
    pairs={k:{'parent':swapped(pb,i)['complete'],'learned':swapped(pc,i)['complete']} for k,i in [('teach',target),('test',test_id)]}
    gain=not view(pb,target)['correct'] and view(pc,target)['correct']
    return dict(candidate=candidate,task=task,target=target,base_answers_sha256=sha(base/'answers.jsonl'),cold_answers_sha256=sha(cold/'answers.jsonl'),
                target_gains_correct_factual_answer_on_teaching=gain,
                first_wrong_teaching_field=next((a['role'] for a,ok in zip(next(k['fields'] for k in keys if k['id']==target),view(pc,target)['fields_correct']) if not ok),None),
                first_wrong_paraphrase_field=next((a['role'] for a,ok in zip(next(k['fields'] for k in keys if k['id']==test_id),view(pc,test_id)['fields_correct']) if not ok),None),
                first_teaching_token_different_from_source=delta,failures=failures,
                target_selected_side=sel['side'],target_teach_parent=view(pb,target),target_teach_cold=view(pc,target),
                target_paraphrase_parent=view(pb,test_id),target_paraphrase_cold=view(pc,test_id),swapped_pair=pairs,
                neighbors=[dict(id=i,parent=view(pb,i),candidate=view(pc,i)) for i in others],
                neighbor_regressions=[i for i in others if view(pb,i)['correct'] and not view(pc,i)['correct']],
                unrelated_gained=gains,unrelated_lost=losses,full_semantic_results=dict(parent=pb,trained=pc),
                qualify_fixed=gain and pairs['test']['learned'])
def main(out):
    # Factual evaluation is sequestered until both production candidates have already been fit and saved.
    for d in ('fix-short','fix-two'):complete(RUNS/d)
    results={'short':classify('short','short'),'two':classify('two','two'),
             'diagnostic_full':classify('short','coverage'),'diagnostic_early':classify('short','early')}
    result=dict(arms=results,fixed_qualification_pass=results['short']['qualify_fixed'] and results['two']['qualify_fixed'],
                independent_unit='two versions per selected development document; diagnostic exercises one item', 
                per_held_out_paraphrase_arms_scored=len(results))
    save(out,result);print(json.dumps({k:dict(gain=v['target_gains_correct_factual_answer_on_teaching'],test=v['swapped_pair']['test'],failed_field=v['first_wrong_teaching_field']) for k,v in results.items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)

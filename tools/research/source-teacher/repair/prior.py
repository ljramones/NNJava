"""Recalculate the Step 25 development boundary and select a gold-blind parsing audit."""
import collections,hashlib,json,sys
from pathlib import Path
r=Path(__file__).resolve().parent
old=(r.parent/'reference/step25') if (r.parent/'reference/step25').is_dir() else Path('/private/tmp/nnjava-step25-v2')
sys.path.insert(0,str(old/'data'))
from rubric import extract_answer, COLOR_WORDS
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def save(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
truth={x['id']:x for x in lines(old/'data/train.jsonl')}
def aggregate(truth,arms):
    result={}
    for part in ['support','test','all']:
        rows=[v for v in truth.values() if part=='all' or v['partition']==part]
        grouped=collections.defaultdict(list)
        for row in rows:grouped[(row['problem'],row['pair_id'])].append(row['id'])
        n=collections.Counter();per={}
        for arm,pred in arms.items():
            c=collections.Counter();cases=collections.Counter()
            for (prob,p),ids in grouped.items():
                assert len(ids)==2
                successes=[]
                for i in ids:
                    o=pred[i];t=truth[i];parser=extract_answer(o['generated']);correct=parser==t['answer'];assert correct==o['correct']
                    c['items']+=1;c['right']+=correct;c['wrong_assertion']+=parser is not None and not correct;c['no_rubric_assertion']+=parser is None
                    c['choice_correct']+=o['choice_correct'];c['choice_correct_gen_wrong']+=o['choice_correct'] and not correct;c['gen_right_choice_wrong']+=correct and not o['choice_correct']
                    successes.append(correct)
                cases[prob]+=all(successes);c['pairs']+=1;c['pair_correct']+=all(successes)
            per[arm]=dict(cases);n[arm]=c['pair_correct'];result[part+'/'+arm]=dict(c)
        result[part+'/summary']=dict(problems=len(grouped)//(4 if part=='all' else 2),best_fixed=[a for a in n if n[a]==max(n.values())],best_fixed_pairs=max(n.values()),hindsight_pairs=sum(max(per[a][pr] for a in per) for pr in next(iter(per.values()))),pairs=len(grouped))
    return result
arms={f'q4_d{d}':{q['id']:q for q in lines(old/f'model/results/train/q4_d{d}.jsonl')} for d in (2,4,8)}
pilot=read(old/'policy/results/pilot-comparisons.json')
by_rule=collections.defaultdict(dict)
for q in pilot['outer']:by_rule[q['rule']][q['problem']]=q['quality']
assert by_rule['r0'].keys()==by_rule['r2'].keys()
report=dict(training=aggregate(truth,arms),held_out_development_by_rule=by_rule,paired_rule_wins=sum(by_rule['r0'][p]>v for p,v in by_rule['r2'].items()),paired_balanced_wins=sum(v>by_rule['r0'][p] for p,v in by_rule['r2'].items()),n=len(by_rule['r2']))
save(r/'prior-development.json',report)
texts={q['generated'] for a in arms.values() for q in a.values() if extract_answer(q['generated']) is None}
def rank(t):return hashlib.sha256(('step26-blind-parse-v1'+t).encode()).hexdigest()
sample=[]
for mentions in [False,True]:
    candidates=sorted([x for x in texts if bool(COLOR_WORDS.search(x))==mentions],key=rank)
    sample+=candidates[:8]
save(r/'blinded-parse-sample.json',[dict(id=rank(x)[:12],continuation=x) for x in sorted(sample,key=rank)])
if __name__=='__main__':print(json.dumps(report['training']['test/summary']));print((r/'blinded-parse-sample.json').read_text())

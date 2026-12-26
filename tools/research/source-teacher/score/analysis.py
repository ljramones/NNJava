"""Blind-score all generated answers and compare frozen information and switching policies by document."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev, median
import argparse
import hashlib
import itertools
import json
import math
import random
import sys
import struct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'data'))
SEEDS=(26001,26002,26003,26004)
RANDOM_ARMS=[f'random{i}' for i in range(4)]

def records(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x]

def read(p):
    return json.loads(p.read_text())

def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def lines(p,rs):
    p.write_text(''.join(json.dumps(x,allow_nan=False,sort_keys=True)+'\n' for x in rs))

def percentile(x,p):
    v=sorted(x)
    at=(len(v)-1)*p; lo=int(at);hi=math.ceil(at)
    return v[lo]*(hi-at)+v[hi]*(at-lo) if hi!=lo else v[lo]

def effect(deltas,families):
    docs=sorted(deltas)
    vals=[deltas[k] for k in docs]; n=len(vals)
    if not n: raise ValueError('No documents')
    total=sum(vals)
    if n>18:raise ValueError('Pilot expects at most 18 paired documents for exact inference')
    permuted=[sum(bit*x for bit,x in zip(signs,vals)) for signs in itertools.product([-1,1], repeat=n)]
    p=sum(abs(x)>=abs(total)-1e-12 for x in permuted)/len(permuted)
    rng=random.Random(260026)
    draws=[sum(rng.choices(vals,k=n))/n for _ in range(20000)]
    by={f:mean(deltas[k] for k in docs if families[k]==f) for f in sorted(set(families.values()))}
    leaveout={f:mean(deltas[k] for k in docs if families[k]!=f) for f in by if len(by)>1}
    return dict(n_documents=n,mean=total/n,paired_document_bootstrap_95=[percentile(draws,.025),percentile(draws,.975)],
                two_sided_exact_p=p,positive_docs=sum(x>0 for x in vals),negative_docs=sum(x<0 for x in vals),tied_docs=sum(x==0 for x in vals),
                doc_effects=deltas,sd=stdev(vals) if n>1 else 0,family_effects=by,leave_one_family_out=leaveout)

def transition(base,x):
    return 'rescued' if x and not base else 'regressed' if base and not x else 'both_correct' if x else 'both_failed'
def uniform(seed,idx,pos):
    v=int.from_bytes(hashlib.sha256(f'step26|{seed}|{idx}|{pos}'.encode()).digest()[:8], 'big')>>11
    return v/2**53

def check_trajectory(key,ans,pos,tau,rho):
    arm=key[0];idx=key[1]
    seq=ans['emitted_ids']
    if len(seq)!=ans['position_count'] or len(seq)!=len(pos):raise ValueError(f'Incorrect position count {key}')
    use=0
    for i,(row,tid) in enumerate(zip(pos,seq)):
        if row['pos']!=i or row['token']!=tid:raise ValueError(f'Position mismatch {key} {i}')
        def prefix_hash(items):
            return hashlib.sha256(b''.join(struct.pack('>i',x) for x in items)).hexdigest()
        assert row['prefix_sha256']==prefix_hash(seq[:i]) and row['after_prefix_sha256']==prefix_hash(seq[:i+1])
        assert bool(row['eog'])==(tid in (128001,128008,128009))
        assert bool(row['stop'])==(i==len(seq)-1)
        if i<len(seq)-1:assert not row['eog']
        if 'chosen_prob' in row:
            assert 0<=row['chosen_prob']<=1 and row['chosen_prob']==(row['source_p'] if row['teacher'] else row['student_p'])
        if arm in RANDOM_ARMS:
            assert row['random_uniform']==uniform(SEEDS[RANDOM_ARMS.index(arm)],idx,i)
        teacher=bool(row['teacher'])
        if arm=='firstonly':assert teacher == (i==0)
        if arm=='jsd': assert teacher==(row['jsd']>=tau),(key,i)
        if arm in RANDOM_ARMS: assert teacher==(uniform(SEEDS[RANDOM_ARMS.index(arm)],idx,i)<rho),(key,i)
        assertion=row.get('source_top') if teacher else row.get('student_top')
        if assertion is not None and assertion>=0:
            assert assertion==tid,(key,i,assertion,tid)
        if arm in ('jsd','firstonly') or arm in RANDOM_ARMS:
            assert row['source_top'] is not None and row['student_top'] is not None
            assert row['jsd'] is not None and -1e-10<=row['jsd']<=math.log(2)+1e-8
        use+=teacher
    assert use==ans['teacher_calls_selected'],key

def blind_outputs(split,paths,tau,rho):
    from rubric import extract_answer
    scored={}; timelines={};consistency=defaultdict(list)
    for dirname in paths:
        stage=ROOT/'model/results'/dirname
        apos=defaultdict(list)
        for r in records(stage/'positions.jsonl'):apos[(r['arm'],r['id'])].append(r)
        for row in records(stage/'answers.jsonl'):
            key=(row['arm'],row['id'])
            if key in scored: raise ValueError(f'Duplicate output {key}')
            steps=apos.pop(key)
            check_trajectory(key,row,steps,tau,rho)
            extracted=extract_answer(row['generated'])
            scored[key]={'assertion':extracted,**row}
            timelines[key]=steps
            emitted=[]
            for a in steps:
                if row['arm'] in ('student','source','jsd','firstonly',*RANDOM_ARMS):
                    consistency[row['id'],tuple(emitted)].append(a)
                emitted.append(a['token'])
        if apos:raise ValueError('Extra positions without generation')
    max_jsd_diff=0;arg_mismatch=Counter();logit_mismatch=Counter();multiple=0;common_jsd=0;hash_mismatch=0
    for _,g in consistency.items():
        if len(g)<2:continue
        multiple+=1
        if len({t['prefix_sha256'] for t in g})>1:hash_mismatch+=1
        for col in ['student_top','source_top']:
            seen={t.get(col) for t in g if t.get(col) is not None and t[col]>=0}
            arg_mismatch[col]+=int(len(seen)>1)
        for col in ['student_logits_sha256','source_logits_sha256']:
            hashes={t[col] for t in g if t.get(col) is not None}
            logit_mismatch[col]+=int(len(hashes)>1)
        vals=[t['jsd'] for t in g if t.get('jsd') is not None]
        if len(vals)>1:
            common_jsd+=1;max_jsd_diff=max(max_jsd_diff,max(vals)-min(vals))
    audit=dict(prefixes_compared=multiple,shared_output_prefix_hash_mismatches=hash_mismatch,student_source_top_id_disagreements=dict(arg_mismatch),
               multiarm_jsd_positions=common_jsd,maximum_jsd_difference_at_same_prefix=max_jsd_diff,full_vocab_logit_mismatches=dict(logit_mismatch))
    return scored,timelines,audit

def summ_cost(results):
    sums=Counter(); walls=[]; stops=Counter(); nested=Counter()
    for r in results:
        walls.append(r['elapsed_ns']);stops[r['stop']]+=1
        sums.update(dict(positions=r['position_count'],selected=r['teacher_calls_selected']))
        for k,v in r.get('work',{}).items():
            if isinstance(v,(int,float)):nested[k]+=v
    return dict(requests=len(walls),request_wall_seconds=sum(walls)*1e-9,median_request_ms=median(walls)/1e6,
                p95_request_ms=percentile(walls,.95)/1e6,output_positions=sums['positions'],teacher_selected=sums['selected'],
                selections_per_request=sums['selected']/len(walls),teacher_rate=sums['selected']/sums['positions'],work=dict(nested),stops=dict(stops))

def switch_info(rowgroups):
    out={}
    for category in ('all','initial','after_initial','emitted_nonterminal','nonterminal_after_initial','different_top_tokens','same_top_token','terminal'):
        obs=[]
        for steps in rowgroups:
            for r in steps:
                s=r.get('student_top');t=r.get('source_top')
                valid=s is not None and t is not None and min(s,t)>=0
                if (category=='initial' and r['pos']!=0 or category=='after_initial' and r['pos']==0 or category=='emitted_nonterminal' and r['eog']
                    or category=='nonterminal_after_initial' and (r['eog'] or not r['pos']) or category=='terminal' and not r['eog']
                    or category=='different_top_tokens' and not(valid and s!=t) or category=='same_top_token' and not(valid and s==t)):continue
                obs.append(r)
        sel=sum(int(bool(r['teacher'])) for r in obs)
        out[category]=dict(positions=len(obs),teacher_selections=sel,rate=sel/len(obs) if obs else None)
    return out

def analyze(split,tau,rho,paths):
    scored,time,audit=blind_outputs(split,paths,tau,rho)
    gold={r['id']:r for r in records(ROOT/'data/evaluator'/(split+'.jsonl'))}
    arms=sorted({k[0] for k in scored})
    for a in arms:
        assert {id for arm,id in scored if arm==a}==set(gold),a
    assert {'student','source','key','jsd',*RANDOM_ARMS}<=set(arms)
    pos_arm={arm:[time[arm,i] for i in gold] for arm in arms}
    costs={a:summ_cost([scored[a,i] for i in gold]) for a in arms}
    switches={a:switch_info(pos_arm[a]) for a in ('jsd','firstonly',*RANDOM_ARMS)}
    truth={}
    for idx,row in gold.items():
        d,side,kind=row['pair'],row['side'],row['task']
        k=(d,side,kind)
        assert k not in truth
        truth[k]=idx
    docs=sorted({r['pair'] for r in gold.values()})
    families={d:next(r['family'] for r in gold.values() if r['pair']==d) for d in docs}
    group=lambda d,t:[truth[d,s,t] for s in ('a','b')]
    item={a:{i:scored[a,i]['assertion']==gold[i]['answer'] for i in gold} for a in arms}
    question={a:{(d,t):all(item[a][i] for i in group(d,t)) for d in docs for t in ('direct','two_hop')} for a in arms}
    q={a:{d:mean([question[a][d,'direct'],question[a][d,'two_hop']]) for d in docs} for a in arms}
    q['pooled_random']={d:mean(q[a][d] for a in RANDOM_ARMS) for d in docs}
    metrics={}; docs_ledger=[]; items_ledger=[]
    for a in arms:
        count=sum(item[a].values());pairs=sum(question[a].values())
        metrics[a]=dict(items=len(gold),correct_answers=count,pairs=len(docs)*2,complete_pairs=pairs,
            one_sided_pairs=sum(sum(item[a][i] for i in group(d,t))==1 for d,t in question[a]),
            by_task={t:dict(correct=sum(item[a][i] for i,r in gold.items() if r['task']==t),
            total_items=sum(r['task']==t for r in gold.values()),complete=sum(v for (d,k),v in question[a].items() if k==t),pairs=len(docs)) for t in ('direct','two_hop')},
            wrong_assertions=sum(not item[a][i] and scored[a,i]['assertion'] is not None for i in gold),
            no_assertion=sum(scored[a,i]['assertion'] is None for i in gold),
            item_transitions_vs_student=dict(Counter(transition(item['student'][i],c) for i,c in item[a].items())),
            pair_transitions_vs_student=dict(Counter(transition(question['student'][i],c) for i,c in question[a].items())))
        for d,t in question[a]:
            ids=group(d,t)
            docs_ledger.append(dict(split=split,arm=a,document=d,family=families[d],question_type=t,
                both_correct=question[a][d,t],vs_student=transition(question['student'][d,t],question[a][d,t]),
                vs_random0=transition(question['random0'][d,t],question[a][d,t]),side_outcomes=[item[a][i] for i in ids],case_ids=ids))
        for i,r in gold.items():
            parsed=scored[a,i]['assertion']; answer=scored[a,i];p=time[a,i][0]
            items_ledger.append(dict(split=split,id=i,arm=a,family=r['family'],document=r['pair'],side=r['side'],task=r['task'],
                              gold=r['answer'],generated=answer['generated'],assertion=parsed,correct=item[a][i],
                              source_support=r['support'],outcome=transition(item['student'][i],item[a][i]),
                              initial_emitted_probability=p.get('chosen_prob'),positions=answer['position_count']))
    comps={}
    for a,b in [('source','student'),('key','student'),('jsd','student'),('jsd','source'),('jsd','firstonly'),('firstonly','random0'),('jsd','pooled_random')]+[('jsd',a) for a in RANDOM_ARMS]+([('irrelevant','student'),('source','irrelevant')] if 'irrelevant' in arms else []):
        comps[a+'-vs-'+b]=effect({d:q[a][d]-q[b][d] for d in docs},families)
    avg=sum(costs[a]['teacher_selected'] for a in RANDOM_ARMS)/sum(costs[a]['output_positions'] for a in RANDOM_ARMS)
    rates=dict(jsd=costs['jsd']['teacher_rate'],random0=costs['random0']['teacher_rate'],pooled_random=avg,
               signed_rate_gap_jsd_minus_random0=costs['jsd']['teacher_rate']-costs['random0']['teacher_rate'],
               signed_rate_gap_jsd_minus_pooled=costs['jsd']['teacher_rate']-avg)
    lines(HERE/(split+'-document-transitions.jsonl'),docs_ledger)
    lines(HERE/(split+'-item-outcomes.jsonl'),items_ledger)
    empty_prefix=[]
    for idx,r in gold.items():
        st=time['jsd',idx][0]
        empty_prefix.append(dict(id=idx,family=r['family'],document=r['pair'],task=r['task'],
            jsd=st['jsd'],teacher_used=st['teacher'],different_greedy_choice=st['source_top']!=st['student_top'],
            whole_answer_source_vs_student=transition(item['student'][idx],item['source'][idx]),
            actual_mixed_correct=item['jsd'][idx]))
    lines(HERE/(split+'-first-position.jsonl'),empty_prefix)
    first_position={}
    for flag in (False,True):
        sl=[d for d in empty_prefix if d['teacher_used']==flag]
        first_position[str(flag)]=dict(requests=len(sl),different_greedy_choices=sum(d['different_greedy_choice'] for d in sl),
          source_vs_student_rollout_rescue_labels=dict(Counter(d['whole_answer_source_vs_student'] for d in sl)))
    selected=[]
    for task in ('direct','two_hop'):
        first=min((r for r in items_ledger if r['arm']=='source' and r['task']==task),key=lambda x:(x['document'],x['side']))
        selected.append(('first lexicographic source case, '+task,first['id']))
    for tag,test in [('first incorrect source assertion',lambda x:x['arm']=='source' and not x['correct']),
                     ('first JSD rescue relative to random0',lambda x:x['arm']=='jsd' and x['correct'] and not item['random0'][x['id']])]:
        matches=sorted((r for r in items_ledger if test(r)),key=lambda x:x['id'])
        if matches:selected.append((tag,matches[0]['id']))
    examples=[dict(selection=tag,id=i,question=gold[i]['question'],document=gold[i]['document'],
               supporting_sentences=gold[i]['support'],gold=gold[i]['answer'],responses={a:dict(answer_text=scored[a,i]['generated'],blind_assertion=scored[a,i]['assertion'],correct=item[a][i]) for a in arms}) for tag,i in selected]
    write(HERE/(split+'-examples.json'),examples)
    phase_costs={s:read(ROOT/'model/results'/s/'complete.json') for s in paths}
    return dict(phase_costs=phase_costs,first_position_descriptive=first_position,split=split,n_independent_documents=len(docs),question_pairs_per_doc=2,metrics=metrics,work=costs,
                interventions=switches,rates=rates,paired_document_comparisons=comps,prefix_audit=audit)

def decide(dev,fresh,tau,rho):
    c=fresh['paired_document_comparisons']; ds=dev['paired_document_comparisons']['source-vs-student']
    def robust(x):
        return x['mean']>0 and x['paired_document_bootstrap_95'][0]>0 and x['two_sided_exact_p']<=.05 and sum(v>0 for v in x['family_effects'].values())>=2
    source_pass=robust(c['source-vs-student']) and ds['mean']>0
    js=c['jsd-vs-random0'];jp=c['jsd-vs-pooled_random'];rates=fresh['rates']
    nondegenerate=not tau['degenerate'] and not rho['degenerate'] and 0<rates['jsd']<1
    rands={}
    for key,x,r in [('random0',js,rates['random0']),('pooled_random',jp,rates['pooled_random'])]:
        rate_delta=rates['jsd']-r
        rands[key]=dict(comparable_teacher_use=abs(rate_delta)<=.10,quality_superior=robust(x),
                  quality_comparable=x['mean']>=0 and x['paired_document_bootstrap_95'][0]>=-.1,
                  materially_fewer_selections=rate_delta<=-.1)
    passes=[v['comparable_teacher_use'] and v['quality_superior'] or v['quality_comparable'] and v['materially_fewer_selections'] for v in rands.values()]
    ok=source_pass and nondegenerate and all(passes)
    def sample(sd):return math.ceil(((1.95996398454+.84162123357)*sd/.15)**2)
    return dict(recommend_distillation_training=ok,source_grounding_gate=source_pass,
       switching_gate=nondegenerate and all(passes),nondegenerate=nondegenerate,switch_control_gates=rands,
       interpretation='Advance to a separately designed training experiment.' if ok else ('Source-conditioned answering qualified; this operating point did not qualify training.' if source_pass else 'Fresh source evidence or switching failed to qualify a training run.'),
       repeat_plan=dict(unit='new independent document pair',target_difference=.15,observed_document_sd=js['sd'],minimum_design_documents=32,minimum_families=8,
              approximate_documents_using_pilot_sd=max(32,sample(js['sd'])),sensitivity_sd=.50,approximate_documents_at_sensitivity=max(32,sample(.50)),
              note='Nominal normal approximation at 80% power and two-sided 5%; inflate at design time for within-family similarity and unequal intervention rates.'),
       isolated_answer_key_advantage=robust(c['key-vs-student']))

def main():
    p=argparse.ArgumentParser();p.add_argument('split',choices=('dev','fresh','both'));args=p.parse_args()
    tau=read(HERE/'frozen-tau.json');rate=read(HERE/'frozen-rate.json')
    for split,phases in [('dev',['dev','keydev','devswitch','devrandom']),('fresh',['fresh','keyfresh'])]:
        if args.split not in (split,'both'):continue
        out=analyze(split,tau['threshold'],rate['rate'],phases);write(HERE/(split+'-analysis.json'),out)
        print(split,{k:(v['correct_answers'],v['complete_pairs']) for k,v in out['metrics'].items()},out['rates'])
    if args.split in ('fresh','both'):
        verdict=decide(read(HERE/'dev-analysis.json'),read(HERE/'fresh-analysis.json'),tau,rate)
        write(HERE/'decision.json',verdict);print('SSD training recommendation:',verdict['recommend_distillation_training'])
if __name__=='__main__':main()

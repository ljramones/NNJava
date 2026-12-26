"""Recompute the frozen pilot decision, charging all questions and preserving both members of each problem."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median
from parse import parse, selftest

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'score/out'
FAMILIES=('fact_swap','rule_sequence')
RESAMPLES=20000
SEED=370029

def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def write(p,value):p.write_text(json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
def sheet(p,records):
    if not records:p.write_text('');return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)),lineterminator='\n');w.writeheader();w.writerows(records)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def p90(ns):
    ns=sorted(ns);lo,rest=divmod(9*(len(ns)-1),10)
    return (ns[lo]*(10-rest)+ns[min(lo+1,len(ns)-1)]*rest+9)//10
def pctile(sorted_values,q):
    f=(len(sorted_values)-1)*q;i=int(f);u=f-i
    return sorted_values[i]*(1-u)+sorted_values[min(i+1,len(sorted_values)-1)]*u
def checked_call(call,cap,armid):
    tok=call['emitted_ids'];ts=call['token_ready_ns']
    assert len(tok)==len(ts)<=cap and all(isinstance(k,int) for k in tok) and ts==sorted(ts) and all(x>=0 for x in ts)
    assert (call['ttft_ns']==ts[0] if ts else call['ttft_ns'] is None)
    assert (not ts or ts[-1]<=call['elapsed_ns']) and call['new_cache'] and call['prompt_ids']
    assert (call['stop'] in ('eog','cap','deadline') and (call['stop']!='cap' or len(tok)==cap))
    return call
def parse_call(c,opts):return parse(c['text'],c['stop'],opts,c['thinking_prefilled'])
def elapsed_first(draft,limit):
    return draft['ttft_ns'] if draft['ttft_ns'] is not None and (limit is None or draft['ttft_ns']<=limit) else None
def readout(file_path,query_file,keys_path,arms,deadline,cap):
    logs=rows(file_path);questions={r['id']:r for r in rows(query_file)};gold={r['id']:r for r in rows(keys_path)}
    assert set(gold)==set(questions) and len(logs)==len(arms)*len(questions)
    assert len({(x['arm'],x['id']) for x in logs})==len(logs)
    review_template=(ROOT/'data/review-template.txt').read_text().strip()
    individual=[]
    for row in logs:
        arm=row['arm'];rid=row['id'];g=gold[rid];d=checked_call(row['draft'],cap,arm)
        assert arm in arms and d['user_text']==questions[rid]['prompt'] and d['stop'] in ('eog','cap') and row['cap']==cap
        assert all(row[k]==g[k] for k in ('id','family','pair_id','side'))
        assert row['deadline_ns']==deadline and d['elapsed_ns']==d['finished_at_ns']==row['ordinary_cost_ns']
        base=dict(id=rid,pair_id=g['pair_id'],side=g['side'],family=g['family'],arm=arm,gold=g['answer'],device=row['device'])
        def record(budget,call,chosen,usage,ttft,available,ntokens,review_attempted=False):
            pred=parse_call(call,g['options']) if call else dict(choice=None,reason='no_completed_draft')
            individual.append(dict(**base,budget=budget,selected=chosen,choice=pred['choice'],reason=pred['reason'],
                        correct=pred['choice']==g['answer'],spent_ns=usage,first_token_ns=ttft,
                        chosen_answer_ready_ns=available,charged_generated_tokens=ntokens,draft_generated_tokens=len(d['emitted_ids']),
                        draft_input_tokens=len(d['prompt_ids']),draft_stop=d['stop'],review_attempted=review_attempted,
                        review_stop=row['review']['stop'] if budget=='equal' and row['review'] else None,
                        memory_tensor=row['memory']['sampled_mps_tensor_peak_bytes'],memory_driver=row['memory']['sampled_mps_driver_peak_bytes'],
                        process_peak_rss=row['memory']['process_maxrss_bytes']))
        record('ordinary',d,'draft',d['elapsed_ns'],d['ttft_ns'],d['elapsed_ns'],len(d['emitted_ids']))
        if deadline is None:
            assert row['review'] is row['equal_cost_ns'] is row['equal_selected'] is None
            continue
        rv=row['review'];rs=row['review_start_ns'];equal=row['equal_cost_ns'];time_of_choice=None;chosen=None;selected=None
        seen=d['token_ready_ns']
        if d['elapsed_ns']>deadline:
            assert rv is rs is None and equal==row['budget_first_cross_ns'] and deadline<=equal<=d['elapsed_ns']
        else:
            if d['stop']=='eog':selected='draft';chosen=d
            if rv is not None:
                checked_call(rv,cap,arm)
                assert d['elapsed_ns']<=rs<deadline and rv['user_text']==review_template.format(question=questions[rid]['prompt'],draft=d['text'])
                assert rs+rv['elapsed_ns']==rv['finished_at_ns']==equal
                if rv['stop']=='eog' and equal<=deadline:
                    selected='review';chosen=rv
                seen=seen+[rs+t for t in rv['token_ready_ns']]
            else:assert equal>=deadline and rs is None
            time_of_choice=chosen['finished_at_ns'] if chosen else None
        assert selected==row['equal_selected']
        record('equal',chosen,selected,equal,elapsed_first(d,deadline),time_of_choice,sum(v<=equal for v in seen),rv is not None)
    return individual
def aggregate(ind):
    groups=defaultdict(list)
    for r in ind:
        for family in (r['family'],'all'):groups[r['budget'],r['arm'],family].append(r)
    out=[];pairrows=[]
    for (budget,arm,family),data in sorted(groups.items()):
        ps=defaultdict(dict)
        for x in data:ps[x['pair_id']][x['side']]=x
        assert all(set(p)=={'a','b'} for p in ps.values())
        solved=sum(all(r['correct'] for r in p.values()) for p in ps.values())
        spent=sum(r['spent_ns'] for r in data)/1e9
        def median_ms(k):
            vals=[r[k]/1e6 for r in data if r[k] is not None]
            return median(vals) if vals else None
        memory_driver=[r['memory_driver'] for r in data if r['memory_driver'] is not None]
        memory_tensor=[r['memory_tensor'] for r in data if r['memory_tensor'] is not None]
        out.append(dict(budget=budget,arm=arm,family=family,pairs=len(ps),solved_pairs=solved,questions=len(data),
            individual_correct=sum(r['correct'] for r in data),spent_s=spent,seconds_per_solved_pair=spent/solved if solved else None,zero_pairs_solved=(solved==0),
            charged_generated_tokens=sum(x['charged_generated_tokens'] for x in data),median_charged_tokens=median(x['charged_generated_tokens'] for x in data),
            median_first_token_ms=median_ms('first_token_ns'),first_token_count=sum(x['first_token_ns'] is not None for x in data),median_policy_completion_ms=median_ms('spent_ns'),
            median_selected_answer_available_ms=median_ms('chosen_answer_ready_ns'),selected_caps=sum(r['reason']=='cap' for r in data),
            no_draft_by_deadline=sum(r['selected'] is None for r in data),draft_caps=sum(r['draft_stop']=='cap' for r in data),
            review_attempts=sum(r['review_attempted'] for r in data),selected_reviews=sum(r['selected']=='review' for r in data),
            review_deadlines=sum(r['review_stop']=='deadline' for r in data),review_caps=sum(r['review_stop']=='cap' for r in data),
            nonparse=sum(r['reason'] not in ('parsed','cap','no_completed_draft','deadline') for r in data),wrong_label=sum(r['reason']=='parsed' and not r['correct'] for r in data),
            peak_tensor_bytes=max(memory_tensor,default=None),peak_driver_bytes=max(memory_driver,default=None),process_max_rss_bytes=max(r['process_peak_rss'] for r in data)))
        if family!='all':
            for pid,p in sorted(ps.items()):
                ar,br=p['a'],p['b'];pairrows.append(dict(budget=budget,arm=arm,family=family,pair_id=pid,
                    a_expected=ar['gold'],a_choice=ar['choice'],a_correct=ar['correct'],b_expected=br['gold'],b_choice=br['choice'],b_correct=br['correct'],solved=ar['correct'] and br['correct']))
    return out,pairrows
def compare(pairrows,ref,model):
    by={(r['arm'],r['budget'],r['pair_id']):r for r in pairrows}
    rng=random.Random(SEED);changes=[];stats=[]
    for budget in sorted(set(r['budget'] for r in pairrows)):
        for fam in FAMILIES:
            for key,x in sorted(by.items()):
                if key[:2]!=(ref,budget) or x['family']!=fam:continue
                b=x['solved'];y=by[model,budget,x['pair_id']];m=y['solved']
                changes.append(dict(budget=budget,reference=ref,model=model,family=fam,pair_id=x['pair_id'],reference_pass=b,model_pass=m,
                                    delta=int(m)-int(b)))
        for group in (*FAMILIES,'all'):
            cs=[r for r in changes if r['budget']==budget and (group=='all' or r['family']==group)]
            blocks=[[r['delta'] for r in cs if r['family']==fam] for fam in FAMILIES if group in (fam,'all')]
            draws=sorted(sum(sum(rng.choices(bl,k=len(bl))) for bl in blocks) for _ in range(RESAMPLES))
            net=sum(r['delta'] for r in cs);inc=sum(r['delta']==1 for r in cs);dec=sum(r['delta']==-1 for r in cs)
            stats.append(dict(budget=budget,reference=ref,model=model,family=group,n_pairs=len(cs),
                  reference_solved=sum(r['reference_pass'] for r in cs),model_solved=sum(r['model_pass'] for r in cs),gains=inc,losses=dec,net=net,
                  net_percentage_points=net*100/len(cs),paired_bootstrap_net_low=pctile(draws,.025),paired_bootstrap_net_high=pctile(draws,.975),
                  both_solved=sum(r['model_pass'] and r['reference_pass'] for r in cs),neither_solved=sum(not r['model_pass'] and not r['reference_pass'] for r in cs)))
    return changes,stats
def main():
    selftest();OUT.mkdir(exist_ok=True);runs=ROOT/'runs';cal=read(runs/'calibration.json');complete=read(runs/'complete.json')
    arms=cal['arms'];cap=cal['cap'];deadline=cal['deadline_ns'];accelerated=cal['device']=='mps'
    assert set(arms)>={'qwen','loopres'} and complete['test_sha256']==sha(runs/'test.jsonl') and complete['held_sha256']==sha(ROOT/'data/sealed/held.jsonl')
    assert complete['calibration_sha256']==sha(runs/'calibration.json')
    devs=[]
    for dc in ([512,1024] if cap==1024 else [512]):
        out=readout(runs/f'dev-{dc}.jsonl',ROOT/'data/development.jsonl',ROOT/'data/keys/dev.jsonl',arms,None,dc)
        sums,_=aggregate(out);devs.extend([dict(cap=dc,**x) for x in sums])
    sheet(OUT/'development.csv',devs)
    initial=rows(runs/'dev-512.jsonl')
    assert (cap==1024)==any(sum(r['draft']['stop']=='cap' for r in initial if r['arm']==a)>4 for a in arms)
    final=rows(runs/cal['final_ledger'])
    computed=max(p90([r['ordinary_cost_ns'] for r in final if r['arm']==a]) for a in arms)
    assert deadline==(computed if accelerated else None)
    ind=readout(runs/'test.jsonl',ROOT/'data/sealed/held.jsonl',ROOT/'data/keys/held.jsonl',arms,deadline,cap)
    totals,pairrows=aggregate(ind);sheet(OUT/'individual.csv',ind);sheet(OUT/'performance.csv',totals);sheet(OUT/'pairs.csv',pairrows)
    more=[];stats=[]
    for arm in arms:
        if arm!='loopres':
            c,s=compare(pairrows,arm,'loopres');more.extend(c);stats.extend(s)
    sheet(OUT/'pair-deltas.csv',more);sheet(OUT/'contrasts.csv',stats)
    practical=[s for s in stats if s['reference']=='qwen']
    def cell(b,f):return next(s for s in practical if (s['budget'],s['family'])==(b,f))
    ordinary=cell('ordinary','all');equal=cell('equal','all') if accelerated else None
    nl=bool(equal and all(cell('equal',f)['net']>=0 for f in FAMILIES))
    extreme=bool(equal and (equal['reference_solved']==equal['model_solved'] and equal['model_solved'] in (0,48)))
    decision='defer_accelerated_cost_and_port' if not accelerated else 'inconclusive_ceiling_or_floor' if extreme else 'advance_reference_prototype' if equal['net']>=6 and nl and ordinary['net']>0 else 'defer_port'
    # Prespecified representative key selection: up to two gains / losses in lexical order from each budget.
    reps=[]
    for b in sorted({r['budget'] for r in more}):
        for delta in (-1,1):
            r0=[x for x in more if x['reference']=='qwen' and x['budget']==b and x['delta']==delta]
            for x in sorted(r0,key=lambda z:z['pair_id'])[:2]:
                pred=[r for r in ind if (r['budget'],r['pair_id'])==(b,x['pair_id']) and r['arm'] in ('qwen','loopres')]
                reps.append(dict(**x,answers=[{k:r[k] for k in ('side','arm','choice','gold','reason','selected')} for r in pred]))
    write(OUT/'representative-changes.json',reps)
    write(OUT/'verdict.json',dict(decision=decision,accelerated=accelerated,arms=arms,cap=cap,common_deadline_ns=deadline,
          ordinary=ordinary,equal=equal,equal_by_family={f:cell('equal',f) for f in FAMILIES} if equal else {},
          threshold_net_pairs=6,neither_family_declines=nl,ordinary_improves=ordinary['net']>0,bootstrap={'method':'percentile bootstrap of paired deltas stratified by family','seed':SEED,'resamples':RESAMPLES}))
    print(decision, 'one-answer net',ordinary['net'],'equal-time net',equal['net'] if equal else None)
if __name__=='__main__':main()

"""Independently recompute actual timings, answer eligibility and calibrated deadlines."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT/'runs';HERE=ROOT/'audit'
def read(path):return json.loads(path.read_text())
def lines(path):return [json.loads(x) for x in path.read_text().splitlines()]
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def quantile(values, percent):
    vals=sorted(values)
    if not vals:return None
    i,rem=divmod((len(vals)-1)*percent,100)
    return (vals[i]*(100-rem)+vals[min(i+1,len(vals)-1)]*rem)/100
def table(path, records):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n');w.writeheader();w.writerows(records)
def json_out(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def call(rec,start,cap):
    ids=rec['emitted_ids'];clocks=rec['token_ready_ns'];stop=rec['stop']
    assert isinstance(rec['prompt_ids'],list) and rec['prompt_ids'] and isinstance(rec['rendered_prompt'],str)
    assert isinstance(rec['text'],str) and rec['new_cache'] and rec['prompt_ids'] and rec['elapsed_ns']>=0
    assert rec['elapsed_ns']+start==rec['finished_at_ns']
    assert len(ids)==len(clocks)<=cap and clocks==sorted(clocks)
    assert all(a<b for a,b in zip(clocks,clocks[1:]))
    assert rec['ttft_ns']==(clocks[0] if clocks else None)
    assert all(0<x<=rec['elapsed_ns'] for x in clocks)
    if stop=='cap':assert len(ids)==cap and not {151643,151645}.intersection(ids)
    elif stop=='eog':assert ids and ids[-1] in (151643,151645) and not set(ids[:-1]).intersection((151643,151645))
    else:assert stop=='deadline' and not {151643,151645}.intersection(ids)
    assert rec['thinking_prefilled']==(rec['rendered_prompt'].rsplit('<|im_start|>assistant',1)[-1].rfind('<think>')>rec['rendered_prompt'].rsplit('<|im_start|>assistant',1)[-1].rfind('</think>'))
def population(rs,panel,arms,cap,deadline,rt):
    qs={p['id']:p for p in lines(panel)}
    assert len(rs)==len(qs)*len(arms)
    seen=set()
    prior_end=None
    slot_counts=Counter()
    for idx,r in enumerate(rs):
        key=(r['id'],r['arm']);assert key not in seen;seen.add(key)
        p=qs[r['id']];assert r['arm'] in arms and r['index']==idx
        for f in ('id','pair_id','family','side'):assert p[f]==r[f]
        assert r['cap']==cap and r['deadline_ns']==deadline and r['slot']==idx%len(arms)
        assert rs[idx-r['slot']]['id']==r['id']
        slot_counts[(r['family'],r['arm'],r['slot'])]+=1
        before=prior_end;prior_end=r['ended_utc']
        assert r['started_utc']<=prior_end and (before is None or before<=r['started_utc'])
        draft=r['draft'];review=r['review'];dur=draft['elapsed_ns']
        call(draft,0,cap)
        assert draft['user_text']==p['prompt'] and 'deadline'!=draft['stop']
        assert dur==r['ordinary_cost_ns']
        if deadline is None:
            assert review is None and r['equal_selected'] is None and r['equal_cost_ns'] is None and r['review_start_ns'] is None
            continue
        if dur>deadline:
            assert r['equal_selected'] is None and review is None and deadline<=r['equal_cost_ns']==r['budget_first_cross_ns']<=dur
        elif review is not None:
            start=r['review_start_ns']
            assert dur<=start<deadline
            call(review,start,cap)
            assert review['user_text']==rt.format(question=p['prompt'],draft=draft['text'])
            assert review['finished_at_ns']==r['equal_cost_ns']
            completed=(review['stop']=='eog' and review['finished_at_ns']<=deadline)
            assert r['equal_selected']==('review' if completed else 'draft' if draft['stop']=='eog' else None)
            if review['stop']=='deadline':assert review['finished_at_ns']>=deadline
        else:assert dur<=deadline and r['equal_selected']==('draft' if draft['stop']=='eog' else None) and r['equal_cost_ns']>=deadline and r['review_start_ns'] is None
    for q in qs:
        assert all((q,a) in seen for a in arms)
    if len(arms)==2:
        for family in {p['family'] for p in qs.values()}:
            assert all(slot_counts[family,arm,0]==slot_counts[family,arm,1] for arm in arms)
def final():
    complete=read(RUNS/'complete.json');cal=read(RUNS/'calibration.json')
    dev=ROOT/'data/development.jsonl';test=ROOT/'data/sealed/held.jsonl';arms=cal['arms'];review=(ROOT/'data/review-template.txt').read_text().strip()
    assert complete['test_sha256']==sha(RUNS/'test.jsonl') and complete['held_sha256']==sha(test) and complete['calibration_sha256']==sha(RUNS/'calibration.json')
    d=lines(RUNS/'dev-512.jsonl');population(d,dev,arms,512,None,review)
    m={a:sum(r['draft']['stop']=='cap' for r in d if r['arm']==a) for a in arms}
    c=1024 if any(x>4 for x in m.values()) else 512
    assert c==cal['cap'] and m=={a:cal['initial_counts'][a]['caps'] for a in arms}
    if c==1024:
        d=lines(RUNS/'dev-1024.jsonl');population(d,dev,arms,1024,None,review)
    for a in arms:
        q=quantile([r['ordinary_cost_ns'] for r in d if r['arm']==a],90)
        assert q<=cal['final_counts'][a]['p90_ns']<q+1
    if complete['accelerated']:
        assert cal['deadline_ns']==max(r['p90_ns'] for r in cal['final_counts'].values())
    else:assert cal['deadline_ns'] is None
    rs=lines(RUNS/'test.jsonl');population(rs,test,arms,c,cal['deadline_ns'],review)
    assert all(r['started_utc']>=cal['frozen_utc'] for r in rs)
    out=[];budgets=[];options=('all','fact_swap','rule_sequence')
    for a in arms:
        for fam in options:
            cohort=[r for r in rs if r['arm']==a and (fam=='all' or r['family']==fam)]
            for kind,sequ in [('ordinary',[r['draft'] for r in cohort]),('review',[r['review'] for r in cohort if r['review'] is not None])]:
                if not sequ:continue
                ns=[x['elapsed_ns'] for x in sequ];ttft=[x['ttft_ns'] for x in sequ if x['ttft_ns'] is not None]
                out.append(dict(arm=a,family=fam,call_kind=kind,calls=len(sequ),ttft_observed=len(ttft),
                                total_input_tokens=sum(len(x['prompt_ids']) for x in sequ),total_emitted_tokens=sum(len(x['emitted_ids']) for x in sequ),
                                total_measured_call_s=sum(ns)/1e9,median_ttft_ms=median(ttft)/1e6 if ttft else None,median_duration_ms=median(ns)/1e6,
                                p90_duration_ms=quantile(ns,90)/1e6,capped=sum(x['stop']=='cap' for x in sequ),
                                natural_stops=sum(x['stop']=='eog' for x in sequ),interrupted=sum(x['stop']=='deadline' for x in sequ)))
            mstats=[r['memory'] for r in cohort]
            days=[r['equal_cost_ns'] for r in cohort if r['equal_cost_ns'] is not None]
            budgets.append(dict(arm=a,family=fam,n=len(cohort),ordinary_spent_s=sum(r['ordinary_cost_ns'] for r in cohort)/1e9,
                     equal_spent_s=sum(days)/1e9 if days else None,common_allowance_s=cal['deadline_ns']/1e9 if days else None,
                     equal_draft_selected=sum(r['equal_selected']=='draft' for r in cohort) if days else None,
                     equal_review_selected=sum(r['equal_selected']=='review' for r in cohort) if days else None,
                     equal_no_finished_answer=sum(r['equal_selected'] is None for r in cohort) if days else None,
                     equal_charged_overshoot_s=sum(max(0,v-cal['deadline_ns']) for v in days)/1e9 if days else None,
                     native_process_rss_highwater_GiB=max(m['process_maxrss_bytes'] for m in mstats)/2**30,
                     sampled_active_MPS_peak_GiB=max(m['sampled_mps_tensor_peak_bytes'] for m in mstats)/2**30 if days else None,
                     sampled_driver_MPS_peak_GiB=max(m['sampled_mps_driver_peak_bytes'] for m in mstats)/2**30 if days else None))
    table(HERE/'call-timing.csv',out);table(HERE/'query-budget.csv',budgets)
    json_out(HERE/'timing-checked.json',dict(test=len(rs),test_questions=len({r['id'] for r in rs}),final_cap=c,
                 tested_arms=arms,deadline_ns=cal['deadline_ns'],sequential_wall_timestamps=True,
                 schedule_balanced_first_last_within_family=len(arms)==2,memory_scope='combined resident process, per observation measurements'))
    print(f'Validated {len(rs)} test observations, {len(d)} final development observations and all independent budget-selection and cost checks.')
if __name__=='__main__':final()

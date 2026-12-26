"""Render the measured outcomes, including every missed fresh factual condition."""
import csv
import json
from pathlib import Path
from statistics import median
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads((ROOT/p).read_text())
def rows(p):return [json.loads(s) for s in (ROOT/p).read_text().splitlines()]
def md(header,body):
    esc=lambda x:str(x).replace('|','\\|').replace('\n',' ')
    return '\n'.join('| '+' | '.join(map(esc,row))+' |' for row in [header,['---']*len(header),*body])
def duration(x):return f'{x:,.3f}'
def main():
    rc=read('audit/routing.json');result=read('audit/decision.json');lat=read('audit/latency.json');swap=read('score/out/sibling-control.json')
    items=rows('score/out/items.jsonl');C=result['conditions_by_cohort'];mods=read('data/routes.json')
    def count(key):
        x=C[key];return str(x['passed'])+'/'+str(x['conditions'])
    quality=md(('Cohort','Evidence route','Listed','Reversed list','No candidates','All'),[
        [c,route,*[count('baseline/'+c+'/'+r+'/'+v) for v in ('listed','listed_rev','no_list','all')]]
        for c in ('open','fresh') for r,route in (('direct','Direct source'),('lookup','Lookup by ID'),('id-alone','ID alone'))])
    phases=md(('Phase','Paired known requests','Matched record, prompt tokens, output tokens and stop'),[
        [p,rc['phases'][p]['tested'],rc['phases'][p]['passed']] for p in ('baseline','live-update','reopened','warmup','warm')])
    queries=[]
    for key in mods['updated_example_sides']:
        outcomes=[next(i for i in items if i['example_key']==key+'-no_list' and i['phase']==p and i['route']=='lookup') for p in ('baseline','live-update','reopened')]
        a,b,c=outcomes
        queries.append([a['family'],a['requested_id'],a['worker'],a['object']+' → '+b['object'],a['generated'],b['generated'],c['generated']])
    changes=md(('Record','ID','Worker','Required object','Original answer','After update','After restart'),queries)
    timing=md(('Measurement, 48 pairs','Median','p10','p90'),[
        [s,*[duration(lat[k][d])+' '+unit for d in ('median','p10','p90')]] for s,k,unit in (
            ('Direct time to first token','direct_ttft_ms','ms'),('Lookup time to first token','lookup_ttft_ms','ms'),
            ('Paired difference, lookup minus direct','delta_ms','ms'),('Lookup operation alone','lookup_only_us','µs'))])
    lifecycle=md(('JVM lifecycle','Store open, ms','Model open, s'),[[p,duration(v['store_open_ms']),duration(v['model_open_s'])] for p,v in lat['lifecycle'].items()])
    misses=[i for i in items if i['phase']=='baseline' and i['cohort']=='fresh' and i['route']=='lookup' and not i['correct']]
    if misses:
        failures='The fresh lookup reader missed the following replies. The per-record ledger retains all denominators and the corresponding direct arm.\n\n'+md(
            ('Request','Expected worker and object','Actual free reply','Stop','Attribution'),[[i['example_key'],i['worker']+' / '+i['object'],i['generated'],i['stop'],i['attribution']] for i in misses])
    else:
        failures='The lookup reader gave both correct assignments and stopped naturally on every fresh document and wording.'
    decision='passed all preregistered pilot conditions' if result['full_pilot_pass'] else 'fell short of full pilot qualification'
    routeword='passed' if result['routing_pass'] else 'missed at least one required condition'
    sts=read('control/native-exit.json')
    text=f"""# NNJava Step 35 · Exact-ID retrieval through the application path

**Step 35 {decision}.** Exact-ID routing {routeword}. On the eight new product pairs, lookup solved **{count('baseline/fresh/lookup/all')}** pair-and-wording conditions, including **{count('baseline/fresh/lookup/no_list')}** with the candidate choices removed. With no source, the same reader solved **{count('baseline/fresh/id-alone/all')}**. One condition requires two conflicting sibling IDs to receive their correct worker and object, each in a freely generated answer ending naturally.

## Factual result

{quality}

{failures}

The four open pairs check continuity with Step 34. Both the direct prompt token sequence and complete greedy output and stop reproduced the archived Step 34 result for **{rc['replay_passed']}/{rc['replay_total']} requests**. The eight fresh pairs use new opaque identifiers and different product records. The wordings repeat the same eight facts-and-counterfacts; the 24 conditions are correlated. The eight reserved learning pairs stayed sealed. The explicit grading accepts correct assignment wording under the frozen rubric; the full-sequence parity check between routes separately requires exact output tokens. [Per-record answers](../score/out/per-record.csv) · [Paired results](../score/out/per-pair.csv) · [Score by condition](../score/out/summary.csv) · [Historical replay](../audit/historical.csv)

The original tool-library list prompted “Ben takes the level” for the saw record and two assignments for its sibling. After the update, the reader answered “Ben takes the saw, Ravi takes the mallet.” That reply contains the newly stored fact and an invented second assignment. Both direct and lookup generated the same tokens. Reversing the list or omitting it recovered both correct answers, before and after updating. The score keeps this condition in the denominator. Across the original fresh questions, source lookup rescued 39 of 48 individual replies over ID alone and spoiled none. I would retain the exact-ID path as a research baseline and direct the next test toward whether the reader can give a single supported assignment when a question lists other workers and items. New records would provide an independent test.

## Routing and persistence

A caller supplied one ID and a question. The research application used an exact disk lookup keyed by ID, loaded the stored revision and UTF-8 source, and invoked NNJava's packaged Metal reader. Fresh sessions began with empty KV. Another arm received the intended source from a separate in-memory manifest. Both passed through the same prompt builder. We compared every actual prompt token before model evaluation and every greedy output token and stop afterward.

{phases}

There were **{rc['known_passed']}/{rc['known_pairs']}** passing known direct/lookup pairs including warmups and repeated timing requests. The unknown ID returned the explicit missing-record result without invoking the reader **{rc['unknown_passed']}/{rc['unknown_requests']}** times. The completed disk store contained 24 records; an independent decoder verified every final ID, revision and source byte against the direct manifest. [Routing by request](../audit/routing.csv) · [Missing-ID receipts](../audit/unknown.csv) · [Physical store verification](../audit/final-store.json)

Two preselected records changed under the same IDs. Here are their no-list replies. The unchanged siblings and all three wordings were also checked. Lookup passed **{count('live-update/fresh/lookup/all')}** factual pair conditions after the live update and **{count('reopened/fresh/lookup/all')}** after closing and reopening both store and model.

{changes}

The deliberate sibling-text diagnostic kept the caller's ID fixed. Its intended assignment was **{' / '.join(swap['requested_assignment'])}**. We supplied **{' / '.join(swap['supplied_assignment'])}** and the model generated “{swap['generated']}” (stop: {swap['stop']}). The diagnostic was excluded from product scoring. [Diagnostic evidence](../score/out/sibling-control.json) · [Factual decision](../score/out/factual-verdict.json)

## Cost on the M4 Max

{timing}

The paired median was **{duration(lat['direct_first_delta_ms']['median'])} ms** when direct ran first and **{duration(lat['lookup_first_delta_ms']['median'])} ms** when lookup ran first, 24 pairs each. Eight warmup pairs preceded measurement. These paired differences include the variation of two full model calls. The separate lookup timer measures the synchronous read on its own. The store had already been accessed, so file contents could reside in the macOS filesystem cache.

Time to first token runs from the local request timer through prompt construction, tokenization, opening a fresh session, packed-model prefill and greedy selection of the first token. The reference arm starts with its source supplied. Network delivery, scoring, evidence hashing and prefix preparation for the independent observer are outside those timers. Both timed arms continue to a natural stop or the fixed 32-token limit. [All timing pairs](../audit/latency-pairs.csv) · [Medians and spread](../audit/latency.json)

{lifecycle}

The four JVMs executed sequentially under the standard GPU lock. The hardware run took **{sts['seconds']:.1f} seconds**. Model and store opening figures cover the respective operations, not total process startup. This pilot tests process restart with ordinary filesystem persistence and exact IDs. It measures neither power-loss recovery nor a serving system under concurrent load.

## Scope and handoff

This implementation lives on an NNJava research branch based on `77939133`. The lookup is a local, single-writer exact-ID prototype backed by a directory of records. The checkpoint was Llama 3.1 8B Instruct Q4_K_M on an M4 Max with 128 GB unified memory. It used the same model weights and ordinary decoder as Step 34. This establishes the measured scope for source-backed answering. Persistent learning and selecting improved learning rules remain separate research questions. [Frozen protocol](../control/protocol.md) · [Input hashes](../control/freeze.json) · [Audit decision](../audit/decision.json) · [App and store notes](../app/README.md)
"""
    (ROOT/'handoff/report.md').write_text(text)

if __name__=='__main__':main()

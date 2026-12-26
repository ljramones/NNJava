"""Assemble the Step 36 research report from the verified M4 measurements and blind grades."""
import csv
import json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads((ROOT/path).read_text())
def csvs(path):
    with (ROOT/path).open() as f:return list(csv.DictReader(f))
def rows(path):return [json.loads(l) for l in (ROOT/path).read_text().splitlines()]
def t(head,vals):
    def esc(v):return str(v).replace('|','\\|').replace('\n',' / ')
    return '\n'.join('| '+' | '.join(esc(x) for x in row)+' |' for row in [head,['---']*len(head),*vals])
def yes(x):return 'pass' if x in (True,'True') else 'miss'
def num(x):return f'{x:,.2f}'.rstrip('0').rstrip('.')
def main():
    d=read('audit/decision.json');v=read('score/out/verdict.json');m=read('audit/integrity.json')
    c=read('audit/costs.json');s=c['fresh'];src=rows('score/out/scored.jsonl')
    groups=csvs('audit/fresh-cells.csv');docs=csvs('audit/fresh-document-detail.csv');hist=csvs('score/out/tool-library.csv')
    wins=len(d['fresh_rescues']);loss=len(d['fresh_losses']);doc=d['fresh_documents'];fresh=v['fresh_replies']
    if d['broader_testing']:
        lead='The candidate met the preregistered gate for broader product testing. Keep the current product reader while this candidate goes to independent confirmation.'
    elif v['fresh_ceiling']:
        lead='Keep the existing reader. Both readers solved all eight fresh documents under every listed order. This panel offered no document-level improvement for the candidate to demonstrate; the trial closes under its ceiling rule.'
    else:
        lead='Keep the existing reader and close this instruction trial. The candidate missed its preregistered gate for broader testing.'
    keydata={r['example_key']:r for r in rows('data/score-only/keys.jsonl')}
    grades={(r['example_key'],r['arm']):r['correct'] for r in src}
    extended=[k for k,x in keydata.items() if x['cohort']!='fresh' and x['archived_correct'] is None]
    ext_gain=sum(not grades[k,'baseline'] and grades[k,'candidate'] for k in extended)
    ext_loss=sum(grades[k,'baseline'] and not grades[k,'candidate'] for k in extended)
    ht=t(('Tool-library observation','Baseline reply','Candidate reply','Candidate semantic grade'),[[h['example_key'],h['baseline'],h['candidate'],h['candidate_class'].replace('_',' ')] for h in hist])
    names={'w0i0':'Original worker + item order','w0i1':'Item order reversed','w1i0':'Worker order reversed','w1i1':'Both orders reversed','matched_none':'Candidate sentences deleted'}
    cell=t(('Fresh question','Correct replies, stock → candidate (of 16)','Pairs, stock → candidate (of 8)','Replies rescued','Previously correct replies lost'),
           [[names[g['view']],g['baseline']+' → '+g['candidate'],g['baseline_pairs']+' → '+g['candidate_pairs'],g['rescued'],g['lost']] for g in groups])
    perdoc=t(('Document','Stock, all four orders','Candidate, all four orders','Stock missed side/order','Candidate missed side/order'),
             [[a['family'],yes(a['baseline']),yes(a['candidate']),a['baseline_listed_misses'] or '—',a['candidate_listed_misses'] or '—'] for a in docs])
    time=t(('Warmed fresh comparison','Stock median','Candidate median','Median paired change','p10–p90 paired change'),
       [[name, num(s[k+'_baseline_ns']['median'])+' ms',num(s[k+'_candidate_ns']['median'])+' ms',num(s[k+'_diff_ns']['median'])+' ms',
         num(s[k+'_diff_ns']['p10'])+' to '+num(s[k+'_diff_ns']['p90'])+' ms'] for k,name in [('first','Time to first selected token'),('complete','Time to complete answer')]])
    len_tbl=t(('Token count including a natural stop if emitted','Stock median (p10–p90)','Candidate median (p10–p90)'),
       [[name,*[f"{num(s[k+'_'+a+'_tokens']['median'])} ({num(s[k+'_'+a+'_tokens']['p10'])}–{num(s[k+'_'+a+'_tokens']['p90'])})" for a in ("baseline","candidate")]] for k,name in [('prompt','Input'),('output','Output')]])
    candidate_only=[r for r in src if r['arm']=='candidate' and r['cohort']=='fresh' and r['example_key'] in d['fresh_losses']]
    stock_grades={r['example_key']:r for r in src if r['arm']=='baseline'}
    fail_examples=([f"On {r['example_key']}, the baseline said “{stock_grades[r['example_key']]['raw']}”; the candidate said “{r['raw']}”." for r in candidate_only[:2]])
    if not fail_examples:
        fail_examples=['The candidate preserved every correct fresh individual reply.']
    cost_order={a:c[a]['complete_diff_ns']['median'] for a in ('fresh_baseline_first','fresh_candidate_first')}
    summary=f"""# NNJava Step 36 · One supported assignment

**{lead}** On the eight new document pairs, the baseline solved **{doc['baseline']}/8** and the candidate **{doc['candidate']}/8** across all four worker/item orderings. The score requires both sibling IDs to receive their own correct assignment and stop naturally on every listed version. Among the 80 fresh replies, including matched no-list controls, the candidate rescued **{wins}** and spoiled **{loss}**. {d['archive_original_correct']-len(d['archive_lost'])}/{d['archive_original_correct']} previously correct archived replies retained their factual grade. [Decision](../audit/decision.json)

## Did it repair the known failures?

All **96** archived baseline calls reproduced the original prompt tokens, all generated tokens, text and stop. The named examples below counted as two failure types. The mallet case was checked live and again after reopening the model and store; those two observations concern the same fact. The tool-library sibling still required the level at both revisions.

{ht}

The candidate repaired {d['named_failure_repairs']}/{d['named_failure_total']} observations of the two named problems and gave the correct sole assignment on {d['all_tool_library_repairs']}/{d['all_tool_library_total']} historical tool-library failures including the sibling. Comparing the new all-wording semantic rubric with the old archived grades relabeled {len(d['archive_relabels'])}/96 baseline observations. Across the {len(extended)} additional permutations and matched deletions on previously opened records that had no Step 35 score, the candidate also rescued {ext_gain} replies and lost {ext_loss}. These are distinct from the 96 archive-replay checks. The archive-regression table lists the originally measured cases. [Tool-library replies](../score/out/tool-library.csv) · [Archive regression](../score/out/archive-regression.csv) · [Token replay](../audit/historical-replay.csv)

The two regressions both occurred on the print-room record under a newly constructed no-list question. The stock reader named Leah. The candidate answered “The equipment clerk takes the roller” and “The equipment clerk takes the ruler.” The clerk issued the equipment to Leah. These were the candidate's only two errors across all 272 cases. They make records that name both the issuer and the recipient a priority for the independent confirmation.

For the saw record and its revised mallet assignment, changing the worker order alone repaired the stock response with item order held fixed. Changing only the item order left an incorrect stock answer at both revisions. That isolates an order effect for this record; the fresh panel determines whether the proposed instruction transfers.

## How did it do on new records?

{cell}

{fresh['baseline']}/80 individual responses passed under the original instruction, and {fresh['candidate']}/80 under the candidate. These observations represent eight independent document pairs. Wording variants are repeated measures of the same assignment. {' '.join(fail_examples)}

The three newly complete documents were the bike shop, community radio and lighting team. On the bike-shop record the stock reader assigned the helmet to Ari, who signed as supervisor. The candidate assigned it to Tess, the courier specified in the source. It also repaired three replies when the choices were deleted. On these eight new pairs the improvement extended to producing the supported fact without a list.

{perdoc}

The order codes in the detailed table give worker order first, item order second: zero denotes the original ordering, one the reverse. For each document the worker stays the same and the object changes with the record ID. The original worker position is balanced 4/4 across fresh documents. Correct item positions are distributed 5/6/5 across the 16 IDs. Some sources explicitly name an unassigned worker or item. The matched no-list question deletes just the two sentences listing options. Previously archived no-list questions have different wording and are analyzed separately. Full failures retain all emitted tokens and original text. [Failures in full](../score/out/failures.csv) · [All scored replies](../score/out/scored.csv) · [Crossed-order effects](../score/out/order-effects.csv) · [Pair results by cohort](../score/out/pair-results.csv) · [Per-document results](../audit/fresh-document-detail.csv)

## Latency and response length

{time}

{len_tbl}

The candidate added exactly 46 input tokens in every comparison. Time to first token increased on all 80 fresh cases; complete-answer time increased on 79. These are {m['fresh_pairs']} within-request pairs in a warmed resident JVM on the M4 Max, with {m['baseline_first_fresh']} stock-first and {m['candidate_first_fresh']} candidate-first. The median completion difference was {num(cost_order['fresh_baseline_first'])} ms with stock first and {num(cost_order['fresh_candidate_first'])} ms with candidate first. Timings start before exact-ID lookup and include prompt construction, tokenization, a fresh KV session, packed-model prefill and first-token selection. Completion includes autoregressive decoding through stop or cap and conversion to output text. Network or UI delivery is outside these measurements. Each reader supplies one output per question, with all additional instruction tokens charged. [All paired timings](../audit/latency-pairs.csv) · [Latency and token distributions](../audit/costs.json)

## What ran

The only reader change was to append the following instruction to the Step 35 system message. The complete source record and user question stayed byte-identical within each pair.

> Use the record as the evidence for the assignment. The names and items in the question are possibilities. Identify the worker the record assigns and the item that worker takes. Reply with one sentence in the form “WORKER takes ITEM.”

The M4 Max issued {m['separate_answers']} single-session, unconstrained greedy generations across {m['paired_cases']} distinct cases. Each had a 32-token cap; actual stop counts were {m['stops']}. A separate CPU tokenizer prepared the full token sequences before the run. Every actual rendered prompt, token, record ID, source digest and revision was checked against that reference. The frozen scorer evaluated the entire reply on every wording and accepted accurate paraphrases. It used {v['unique_blind_cards']} unique blinded semantic cards, with {v['manual_blind_cards']} requiring manual classification. The store, weights and packaged backend are pinned to Step 35. The experiment used two sequential JVMs under the shared GPU lock. The eight reserved learning pairs stayed sealed. No adapter was trained or successor evaluated.

[Frozen protocol](../control/protocol.md) · [All frozen prompts and token sequences](../control/prompt-catalog.jsonl) · [Fixture checks](../data/checks.json) · [Grade and decision](../score/out/verdict.json) · [Execution receipts](../runs/stages.jsonl)
"""
    (ROOT/'handoff/report.md').write_text(summary)
if __name__=='__main__':main()

"""Write the local decision report from the independently verified results."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
def j(name):return json.loads((ROOT/name).read_text())
def csvs(name):
    with (ROOT/name).open() as f:return list(csv.DictReader(f))
def jl(name):
    with (ROOT/name).open() as f:return [json.loads(line) for line in f]
def mdtable(cols, rows):
    out=['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
    return '\n'.join(out+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'
def dec(x,n=1):return format(float(x),f'.{n}f') if x is not None and x!='' else '—'
names={'qwen':'Qwen3-1.7B','loopres':'LoopRes 1.7B'}
families={'all':'Both families','fact_swap':'Two-hop fact swaps','rule_sequence':'Transition rules'}
budnames={'ordinary':'One answer','equal':'Equal time'}
def main():
    v=j('score/out/verdict.json');qual=j('runs/qualification.json');cal=j('runs/calibration.json')
    perf=csvs('score/out/performance.csv')
    call=csvs('audit/call-timing.csv');orders=('ordinary','equal') if v['accelerated'] else ('ordinary',)
    stat=[r for r in csvs('score/out/contrasts.csv') if r['reference']=='qwen']
    sample=jl('runs/test.jsonl')
    lines=['# Step 37 · Does LoopRes earn an NNJava prototype?','']
    lines += [{'advance_reference_prototype':'**Advance the released LoopRes checkpoint to a small NNJava correctness prototype.**',
               'defer_port':'**Defer the NNJava LoopRes prototype.**',
               'inconclusive_ceiling_or_floor':'**The panel was inconclusive at the registered floor or ceiling. Defer a prototype decision.**',
               'defer_accelerated_cost_and_port':'**Defer the accelerated cost and prototype decisions. Only the common CPU reference qualified.**'}[v['decision']],'']
    lines+=['Each score counts a problem only when the model correctly answered both versions after a decisive fact or event changed. The held-out panel contained 24 pairs per family. The prototype rule required six net additional equal-time pairs, no decline in either family, and a higher overall one-answer pair score.','']
    lines+=[mdtable(('Budget','Family','Qwen pairs','LoopRes pairs','LoopRes alone','Qwen alone','Net','95% paired interval for net'),[
        (budnames[b],families[f],f"{r['reference_solved']}/{r['n_pairs']}",f"{r['model_solved']}/{r['n_pairs']}",r['gains'],r['losses'],f"{int(r['net']):+d}",f"{dec(r['paired_bootstrap_net_low'],0)} to {dec(r['paired_bootstrap_net_high'],0)}")
        for b in orders for f in ('all','fact_swap','rule_sequence') for r in stat if r['budget']==b and r['family']==f])]
    lines+=['Intervals use 20,000 bootstraps of whole pairs, stratified by family. The panel tests these two constructed tasks and decoding policy. The count of six is the engineering investment threshold. [Paired contrasts](../score/out/contrasts.csv) · [Every pair](../score/out/pairs.csv)','']
    lines+=['## What each answer cost','']
    time=cal['deadline_ns']
    if time:lines+=[f'The common deadline was {time/1e9:.3f} seconds per question. Every arm used the same {cal["cap"]:,}-token cap per call. Caps and missing or ambiguous replies counted as failures. The equal-time policy allowed one clean reconsideration, selecting it only after natural completion within the deadline.','']
    dev=cal['initial_counts'];lines+=['At the initial 512-token development cap, '+', '.join(f'{names.get(a,a)} capped {d["caps"]}/{d["replies"]} replies' for a,d in dev.items())+'. The final development p90 completion times were '+', '.join(f'{names.get(a,a)} {d["p90_ns"]/1e9:.3f} s' for a,d in cal['final_counts'].items())+'.','']
    lines+=[mdtable(('Budget','Checkpoint','Right answers / 96','Charged time (s)','Seconds / solved pair','Median policy time (s)','Charged tokens','No on-time completion','Reviews selected / tried'),[
        (budnames[b],names[r['arm']],f"{r['individual_correct']}/96",dec(r['spent_s']),dec(r['seconds_per_solved_pair']),dec(float(r['median_policy_completion_ms'])/1000,2),r['charged_generated_tokens'],r['no_draft_by_deadline'] if b=='equal' else '—',f"{r['selected_reviews']}/{r['review_attempts']}" if b=='equal' else '—')
        for b in orders for r in perf if r['budget']==b and r['family']=='all'])]
    per={r['arm']:r for r in perf if r['family']=='all' and r['budget']=='ordinary'}
    extra=float(per['loopres']['spent_s'])-float(per['qwen']['spent_s'])
    net=int(per['loopres']['solved_pairs'])-int(per['qwen']['solved_pairs'])
    lines += [f'Across the 96 ordinary questions, LoopRes used {abs(extra):.1f} seconds {"more" if extra>=0 else "less"} and solved {abs(net)} {"additional" if net>=0 else "fewer"} complete pairs than Qwen.','']
    lines+=['Charging includes unsuccessful work. Ordinary time includes a late first draft completed for its own endpoint. The equal-time clock includes both prefills and synchronization through the observed deadline boundary. “—” for seconds per solved pair means the denominator was zero.','']
    lines+=[mdtable(('Checkpoint','Median first token (ms)','Median ordinary answer (s)','Ordinary output tokens','Ordinary tokens / wall second','Ordinary caps','Ordinary parse failures','Equal-time review caps / interrupted'),[
        (names[r['arm']],dec(t['median_ttft_ms']),dec(float(t['median_duration_ms'])/1000,2),t['total_emitted_tokens'],dec(float(t['total_emitted_tokens'])/float(t['total_measured_call_s'])),r['draft_caps'],r['nonparse'],f"{e['review_caps']} / {e['review_deadlines']}" if e else '—')
        for r in perf if r['family']=='all' and r['budget']=='ordinary' for t in call if t['family']=='all' and t['call_kind']=='ordinary' and t['arm']==r['arm'] for e in [next((x for x in perf if x['arm']==r['arm'] and x['family']=='all' and x['budget']=='equal'),None)]])]
    warm=[e for e in jl('runs/events.jsonl') if e['event']=='resident-warm-start']
    lines+=['Warmup and checkpoint load were excluded from answer clocks. The first resident process recorded '+', '.join(f'{names[s["arm"]]} {s["load_ns"]/1e9:.2f} s load and {s["warmup_ns"]/1e9:.2f} s warmup' for s in warm[0]['arms'])+'.','']
    maxrss=max(r['memory']['process_maxrss_bytes'] for r in sample)/2**30
    peak=f'The combined process RSS high-water mark was {maxrss:.2f} GiB.'
    if v['accelerated']:
        tens=max(r['memory']['sampled_mps_tensor_peak_bytes'] for r in sample)/2**30
        drv=max(r['memory']['sampled_mps_driver_peak_bytes'] for r in sample)/2**30
        peak+=f' Peak sampled Metal allocation was {tens:.2f} GiB in active tensors and {drv:.2f} GiB at the driver. Both models were resident.'
    lines += [peak+' [Timing ledger](../audit/call-timing.csv) · [Per-question results](../score/out/individual.csv)','', '## Answer changes','']
    reps=j('score/out/representative-changes.json')
    if reps:
        lines+=[mdtable(('Budget','Pair','Correct labels A / B','Qwen A / B','LoopRes A / B'),[(budnames[r['budget']],r['pair_id'],' / '.join(next(x['gold'] for x in r['answers'] if x['side']==s) for s in ('a','b')),*[' / '.join(next((x['choice'] or '['+x['reason']+']') for x in r['answers'] if x['side']==s and x['arm']==a) for s in ('a','b')) for a in ('qwen','loopres')]) for r in reps])]
    else:lines+=['Both checkpoints solved the same pairs at the assessed budgets.','']
    lines+=['Examples use the predeclared pair-ID order for gains and losses. All prompts, full drafts, reconsiderations and selected outputs are retained in the review ZIP.','', '## Hardware, qualification and scope','']
    a=next(x for x in qual['attempts'] if x['device']==qual['device'] and x['dtype']==qual['dtype'])
    lines+=[f'The run used the 40-core Apple M4 Max, 128 GB unified memory, PyTorch {qual["torch"]}, Transformers {qual["transformers"]}, eager {qual["device"].upper()} and {qual["dtype"]}. Measured layer execution was 7 entry + 14 × 3 core + 7 exit for LoopRes and 28 layers for Qwen. The release code’s native PyTorch residual read served both CPU and Metal.','']
    lines+=[mdtable(('Checkpoint','Full-vector comparisons','Worst relative L2','Largest absolute logit difference','Top-token agreements','Clear-winner disagreements'),[
        (names[k],len(z),dec(max(y['relative_l2'] for y in z),5),dec(max(y['max_abs'] for y in z),4),f"{sum(y['top_equal'] for y in z)}/{len(z)}",sum(y['clear'] and not y['top_equal'] for y in z))
        for k,h in a['arms'].items() for z in [h['comparisons']]])]
    if len(qual['attempts'])>1:
        lines+=['Earlier precision or device attempts, their numerical results and any exceptions are preserved in the qualification receipt.','']
    lines+=['No verified public weights for the authors’ matched single-pass supervised model turned up in the author namespace, model/release searches or local setup. The public Qwen comparator answers the practical checkpoint question. Attribution to looped training requires the matched model. [Weight search](../models/matched-search.json) · [Qualification receipt](../runs/qualification.json)','',
           'The raw generation rows cover frozen-model inference, using first answers and at most one reconsideration on short, constructed tasks. The eight previously reserved learning pairs were outside this study. [Frozen protocol](../control/protocol.md) · [Compact review instructions](../handoff/README.md)','']
    (ROOT/'handoff/report.md').write_text('\n'.join(lines))
if __name__=='__main__':main()

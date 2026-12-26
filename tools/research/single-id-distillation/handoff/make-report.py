"""Populate report tables after the fixed measurements and decision."""
from collections import Counter
from pathlib import Path
import csv
import json
ROOT = Path(__file__).resolve().parents[1]
def read(p): return json.loads(p.read_text())
def lines(p): return [json.loads(x) for x in p.read_text().splitlines()]
def table(p):
    with p.open() as f: return list(csv.DictReader(f))
def md(headers, data):
    return '\n'.join('| ' + ' | '.join(map(str, row)) + ' |' for row in [headers,['---']*len(headers),*data])
def main():
    result = read(ROOT/'audit/decisions.json')
    receipts = lines(ROOT/'control/stages.jsonl')
    sections = []
    for res in result:
        stage = res['stage']
        folder = ROOT/'score'/stage
        verdict = read(folder/'verdict.json')
        labels = {d:lines(ROOT/'data'/d/'eval-keys.jsonl')[0]['family'] for d in verdict['document_ids']}
        summaries = table(folder/'documents.csv')
        word = table(folder/'wording-totals.csv')
        final_workers = table(ROOT/'audit'/(stage+'-assignments.csv'))
        def finalrow(r):
            return r['arm'] in ('ordinary','fivefold') and int(r['step'])==96
        def cell(s): return 'yes' if s=='True' else 'no'
        def docs_pass(d, arm, order):
            key=next((x for x in summaries if x['doc']==d and x['arm']==arm and (not order or x['order']==order) and (not order or finalrow(x))),None)
            return cell(key['primary_pass']) if key else 'source failed'
        def words(arm,order):
            vals=[]
            for w in ('teaching','listed','listed_rev','no_list'):
                rec=next(i for i in word if (i['arm'],i['order'],i['wording'])==(arm,order,w))
                vals.append(f"{rec['documents_passing']}/{rec['documents_assigned']}")
            return vals
        counts=md(('Arm and teaching order','Teaching wording','Listed','Reversed lists','No candidates'),
                  [[a+' '+(o if o!='shared' else ''),*words(a,o)] for a,o in [('source','shared'),('teacher1','shared'),('teacher5','shared'),('ordinary','AB'),('fivefold','AB'),('ordinary','BA'),('fivefold','BA')]])
        flags=md(('Document','Source teaching','Teacher 1×','Teacher 5×','Ordinary A/B','Fivefold A/B','Ordinary B/A','Fivefold B/A'),
                 [[name, 'yes' if verdict['source_teaching_pass'][d] else 'no', *[docs_pass(d,a,o) for a,o in [('teacher1',''),('teacher5',''),('ordinary','AB'),('fivefold','AB'),('ordinary','BA'),('fivefold','BA')]]] for d,name in labels.items()])
        cn=[]
        for rr in res['final']:
            vals=rr['primary_individual_correct']
            cn.append([rr['order'],len(rr['ordinary']),len(rr['fivefold']),', '.join(rr['gains']) or 'none',', '.join(rr['losses']) or 'none', f"{vals['ordinary']} → {vals['fivefold']} of {rr['primary_individual_denominator']}",f"{rr['primary_individual_gained']} / {rr['primary_individual_lost']}",rr['retention_new_failures']])
        delta=md(('Order','Ordinary documents','Fivefold documents','Document gains','Document losses','Correct primary replies','Replies gained / lost','New unrelated failures'),cn)
        ck=md(('Order','Arm','Start','Midpoint','Final'),[[o,a,*[len(next(i for i in res['checkpoints'] if i['order']==o and i['arm']==a and i['step']==s)['passed']) for s in (0,48,96)]] for o in ('AB','BA') for a in ('ordinary','fivefold')])
        sections.append(f"""## {stage.capitalize()} results

{delta}

Each entry below requires both IDs to give the correct worker and object and stop naturally on that wording. A document must pass the last three columns together. The teaching wording was seen during fitting. Each student starts a new session with a single ID, an empty answer, and an empty KV cache. The source and teachers are diagnostic arms.

{counts}

Whole-document passes by fixture follow. The source teaching column records the two answers that admitted that document to training. The teacher and student columns require the three evaluation conditions.

{flags}

Cold whole-document scores at each checkpoint follow. The two students and both orders shared the physical evaluation of their identical initial head.

{ck}

[All paired assignments](../score/{stage}/pair-answers.csv) · [Blinded scoring and decision](../score/{stage}/verdict.json) · [Candidate gains and losses by ID](../score/{stage}/comparisons.csv) · [Unrelated and primary answer scores](../score/{stage}/cold-answers.csv) · [Worker and object diagnostics](../audit/{stage}-assignments.csv)
""")
    fits = read(ROOT/'fit/analysis/checks.json')
    training = table(ROOT/'fit/analysis/work.csv')
    fit_docs = table(ROOT/'fit/analysis/source.csv')
    cold = [read(p) for p in sorted((ROOT/'runs').glob('*-cold/complete.json'))]
    workrows = []
    for d in fit_docs:
        bydoc=[r for r in training if r['document']==d['document']]
        workrows.append([d['document'], d['source_complete']+'/2', bydoc[0]['steps'] if bydoc else 0, bydoc[0]['supervised_positions'] if bydoc else 0, f"{float(d['source_preflight_seconds']):.1f}",f"{float(d['native_training_process_seconds']):.1f}"])
    work = md(('Document','Source teaching assignments','Updates/student','Token positions/student','Source verification, s','Fit process, s'),workrows)
    sections.append(f"""## Reproduction and work

Bell reproduced all six Step 33 replies and all 43 recorded vocabulary-vector positions, including the reversed-list failure. No Step 34 training used Bell. The fit and evaluation code, fixtures, labels policy and promotion thresholds were frozen before the first development fit. The development prompt IDs and reserved IDs were audited for overlap. [Bell replay](../bell/out/checks.json) · [Preregistration](../control/protocol.md) · [Input freeze](../control/frozen.json) · [ID audit](../data/development-manifest.json)

For each qualified document, we fit one separate two-record preference teacher for 96 updates. Both students saw exactly the same verified complete source answers, including their natural stop tokens. At each target answer prefix the teacher ran on each ID. The ordinary soft target used the target ID. The fivefold target used three times its logits minus twice the sibling's logits before softmax. Each student minimized an equal mixture of its source and teaching-distribution KL losses at temperature one. The base model, FP32 rank-eight head, Adam learning rate 0.02, 96 updates and student initialization (seed 34001) were identical. A/B and B/A label which record was taught first in an alternating sequence.

{work}

Across all eligible documents there were {fits['teacher_updates']:,} teacher updates, {fits['student_updates']:,} student updates and {fits['student_backwards']:,} student backward token positions. The cold tests produced {sum(m['answers'] for m in cold):,} replies at {sum(m['positions'] for m in cold):,} token positions across {sum(m['cold_jvms'] for m in cold)} evaluator JVMs. Every student reply used a single forward session and ordinary greedy decoding, up to 32 tokens. The token ledgers record inputs and stop reasons. All {len(receipts)} hardware stages exited successfully under one shared M4 Max lock. The initial Bell replay and raw stage start/end times are in the receipts. [Fit and work](../fit/analysis/work.csv) · [Teacher probabilities on source paths](../fit/analysis/source-paths.csv) · [Cold verification](../cold/diagnostics/development/cold-cost-and-replay.json) · [Stage receipts](../control/stages.jsonl)

The base checkpoint was Llama 3.1 8B Instruct Q4_K_M. The research baseline is NNJava `e4c697ae`. The sibling appears during target construction and in the paired-teacher diagnostic only. Source controls include the source deliberately. Each document received a fresh adapter. These results concern the tested teaching recipe on these record assignments. They do not test retaining multiple documents in a common adapter, or a successor choosing learning rules. [Runtime pins](../control/runtime.json) · [Adapter digests](../audit/checkpoints.json)
""")
    narrative=(ROOT/'handoff/findings.md').read_text()
    (ROOT/'handoff/report.md').write_text(narrative.rstrip()+'\n\n'+'\n'.join(sections))
if __name__=='__main__':main()

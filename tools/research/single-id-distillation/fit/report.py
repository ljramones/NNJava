"""Regenerate the training and teaching-signal appendix from compact evidence only."""
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
D = ROOT/'fit/analysis'
def read(name):
    with (D/name).open() as src:
        return list(csv.DictReader(src))
def draw(start, rows, columns):
    start.append('| '+' | '.join(columns)+' |')
    start.append('|'+'|'.join('---' for c in columns)+'|')
    start.extend('| '+' | '.join(str(v) for v in r)+' |' for r in rows)
    start.append('')
def main():
    panel=sys.argv[1] if len(sys.argv)>1 else 'development'
    prefix={'development':'d','reserved':'r'}[panel]
    only=lambda rows:[r for r in rows if r['document'].startswith(prefix)]
    docs=only(read('source.csv'))
    if not docs:return
    costs=only(read('work.csv'));signals=only(read('source-paths.csv'));teaching=only(read('teaching-signals.csv'))
    losses=only(read('student-fit.csv'))
    tr=only(read('student-teaching-trajectories.csv')) if (D/'student-teaching-trajectories.csv').exists() else []
    doc_ids=', '.join(r['document'] for r in docs)
    j=['# Step 34 teaching signal and student training', '',
       f'This {panel} appendix covers {doc_ids}. The document-level decision for both fresh phrasings and reversed lists is in the scoring report.', '',
       '## What the students received','',
       'For each record, the frozen source reader generated one complete teaching answer. The source gate required both factual assignments and natural end-of-generation. Each source-backed distribution at a generated position was averaged, probability by probability, with a closed-book distribution from that document’s frozen preference teacher. The ordinary arm used one record ID. The amplified arm combined the teacher logits from both IDs at the same target prefix. Both students saw only their own ID as input, throughout training and evaluation. Each student minimized the arithmetic mean of two full-vocabulary KL losses, one against the source and one against its respective teacher. The mean of those two reference distributions determined its gradient at every answer position, including the stop.','',
       'At each first object piece below, the opening agrees with the source’s natural generation and the teacher path. The first pair of probabilities shows the closed-book teacher alone. The second shows the actual student target after averaging with the source. Each probability is for the gold token.','']
    table=[]
    for r in signals:
        if not r.get('first_object_position'):continue
        val=lambda k:float(r[k+'_probability_at_first_object_piece'])
        table.append((r['document']+r['side'],r['source_answer'],f"{val('source'):.5f}",
                      f"{val('ordinary'):.3f} → {val('fivefold'):.3f}",
                      f"{val('ordinary_mixture'):.3f} → {val('fivefold_mixture'):.3f}"))
    if table:draw(j,table,['Record','Verified answer','Source','Ordinary → amplified teacher','Ordinary → amplified student target'])
    else:j+=['No verified source path used a common object opening.','']
    both=[r for r in signals if r.get('first_object_position')]
    if both:
        ups=sum(float(r['fivefold_mixture_probability_at_first_object_piece'])>float(r['ordinary_mixture_probability_at_first_object_piece']) for r in both)
        diffs=[100*(float(r['fivefold_mixture_probability_at_first_object_piece'])-float(r['ordinary_mixture_probability_at_first_object_piece'])) for r in both]
        j += [f'The amplified target increased gold-token probability in {ups}/{len(both)} measured records at the object choice. The median paired difference was {statistics.median(diffs):+.2f} percentage points (range {min(diffs):+.2f} to {max(diffs):+.2f}).','']
        majority=sum(float(r['ordinary_mixture_probability_at_first_object_piece'])>.5 and float(r['fivefold_mixture_probability_at_first_object_piece'])>.5 for r in both)
        j += [f'In {majority}/{len(both)} records the correct piece already had a strict majority of probability under both student targets. In those records the amplification changed the strength of the training preference while preserving which token ranked first.', '']
        improving=sum(float(r['fivefold_mixture_complete_source_token_log_probability'])>float(r['ordinary_mixture_complete_source_token_log_probability']) for r in signals)
        j += [f'Across the entire natural answer path, including punctuation and stop, the product of the effective target probabilities rose in {improving}/{len(signals)} records. The per-position ledger shows which other tokens lost probability. These are training-target probabilities conditioned on the verified prefix. Cold predictions below are observed generations.', '']
    j += ['## Matched work','',
          'All four student fits began with identical checkpoint bytes. The teacher and students used different initialization seeds. A/B and B/A are separate 96-update runs that reverse which record is taught first. In each run, each record received its entire verified answer 48 times. A/B and B/A results are therefore paired within order.','']
    work=[]
    for r in docs:
        cc=[x for x in costs if x['document']==r['document']]
        work.append((r['document'],r['source_complete']+'/2',len(cc),cc[0]['supervised_positions'] if cc else '—',
                     f"{float(r['source_preflight_seconds']):.2f}",f"{float(r['native_training_process_seconds']):.2f}"))
    draw(j,work,['Document','Source correct','Student fits','Positions per student','Source preflight (s)','Training process (s)'])
    if losses:
        decreases=sum(float(r['last_preupdate_mean_kl'])<float(r['first_mean_kl']) for r in losses)
        j += [f'The mean of the two KL losses on each record’s supervised path decreased from its first to last pre-update measurement in {decreases}/{len(losses)} arm/order/side combinations. Each KL uses its own arm’s targets. Cold responses determine whether those changes recovered a freely generated assignment.','']
    if tr:
        j += ['## Cold generation on the teaching wording','',
              'Entries count documents on which both generated paths exactly matched their own source reader, including stop. This diagnostic is stricter about surface text and easier about wording than the primary gate.','']
        t=[]
        keys=list(dict.fromkeys((r['arm'],r['order'],r['step']) for r in tr))
        for arm,order,step in keys:
            rr=[r for r in tr if (r['arm'],r['order'],r['step'])==(arm,order,step)]
            if len(rr)%2:continue
            ds=set(r['document'] for r in rr)
            passes=sum(all(r['exact_source_tokens']=='True' for r in rr if r['document']==d) for d in ds)
            t.append((arm,order,step,f'{passes}/{len(ds)}'))
        draw(j,t,['Arm','Order','Checkpoint','Both generated sequences matched'])
    (D/(panel+'.md')).write_text('\n'.join(j))
if __name__=='__main__':main()

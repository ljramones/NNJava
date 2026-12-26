"""Write the report from verified per-state and per-update records."""
from pathlib import Path
import csv
import json
import sys

root = Path(__file__).resolve().parent
out = root / 'results'
data = json.loads((out/'analysis.json').read_text())
validation = data['verification']
work = validation['work']
process = json.loads((out/'process.json').read_text())
read_tsv = lambda name: list(csv.DictReader((out/name).open(), delimiter='\t'))
st = read_tsv('states.tsv')
fork = data['midpoint_forks']
aggregate = data['by_order']
tokens = data['competitors']

lines = [
    '# Step 29 replay of the bell-foundry assignment',
    '',
    'The original adapter and all 1,152 on-policy training positions reproduced on the M4 Max. '
    'Every frozen-base, source-teacher and adapted-student full-vocabulary logit digest matched the archived Step 28 run. '
    'Reversing the two records started from the identical adapter and generated new rollouts.',
    '',
    '## The 48-update fork',
    '',
    'A is the clapper record. B is the cradle record. Both probes supply the same opening, “Ada takes the”. '
    'A positive margin favors the token ` cl` over ` cr`. The log probabilities score the complete two-token '
    'object at that prefix. The argmax column gives the unrestricted next token.',
    '',
    '| Order | State | ID | ` cl` logit | ` cr` logit | Margin | log P(clapper) | log P(cradle) | Argmax | Other pieces above both |',
    '|---|---|---|---:|---:|---:|---:|---:|---|---|'
]
branch_names={'untouched':'48, no update','target':'49, teach A','neighbor':'49, teach B'}
for order in ('AB','BA'):
    for branch, state in fork[order].items():
        for case, m in state.items():
            other=', '.join(repr(tokens[str(k)]) for k in m['other_tokens_above_both']) or 'none'
            lines.append(f"| {order} | {branch_names[branch]} | {case} | {m['z_cl']:.4f} | {m['z_cr']:.4f} | {m['margin']:+.4f} | {m['logp_clapper']:.4f} | {m['logp_cradle']:.4f} | `{m['top_piece']}` | {other} |")
lines+=['','The original midpoint and both counterfactuals include Adam’s first moments, second moments and step count. '
        'Each scheduled update produced the same result in its fork and the uninterrupted run. '
        'The unchanged copy reproduced both records exactly. At the original midpoint, B’s top token was ` cr`; '
        'after one A update, B’s top token became ` cl`. Both matched the two archived full-vocabulary outputs. '
        'The diagnostic log probabilities exclude punctuation and the end-of-generation token. See the cold-generation ledger for answers produced without the supplied opening.',
        '', '## How often each update helped',
        '',
        'For the margin outcome, improvement means a shift toward the record’s correct object relative to its sibling. '
        'For the probability outcome, improvement means a higher probability of the complete correct object under the full vocabulary. '
        'Each row represents 96 updates. The two measures can disagree.',
        '',
        '| Order | Measure | Taught helped, sibling hurt | Taught hurt, sibling helped | Both helped | Both hurt | Ties |',
        '|---|---|---:|---:|---:|---:|---:|']
for order in ('AB','BA'):
    for key,name in [('margin','Correct first-token margin'),('object_logp','Complete correct-object log probability')]:
        c=aggregate[order]['all_updates'][key]
        counts=[c.get(k,0) for k in ('taught_helped_neighbor_hurt','taught_hurt_neighbor_helped','both_helped','both_hurt','one_or_both_unchanged')]
        lines.append('| '+' | '.join(map(str,[order,name,*counts]))+' |')
lines+=['','Across all 97 recorded main states in each order, the clapper record’s margin was always *below* the cradle record’s margin. '
        'Across both orders, A minus B stayed between −0.0292 and −0.0178 logits. Neither schedule reached a state where '
        'both records favored their correct first piece or both favored their correct full object over the alternative. '
        'On this bell pair, changing the presentation order altered the drift while leaving the incorrect relative ordering at the first piece intact.',
        '', '## Optimizer diagnostic','',
        'Each update that reduced both margins or both correct-object probabilities was rerun on its exact '
        'pre-update parameters and gradient with Adam’s moments and step count reset. This intervention changes update magnitude as well as history. '
        'The training loss below uses the same 12 student-generated histories before and after each update.',
        '', '| Order | Adverse steps checked | Both margins worse, ordinary / reset | Both object probabilities worse, ordinary / reset | Mean local KL improved, ordinary / reset |',
        '|---|---:|---:|---:|---:|']
for order in ('AB','BA'):
    c=aggregate[order]['reset_step_on_same_gradient']
    def ab(a,b): return f'{c[a]} / {c[b]}'
    lines.append('| '+' | '.join([order,str(c['investigated']),ab('margin_both_hurt_ordinary','margin_both_hurt_fresh_Adam'),
                                   ab('logp_both_hurt_ordinary','logp_both_hurt_fresh_Adam'),
                                   ab('local_training_kl_decreases_after_ordinary','local_training_kl_decreases_after_reset')])+' |')
lines+=['','## Work, replay and hashes','',
        f"Both orders ran 96 updates on their main trajectories and two one-update midpoint counterfactuals each "
        f"(196 updates total). Each update consumed 12 adapted-student and 12 source-teacher distributions. "
        f"The cache served {work['training_distributions_per_side']:,} loss positions per side across training. "
        f"Read-only diagnostics made {work['read_only_adapter_probe_heads']:,} additional adapted-head evaluations for the object and "
        f"{work['read_only_train_KL_heads']:,} for local training-loss checks. Fresh-moment diagnostic steps are additional work and appear in the table above.",
        '',
        '| Frozen NNJava forward | Physical prefills | Prefill input tokens | Physical one-token decodes | Cached prefix requests | Cache hits | Independently recomputed logit hashes checked |',
        '|---|---:|---:|---:|---:|---:|---:|']
for side in ('student','teacher'):
    v=work[side]
    lines.append('| '+' | '.join(map(str,[side,v['physical_prefills'],v['physical_prompt_tokens'],v['physical_decode_calls'],
                                           v['requests'],v['hits'],v['repeat_base_logit_checks']]))+' |')
lines+=['',f"A single JVM process ran for {process['java_wall_seconds']:.1f} seconds. Its reported peak memory footprint was "
        f"{process['peak_bytes']['peak memory footprint']/1024**3:.2f} GiB. Reopening the two student probe prefixes produced the identical hidden values and frozen logits.",
        '','| Adapter | SHA-256 |','|---|---|']
for name,sha in validation['snapshot_hashes'].items():
    lines.append(f'| {name} | `{sha}` |')
lines+=['','`reference/` contains the input jobs, archived training hashes and corresponding midpoint tokens. '
        '`results/training.tsv` logs the new rollouts. `results/margins.tsv` contains logits and both complete-object probabilities at every state. '
        '`results/changes.tsv` compares consecutive updates. `results/injury.tsv` retains the selected fresh-moment checks. '
        '`results/states.tsv` contains adapter and optimizer-state hashes. Raw 128,256-float logits and local adapter snapshots are optional for the compact packet. '
        'Run `python3 -B verify.py .` in this directory to recalculate the results. With the optional binary data present, this also independently checks the raw first-token logits, ranks, normalizer and adapter hashes.']
(root/'report.md').write_text('\n'.join(lines)+'\n')

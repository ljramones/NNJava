"""Render the preregistered checkpoints and actual work without pooling repeated orders as independent."""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def render():
    m=read(R/'audit/measurements.json')
    out=[]
    completed=read(R/'control/hardware-complete.json')
    for mode in ('fixed','live'):
        pairs=completed[f'{mode}_pairs']
        if not pairs:continue
        root=R/'data/results'/mode
        rows=read(root/'scores.json')
        bykey={(r['pair'],r['schedule'],r['order'],r['step']):r['summary'] for r in rows}
        out.extend([f'## {mode.title()} trajectories','',
          'Cells give the number of correct complete assignments out of two siblings, from source-free generations on unseen wording. A value of 2 solves the pair. A/B and B/A reuse the same document. The first row is the shared, untouched parent.','',
          '| Schedule | Order | Adam steps | '+' | '.join(pairs)+' | Fresh pairs solved |',
          '|---|---|---:|'+'---:|'*(len(pairs)+1)])
        for step in (0,48,96):
            arms=[('start','common')] if step==0 else [(s,o) for s in ['alternating','joint'] for o in ['AB','BA']]
            for s,o in arms:
                raw=[bykey[p,s,o,step]['test']['complete_items'] for p in pairs]
                n=sum(x==2 for p,x in zip(pairs,raw) if p!='bell')
                out.append('| '+' | '.join([s,o,str(step),*map(str,raw),f'{n}/{len(pairs)-1}' if len(pairs)>1 else '—'])+' |')
        if len(pairs)>1:
            out += ['','Final checkpoints on the four new documents. There are eight assignments and 24 retention evaluations per row. Each document reuses the same six unrelated questions.','',
                    '| Schedule | Order | Teaching pairs | Held-out pairs | Correct worker | Correct object | Whole assignment | Natural stop | Retention |',
                    '|---|---|---:|---:|---:|---:|---:|---:|---:|']
            for s,o in [('start','common')]+[(s,o) for s in ('alternating','joint') for o in ('AB','BA')]:
                z=m[mode]['cold_results'][f'fresh/{s}/{o}/{0 if s=="start" else 96}']
                h=z['test'];t=z['teach'];ret=z['retention']
                out.append(f"| {s} | {o} | {t['complete_pairs']}/4 | {h['complete_pairs']}/4 | {h['correct_worker']}/8 | {h['correct_object']}/8 | {h['correct']}/8 | {h['eog']}/8 | {ret['correct']}/24 |")
            d=read(root/'contrasts.json')['test-96']['paired_stats']
            out.extend(['',f"Paired document effects (joint minus alternating, averaged over orders) were {d['document_effects']}. The exact two-sided sign-flip p was {d['exact_two_sided_p']:.3f} across {d['n_permutations']} patterns. The paired-document bootstrap interval was {d['exact_empirical_bootstrap_interval_95']}, and leave-one-document-out means ranged from {min(d['leave_one_out']):.3f} to {max(d['leave_one_out']):.3f}. An empirical interval can collapse when every observed difference is identical. Four documents limit generalization."])
        p=m[mode];checks=p['counts'];train=p['fit_forwards'];ev=p['cold_forwards'];feat=p['auxiliary_feature_forwards']
        out.extend(['',
            f"The {mode} comparison performed {checks['total_optimizer_steps']:,} Adam steps and {checks['total_loss_terms']:,} loss-bearing positions. There were {checks['actual_cold_answers']} independently generated cold answers including the shared starts. The training JVMs ran for {p['elapsed_seconds']['train']:.1f} s in total and the evaluation JVMs for {p['elapsed_seconds']['cold']:.1f} s. Peak process memory footprint was {p['max_peak_bytes']/2**30:.2f} GiB.",'',
            '| Phase | Student prefills | Student prefill tokens | Student decodes | Teacher prefills | Teacher prefill tokens | Teacher decodes | Hidden reads |',
            '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for name,v in [('Fit',train),('Cold generations',ev),('Additional forced-prefix feature captures',feat)]:
            out.append('| '+' | '.join([name,*[f'{v[k]:,}' for k in ('student_prefills','student_input_tokens','student_decode_calls','teacher_prefills','teacher_input_tokens','teacher_decode_calls','hidden_downloads')]])+' |')
        out.append('')
    (R/'handoff/checkpoint-tables.md').write_text('# Cold results and work by training schedule\n\n'+'\n'.join(out).rstrip()+'\n')
if __name__=='__main__':render()

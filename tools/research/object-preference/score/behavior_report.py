"""Render documentation from the frozen scores; reports do not affect decisions."""
import argparse
from collections import Counter
from pathlib import Path
from analyze import VIEWS, read, rows

def report(root,d):
    decision=read(d/'decision.json'); curves=read(d/'curves.json')
    bell=decision['scope']=='bell-development-only'
    n=decision['n_independent']; cohort='bell development pair' if bell else 'eight fresh development pairs'
    forced=rows(d/'forced-vs-kl.jsonl');stages=read(d/'failure-stage.json');docs=rows(d/'document-results.jsonl')
    lines=[f'# Cold answers on the {cohort}', '',
        f'The strict whole-document endpoint requires two correct assignments on each clear wording and each list order. There are {n} independent document pairs in this table. The no-list readout is separate.',
        '', '| Arm | Order | Updates | All four listed conditions | Teaching | Clear 1 | Clear 1, reversed | Clear 2 | Clear 2, reversed | No list | Unrelated |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in curves:
        vs=[len(c['views'][t]['solved']) for t in VIEWS]
        ret='—' if c['arm']=='teacher' else f"{c['retention_correct']}/{6*n}"
        lines.append('| '+' | '.join([c['arm'],c['order'],str(c['step']),f"{len(c['solved'])}/{n}",*[f'{v}/{n}' for v in vs],ret])+' |')
    lines+=['','Each row below averages no records: each score is the sum of the object tokens’ conditional log probabilities up to and including the period. Positive margins favor the correct full spelling.','',
          '| Document | Order | ID | KL correct | KL foil | Preference correct | Preference foil | Preference first-piece margin | Preference full margin |',
          '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in sorted(forced,key=lambda x:(x['pair'],x['order'],x['side'])):
        if r['sample']=='standard' and r['candidate_step']==96 and r['template']=='teaching':
            order=['baseline_full_correct_logp','baseline_full_alternative_logp','candidate_full_correct_logp','candidate_full_alternative_logp','candidate_first_margin','candidate_full_margin']
            lines.append('| '+' | '.join([r['pair'],r['order'],r['side'],*[f'{r[k]:.5f}' for k in order]])+' |')
    if bell:
        lines+=['','## Final free generations on the teaching and unlisted questions','',
                '| Arm | Order | Question | Correct-object A answer | Correct-object B answer | Complete pair |','|---|---|---|---|---|---|']
        for x in docs:
            if x['sample']!='standard' or x['step'] not in (0,96):continue
            for t in ('teaching','no_list'):
                v=x['views'][t]
                val=lambda s:s.replace('|',r'\|').replace('\n',' / ')
                lines.append('| '+' | '.join([x['arm'],x['order'],t,val(v['answers']['a']),val(v['answers']['b']),str(v['complete'])])+' |')
    (d/'behavior.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--bell-only',action='store_true');ap.add_argument('--out',type=Path)
    a=ap.parse_args();report(a.root,a.out or a.root/'score'/('results-bell' if a.bell_only else 'results'))

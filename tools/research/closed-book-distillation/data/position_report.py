"""Create per-arm teaching-position ledgers once the model process exits successfully."""
import argparse
import json
from pathlib import Path
from classify_positions import run

def summarize(root,require_all):
    full={}
    audit=root/'data/observed'; audit.mkdir(exist_ok=True)
    for arm in ('ordinary','first','adaptive'):
        phase='train-'+arm
        completions=sorted((root/'control/queue').glob('*-'+phase+'.done.json'))
        if not completions or json.loads(completions[-1].read_text())['exit']!=0:
            if require_all:raise RuntimeError(f'{phase} missing successful completion')
            continue
        out=audit/(phase+'-positions.json')
        rep=run(root/'runs'/phase/'positions.jsonl',out)
        ledger=[json.loads(s) for s in (root/'runs'/phase/'answers.jsonl').read_text().splitlines()]
        assert rep['positions']==sum(x['loss_positions'] for x in ledger)
        assert rep['selected'].get('source',0)==sum(x['teacher_selections'] for x in ledger)
        rows=rep['categories']
        c=lambda category,selected,v=None: sum(x['positions'] for x in rows if x['selected']==selected and x['category'] in category and (v is None or x['lexical_relation_to_expected_value']==v))
        facts={'object','person','color'}
        full[arm]=dict(positions=rep['positions'],teacher_forward_positions=rep['positions'],
            teacher_selected=rep['selected'].get('source',0),teacher_at_known_factual_words=c(facts,'source'),
            teacher_at_expected_value_words=c(facts,'source','expected'),teacher_at_other_lexical_values=c(facts,'source','different_value')+c(facts,'source','outside_requested_role'),
            teacher_at_ordinary_text=c({'ordinary'},'source'),teacher_at_termination=c({'termination'},'source'),
            student_at_known_factual_words=c(facts,'student'),student_at_expected_value_words=c(facts,'student','expected'))
        assert full[arm]['teacher_selected']==sum(full[arm][k] for k in ('teacher_at_known_factual_words','teacher_at_ordinary_text','teacher_at_termination'))
    if full:(audit/'positions-summary.json').write_text(json.dumps(full,indent=2)+'\n')
    return full
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--all',action='store_true');args=ap.parse_args();print(json.dumps(summarize(args.root,args.all)))

"""Select qualification pairs using only the recorded teaching and support outputs."""
import argparse
import json
from pathlib import Path
from grade import analyze,rows,save
from fixture import dump
ROOT=Path(__file__).resolve().parent
def main(parent,source,out):
    out.mkdir(exist_ok=True,parents=True)
    keys=rows(ROOT/'qual/baseline-keys.jsonl')
    preds=rows(parent);teachers=rows(source)
    p=analyze(keys,preds);s=analyze(keys,teachers)
    save(out/'baseline-parent.json',p);save(out/'baseline-source.json',s)
    by={(v['document_pair'],v['task'],v['side'],v['view']):v for v in p['items']}
    sy={(v['document_pair'],v['task'],v['side'],v['view']):v for v in s['items']}
    source_raw={v['id']:v for v in teachers}
    selection={}
    for task in ('short','two'):
        eligible=[]
        ledger=[]
        for pair in sorted({r['document_pair'] for r in p['items'] if r['document_pair']}):
            for side,other in [('a','b'),('b','a')]:
                base=by[pair,task,side,'teach'];label=sy[pair,task,side,'teach']
                ref=source_raw[label['id']]
                fixed=all(sy[pair,task,v,render]['correct'] for v in 'ab' for render in ('teach','support'))
                observed=base['fields_correct']==[False] if task=='short' else base['fields_correct']==[True,False] and base['ordered']
                end=ref['stop']=='eog' and len(ref['emitted_ids'])>=3 if task=='short' else True
                neighbor=by[pair,task,other,'teach']['correct']
                row=dict(pair=pair,side=side,target=base['id'],teacher_both_renderings_both_sides=fixed,
                         observed_failure=bool(observed),multitoken_terminal_check=end,neighbor_parent_was_correct=neighbor,
                         eligible=bool(fixed and observed and end),source_trajectory=ref['emitted_ids'])
                ledger.append(row)
                if row['eligible']:eligible.append(row)
        eligible.sort(key=lambda r:(not r['neighbor_parent_was_correct'],r['pair'],r['side']))
        chosen=eligible[0] if eligible else None
        selection[task]=dict(chosen=chosen,candidates=ledger)
        if chosen is None:continue
        d=out/task;d.mkdir(exist_ok=True)
        def pick(view):
            prompts=rows(ROOT/f'qual/{view}.jsonl');keys=rows(ROOT/f'qual/{view}-keys.jsonl')
            keep=lambda t: t['task']==task and t['document_pair']==chosen['pair']
            ids={k['id'] for k in keys if keep(k)}
            return [r for r in prompts if r['id'] in ids],[k for k in keys if keep(k)]
        train,kt=pick('teach');test,kp=pick('test')
        joint=[r for r in rows(ROOT/'qual/test.jsonl') if r['format']=='retention']
        ku=[r for r in rows(ROOT/'qual/test-keys.jsonl') if r['task']=='retention']
        dump(d/'teach.jsonl',train);dump(d/'target.jsonl',[r for r in train if r['id']==chosen['target']])
        dump(d/'eval.jsonl',[dict(r,source='') for r in train+test+joint]);dump(d/'eval-keys.jsonl',kt+kp+ku)
        dump(d/'support.jsonl',pick('support')[0]);dump(d/'support-keys.jsonl',pick('support')[1])
    save(out/'selection.json',selection)
    print({k:(v['chosen']['target'] if v['chosen'] else None) for k,v in selection.items()})
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for v in ('parent','source','out'):parser.add_argument('--'+v,type=Path,required=True)
    a=parser.parse_args();main(a.parent,a.source,a.out)

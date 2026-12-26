"""Summarize which stage first missed each wording, while retaining both teacher controls."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
VIEWS=('teaching','listed','listed_rev','no_list')
ARMS=('source','teacher1','teacher5','ordinary','fivefold')
def truth(b):return b=='True'
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def main(stage):
    out=HERE/stage; verdict=json.loads((out/'verdict.json').read_text())
    with (out/'pair-answers.csv').open() as f:r=list(csv.DictReader(f))
    table={}
    for x in r:
        if x['arm'] not in ARMS or x['arm'] in ('ordinary','fivefold') and int(x['step'])!=96:continue
        key=(x['doc'],x['arm'],x['order'] if x['arm'] in ('ordinary','fivefold') else 'shared',x['wording'])
        assert key not in table
        table[key]=truth(x['both_correct'])
    by=[]
    for doc in verdict['document_ids']:
        for view in VIEWS:
            for order in ('AB','BA'):
                sr=verdict['source_teaching_pass'][doc]
                state={arm:table.get((doc,arm,order if arm in ('ordinary','fivefold') else 'shared',view)) for arm in ARMS}
                if not sr: category='source teaching failure: no fit'
                elif not state['source']: category='source-present evaluation missed'
                elif not state['teacher5']: category='paired teacher missed'
                elif not state['fivefold']:category='paired teacher passed, student missed'
                else:category='source, paired teacher and student passed'
                by.append(dict(doc=doc,order=order,wording=view,source_teaching_pass=sr,**state,first_failed_observed_stage=category))
    write(out/'stage-chain.csv',by)
    # Report unique documents per teacher, not one per student order.
    summary=[]
    for view in VIEWS:
        for arm in ARMS:
            for order in (('AB','BA') if arm in ('ordinary','fivefold') else ('shared',)):
                cells=[v for (doc,a,o,w),v in table.items() if (a,o,w)==(arm,order,view)]
                summary.append(dict(wording=view,arm=arm,order=order,documents_passing=sum(cells),documents_measured=len(cells),documents_assigned=len(verdict['document_ids'])))
    write(out/'wording-totals.csv',summary)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['development','reserved']);main(ap.parse_args().stage)

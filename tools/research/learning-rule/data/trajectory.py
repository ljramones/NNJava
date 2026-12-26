"""Descriptive qualification trajectories; the original fixed gate uses only final scores."""
import json
import argparse
from pathlib import Path
from grade import analyze,rows,save
ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent/'runs'
ARMS={'diag-coverage':('short','cold-coverage'),'diag-early':('short','cold-early'),'fix-short':('short','cold-short'),'fix-two':('two','cold-two')}
def read(path):return json.loads(path.read_text())
def summarize(target, ledger):
    tests=[k for k in ledger['items'] if k['document_pair'] is not None]
    tp=target.replace('-teach','-test')
    target_t=next(r for r in tests if r['id']==target)
    neighbor=next(r for r in tests if r['document_pair']==target_t['document_pair'] and r['side']!=target_t['side'] and r['view']=='test')
    result=dict(teach_pair=next(p['complete'] for p in ledger['pairs'] if p['view']=='teach'),
        test_pair=next(p['complete'] for p in ledger['pairs'] if p['view']=='test'),
        taught_target=target_t['correct'],taught_target_fields=target_t['fields_correct'],
        heldout_target=next(r['correct'] for r in tests if r['id']==tp),
        heldout_target_fields=next(r['fields_correct'] for r in tests if r['id']==tp),
        heldout_neighbor=neighbor['correct'],heldout_neighbor_fields=neighbor['fields_correct'],
        retention_correct=ledger['retention_correct'],retention_total=len(ledger['retention']),
        observed_eog=sum(r['eog'] for r in tests))
    return result
def run():
    result={}
    for fit,(task,cold) in ARMS.items():
        sel=read(ROOT/'selected/selection.json')[task]['chosen'];target=sel['target']
        keys=rows(ROOT/'selected'/task/'eval-keys.jsonl')
        training=rows(RUNS/fit/'answers.jsonl');count=len(training);assert count%2==0
        arms={}
        for label,run,n in [('start','qual-test-'+task,0),('mid','mid-'+fit,count//2),('end',cold,count)]:
            complete=read(RUNS/run/'complete.json');assert complete['exit']==0
            vals=analyze(keys,rows(RUNS/run/'answers.jsonl'))
            arms[label]=dict(updates=n,loss_positions=sum(int(a['loss_positions']) for a in training[:n]),**summarize(target,vals))
        result[fit]=arms
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);save(p.parse_args().out,run())

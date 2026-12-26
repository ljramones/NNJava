"""Collect auditable numerical evidence into a compact attachment after the locked hardware stages."""
import argparse,csv,json,shutil
from pathlib import Path
from score_panel import table
from trace_scores import TARGET

def allrows(p):
    with p.open() as f:return list(csv.DictReader(f))
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
def collect(root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    for leaf in ['report.md','scores/summary.json','scores/metrics.csv','scores/previous-hashes.json','scores-fresh/summary.json','scores-fresh/metrics.csv',
                 'error-mass.csv','same-token-control.csv','logit-interpolation.csv','archive-direction/directions.csv','embedding-seed/comparison.csv','trace-ready.json','trace-scores/controls.csv',
                 'trace-scores/head-comparisons.csv','trace-scores/normalization.csv','trace-scores/layer-space.csv','trace-scores/receipt.json',
                 'batch-trigger.json','margin-by-layer.csv','chunk-reverse.csv','native-variants.txt','intervention-scores.csv','local-replay/by-role.csv','local-replay/local-errors.csv','local-replay/receipt.json','chunk-comparisons.csv']:
        if (root/leaf).is_file():copy(root/leaf,dest/leaf)
    for leaf in ['scores-wide/summary.json','scores-wide/metrics.csv','scores-wide-fresh/summary.json','scores-wide-fresh/metrics.csv']:
        if (root/leaf).is_file():copy(root/leaf,dest/leaf)
    for doc,tpos in TARGET.items():
        for arm in ['native','nn']:
            tr=root/f'{arm}-trace'/doc/'trace'
            if (tr/'index.csv').exists():copy(tr/'index.csv',dest/f'{arm}-layers-{doc}.csv')
    rr=allrows(root/'trace-scores/layer-space.csv')
    order=['embd','attn_norm-0','project-Qcur-0','project-Kcur-0','project-Vcur-0','rope-Qcur-0','rope-Kcur-0','attention-0','ffn_inp-0','ffn_norm-0','ffn_up-0','ffn_swiglu-0',
           *['l_out-'+str(i) for i in (0,1,3,7,15,23,27,30,31)],'result_norm']
    summary=[dict(document=r['document'],position=r['position'],role=stage,relative_l2=r['relative_l2'],max_abs=r['max_abs']) for stage in order for r in rr if r['role']==stage]
    table(dest/'layer-checkpoints.csv',summary)
    # Include IDs and the full native screening marginals so the independent selection can be checked without a model.
    for n in ('tokens.csv','margins.csv','logits.csv'):copy(root/'native-fresh/estuary'/n,dest/'estuary'/n)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();collect(a.root,a.dest)

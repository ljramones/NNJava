"""Summarize the local operator accuracy for the two failed rows and their matched passing controls."""
from pathlib import Path
import csv,sys,statistics
from score_panel import table
d=Path(sys.argv[1]);rows=list(csv.DictReader((d/'local-replay/local-errors.csv').open()))
families={
 'proj_qkv':{'project-Qcur','project-Kcur','project-Vcur'},
 'attention_out_residual':{'ffn_inp'},'ffn_up':{'ffn_up'},'ffn_gate_silu_product':{'ffn_swiglu'},'ffn_down_residual':{'l_out'},
 'normalization':{'attn_norm','ffn_norm'},'rotary':{'rope-Qcur','rope-Kcur'}}
out=[]
for category,roles in families.items():
 for subset in ['target','control','all']:
    rr=[r for r in rows if r['stage'].rsplit('-',1)[0] in roles and (subset=='all' or (r['position']=='63')==(subset=='control'))]
    if not rr:continue
    R=dict(role=category,positions=subset,cells=len(rr)); fields=['native_operator_error_relative','packed_operator_error_relative','local_l2_over_native_output']
    for k in fields:
        xs=[float(v[k]) for v in rr];R[k+'_median']=statistics.median(xs);R[k+'_max']=max(xs)
    out.append(R)
table(d/'local-replay/by-role.csv',out)

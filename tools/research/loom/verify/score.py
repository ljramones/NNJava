"""Score every retained scalar against the frozen, reference-calibrated limits."""
import csv,json,os,sys
from pathlib import Path
import numpy as np
R=Path(os.environ['LOOM_ROOT']);results=R/'results';out=Path(sys.argv[1])
def vec(p,k):return np.fromfile(p/(k+'.f32'),dtype='<f4')
def metrics(a,b):
    a=a.astype('float64');b=b.astype('float64')
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise AssertionError('invalid full vectors')
    d=a-b;return np.max(np.abs(d)),np.linalg.norm(d)/max(1e-20,np.linalg.norm(a))
def write_csv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
g=json.loads((results/'calibrate-mps/latest/gates.json').read_text());ref=results/'oracle/latest'
from branch_controls import run
run(os.environ['LOOM_MODEL'],list(map(int,(ref/'ids.txt').read_text().split())),out)
full=[];layers=[]
def check(device,case,reference,actual,gate):
    a=reference.reshape(-1,50304);b=actual.reshape(-1,50304)
    assert a.shape==b.shape
    for i,(x,y) in enumerate(zip(a,b)):
        maxerr,relative=metrics(x,y);top=np.argpartition(x,-2)[-2:];margin=np.ptp(x[top]);same=x.argmax()==y.argmax()
        passed=bool(maxerr<=gate['max_abs'] and relative<=gate['rel_l2'] and (same or margin<=2*maxerr))
        full.append(dict(device=device,case=case,row=i,values=len(x),max_abs=float(maxerr),rel_l2=float(relative),
                         margin=float(margin),top_equal=bool(same),bit_identical=np.array_equal(x,y),passed=passed))
for device in ('cpu','mps'):
    d=results/('java-'+device)/'latest';gate=g[device+'_gate']
    for name in ('shift','read_q','read_k','read_v','read_o','layer_x','layer_m'):
        a,b=vec(ref,name),vec(d,name);absval,l2=metrics(a,b);limit=max(.04,.015*float(np.abs(a).max()))
        layers.append(dict(device=device,stage=name,elements=len(a),abs_limit=limit,max_abs=float(absval),rel_l2=float(l2),
                           identical=np.array_equal(a,b),passed=bool(absval<=limit and l2<=.015)))
    for case in ('short','long','fork','parent_after_fork','position0'):check(device,'author-'+case,vec(ref,case),vec(d,case),gate)
    check(device,'short-resume',vec(ref,'short').reshape(5,-1)[3:],vec(d,'chunk'),gate)
    for name in ('chunk','parent_after_fork','fork'):
        check(device,'matched-author-branch-'+name,vec(out,'author-matched-'+name),vec(d,name),gate)
    long=np.concatenate([vec(d,n) for n in ('chunkHead','chunkMiddle','chunkLate','chunkEnd')])
    check(device,'author-long-resume',vec(ref,'long'),long,gate)
    check(device,'author-cpu-matched-chunks',vec(ref,'long_chunk'),long,gate)
    if device=='mps':
        matched=results/'calibrate-mps/latest'
        check(device,'matched-author-mps-long',vec(matched,'long'),vec(d,'long'),gate)
        check(device,'matched-author-mps-chunks',vec(matched,'long_chunk'),long,gate)
        check(device,'explicit-full-replay-vs-java-full',vec(d,'long'),vec(d,'on_demand_full_replay'),
              {'max_abs':0.,'rel_l2':0.})
    check(device,'java-incremental-vs-full',vec(d,'long'),long,gate)
    check(device,'fork-identical-final',vec(d,'chunkEnd'),vec(d,'unchangedFork'),{'max_abs':0.,'rel_l2':0.})
    if device=='mps':check(device,'matched-author-mps-short',vec(results/'calibrate-mps/latest','original-mps'),vec(d,'short'),gate)
write_csv(out/'logits.csv',full);write_csv(out/'layer.csv',layers)
res={'full_vectors':len(full),'passed_full':sum(int(x['passed']) for x in full),'layers':len(layers),'passed_layers':sum(int(x['passed']) for x in layers),'gates':g}
(out/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
print(res,flush=True)
if res['full_vectors']!=res['passed_full'] or res['layers']!=res['passed_layers']:
    print([x for x in full+layers if not x['passed']][:15],flush=True);sys.exit(2)

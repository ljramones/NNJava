"""Use hash-verified, historic policies only. Calibration never updates a parameter."""
import hashlib,json,sys,collections
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent
old=(r.parent/'reference/step25') if (r.parent/'reference/step25').is_dir() else Path('/private/tmp/nnjava-step25-v2')
sys.path.insert(0,str(old/'policy'))
import core as c
def save(name,obj): (r/name).write_text(json.dumps(obj,indent=2,default=lambda v:v.item())+'\n')
acts=['q4_d2','q4_d4','q4_d8'];bank=c.Bank()
old_results=old/'policy/results';z=c.load(old_results/'frozen-training.json')
expected=c.load(old_results/'forced-development-rule-controls.json')[0]['matched_rule_weight_checks']
# Recover the prior experiment's forced-control vector before evaluating any new targets.
# The historic ledger saved its SHA but did not serialize the vector.
if sys.argv[1]=='freeze':
    parent=c.Head.restore(c.load(old_results/'parent.weights.json'))
    ex=c.train_rows(c.DB('train',acts),z['revision_problem_groups'][0],bank)
    fixed={}
    for rule in ('r0','r2'):
        h=parent.clone()
        c.fit_rule(h,ex,rule,z['fit_epochs']['round'])
        checksum=hashlib.sha256(np.array(h.w,dtype='<f8').tobytes()).hexdigest()
        assert checksum==expected[rule]['weights_sha256']
        fixed[rule]={'sha256':checksum,'w':h.w.tolist()}
    save('fixed-controls.json',fixed)
    sys.exit()
fixed=c.load(r/'fixed-controls.json');policies={}
for a in ('r0','r2'):
    w=np.array(fixed[a]['w'],dtype='<f8')
    assert hashlib.sha256(w.tobytes()).hexdigest()==fixed[a]['sha256']==expected[a]['weights_sha256']
    policies[a]=c.Head(len(w)); policies[a].w=w
c.DATA=r;c.MODEL=r/'results'
d=c.DB('calibration',acts);budget=z['trial_budget']
entries=[]
for prob in d.problems:
    ids=d.ids(prob,'test')
    case=d.items[ids[0]];diag=d.diagnosis(prob)
    counts={a:int(round(2*d.stats(ids,a)[0])) for a in acts}
    contestants={**policies,'always-try-eight':['q4_d8','q4_d4','q4_d2']}
    matches={}
    for policy,h in contestants.items():
        row=c.eval_one(d,prob,h,bank,budget)
        matches[policy]=dict(first=row['first'],selected=row['selected'],pairs=int(round(2*row['held'][0])),pass_tokens=row['work']['pass_tokens'])
    entries.append(dict(problem=prob,fold=case['fold'],family=case['family'],task=case['task'],difficulty=case['difficulty'],pattern='damage-visible' if diag[2]>0 else 'damage-unseen',support_diagnosis=diag.tolist(),fixed=counts,rules=matches))
folds={}
for fold in ['A','B']:
    f=[e for e in entries if e['fold']==fold]
    groups={}
    for pat in ['damage-visible','damage-unseen']:
        group=[e for e in f if e['pattern']==pat]
        groups[pat]=dict(n=len(group),r0_pairs=sum(x['rules']['r0']['pairs'] for x in group),r2_pairs=sum(x['rules']['r2']['pairs'] for x in group))
    folds[fold]=groups
directions=[[np.sign(x['r2_pairs']-x['r0_pairs']) for x in dct.values()] for dct in folds.values()]
recoverable=sum(max(e['fixed'].values())>e['fixed']['q4_d4'] for e in entries)
summary={a:sum(e['fixed'][a] for e in entries) for a in acts};summary['hindsight_one_depth_per_problem']=sum(max(e['fixed'].values()) for e in entries)
save('calibration-score.json',dict(n_problems=len(entries),test_pairs=2*len(entries),depth_pairs=summary,problems_with_recoverable_pairs=recoverable,rule_complete_pairs={a:sum(e['rules'][a]['pairs'] for e in entries) for a in contestants},by_fold=folds,gate=bool(recoverable>=2 and directions[0]==directions[1] and set(directions[0])=={-1,1}),rows=entries))

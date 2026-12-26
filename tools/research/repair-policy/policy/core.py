from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

HOME = Path(__file__).resolve().parent
DATA = HOME.parent/'data'
MODEL = HOME.parent/'model'/'results'
BASE = 'q4_d4'
ORIG = 'bf16_d4'
SEED = 250126
DIAGNOSTICS = ['e_base_good','e_base_bad','e_quant_damage','e_intrinsic','e_tie','e_confident','e_feedback_win','e_feedback_loss','e_restore','e_orders']

def load(p):
    return json.loads(Path(p).read_text())

def save(p, obj):
    Path(p).write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False, default=lambda x: x.item())+'\n')

def rows(path):
    with Path(path).open() as f:
        return [json.loads(x) for x in f if x.strip()]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def addlog(path, obj):
    with Path(path).open('a') as f:
        f.write(json.dumps(obj,sort_keys=True,allow_nan=False,default=lambda x:x.item())+'\n')

class DB:
    def __init__(self, split, actions):
        self.split=split
        self.actions=list(actions)
        data=rows(DATA/(split+'.jsonl'))
        self.items={row['id']:row for row in data}
        assert len(data)==len(self.items)
        self.pred={}
        for action in [*actions,ORIG]:
            preds=rows(MODEL/split/(action+'.jsonl'))
            self.pred[action]={r['id']:r for r in preds if r['id'] in self.items}
            assert all(i in self.pred[action] for i in self.items),(action,split)
        self.part=collections.defaultdict(lambda: collections.defaultdict(list))
        self.family={}
        self.pairs=collections.defaultdict(list)
        for r in data:
            self.part[r['problem']][r['partition']].append(r['id'])
            self.family[r['problem']]=r['family']
            self.pairs[r['pair_id']].append(r['id'])
        self.problems=sorted(self.part)

    def ids(self,p,part):
        return self.part[p][part]

    def stats(self,ids,action):
        correct, choices, margins, paired=[],[],[],{}
        for i in ids:
            raw=self.pred[action][i]
            ok=bool(raw['correct'])
            correct.append(ok)
            choices.append(raw['choice_correct'])
            margins.append(raw['margin'])
            paired.setdefault(self.items[i]['pair_id'],[]).append(ok)
        assert all(len(v)==2 for v in paired.values())
        return (sum(all(v) for v in paired.values())/len(paired),float(np.mean(correct)),float(np.mean(choices)),float(np.mean(margins)))

    def cost(self,ids,action):
        r=[self.pred[action][i] for i in ids]
        tokens=sum(int(v['prompt_tokens'])+int(v['new_tokens']) for v in r)
        passes=int(action.split('_d')[1])
        return dict(tokens=tokens,pass_tokens=sum(int(v['work_token_passes']) for v in r),greedy_evaluations=sum(v['new_tokens'] for v in r),examples=len(ids))

    def pair_class(self,ids):
        a,b=self.stats(ids,BASE)[0],self.stats(ids,ORIG)[0]
        if a==0 and b==1: return 'quantization_failure'
        if a==0 and b==0: return 'original_failure'
        return 'succeeded'

    def diagnosis(self,p,prior=None,part='support'):
        ids=self.ids(p,part)
        base=self.stats(ids,BASE)
        pairs=sorted({self.items[i]['pair_id'] for i in ids})
        counts=collections.Counter(self.pair_class(self.pairs[k]) for k in pairs)
        q=counts['quantization_failure']/len(pairs)
        intrinsic=counts['original_failure']/len(pairs)
        mar=[self.pred[BASE][i]['margin'] for i in ids]
        gain=loss=0.0
        if prior is not None:
            trial=self.stats(ids,prior)
            gain=float(trial>base)
            loss=float(trial<=base)
        return np.array([base[0],1-base[0],q,intrinsic,np.mean(np.abs(mar)<0.5),np.mean(np.array(mar)>1),gain,loss,q, min(q+intrinsic,1)*float(len(self.actions)>3)])

class Bank:
    def __init__(self,path=MODEL/'features.json'):
        items=load(path)
        ids=sorted(items)
        mat=np.array([items[i] for i in ids],dtype=float)
        assert mat.ndim==2 and mat.shape[1]>=8
        mat-=mat.mean(axis=0)
        dims=min(12,mat.shape[1],len(ids)-1)
        # Fixed, unsupervised basis learned from description strings only.
        _,_,v=np.linalg.svd(mat,full_matrices=False)
        for axis in v:
            if axis[np.argmax(np.abs(axis))]<0: axis*=-1
        mat=mat@v[:dims].T
        mat/=np.maximum(np.linalg.norm(mat,axis=1,keepdims=True),1e-12)
        self.vec=dict(zip(ids,mat))
        self.diagnostics=np.stack([self.vec[key] for key in DIAGNOSTICS])
    def feature(self,evidence,action,kind):
        actionvec=self.vec[action]
        diag=np.asarray(evidence)@self.diagnostics/max(1.0,float(np.sum(evidence)))
        dvec=self.vec['kind_'+kind]
        return np.r_[1.0,actionvec,diag,np.outer(actionvec,diag).ravel(),actionvec*dvec,
                     np.outer(actionvec,dvec[:4]).ravel(),float(kind=='rule')]

class Head:
    def __init__(self,dim):
        self.w=np.zeros(dim,dtype=float)
        self.m=self.w.copy()
        self.v=self.w.copy()
        self.n=0
    def clone(self):
        other=Head(len(self.w)); other.w=self.w.copy();other.m=self.m.copy();other.v=self.v.copy();other.n=self.n
        return other
    def checkpoint(self):
        return dict(w=self.w.tolist(),m=self.m.tolist(),v=self.v.tolist(),n=self.n)
    @classmethod
    def restore(cls,chk):
        a=cls(len(chk['w']));a.w=np.asarray(chk['w']);a.m=np.asarray(chk['m']);a.v=np.asarray(chk['v']);a.n=chk['n'];return a
    def score(self,bank,e,action,kind):
        return float(bank.feature(e,action,kind)@self.w)
    def ranked(self,bank,e,menu,kind):
        scores={a:self.score(bank,e,a,kind) for a in menu}
        return sorted(menu,key=lambda a:(-scores[a],a)), scores
    def fit(self,x,y,s,epochs):
        x=np.asarray(x); y=np.asarray(y); s=np.asarray(s)
        assert len(x)==len(y)==len(s) and len(x) and np.all(np.isfinite(y))
        weights=s/s.sum()
        t=time.perf_counter()
        for _ in range(epochs):
            err=x@self.w-y
            g=x.T@(weights*err)+0.002*self.w
            self.n+=1
            self.m=.90*self.m+.1*g
            self.v=.995*self.v+.005*g*g
            self.w-=.012*self.m/(1-.90**self.n)/(np.sqrt(self.v/(1-.995**self.n))+1e-8)
        return time.perf_counter()-t

@dataclasses.dataclass
class Example:
    x: np.ndarray
    final: float
    omit: float | None
    category: str
    problem: str
    signal_id: str
    work: int
    replay: int

def train_rows(db,ps,bank,part='test',e_part='support'):
    ex=[]
    for p in ps:
        ids=db.ids(p,part)
        for pair in sorted({db.items[i]['pair_id'] for i in ids}):
            q=db.pairs[pair]; cls=db.pair_class(q)
            e=db.diagnosis(p,part=e_part)
            diagnosis_ids=db.ids(p,e_part)
            main_cost=sum(db.cost(ids,a)['pass_tokens'] for ids in (diagnosis_ids,q) for a in (BASE,ORIG))
            for a in db.actions:
                y=db.stats(q,a)[0]
                x=bank.feature(e,a,'repair')
                ex.append(Example(x,y,None,cls,p,f'{pair}/single/{a}',main_cost+db.cost(q,a)['pass_tokens'],0))
                # Transcript of a valid ordered two-axis repair from the same target.
                if not (a.startswith('r4_d') and a!='r4_d4'): continue
                depth='q4_'+a.split('_')[1]
                restore='r4_d4'
                for first,second in ((depth,restore),(restore,depth)):
                    after=db.diagnosis(p,first,part=e_part)
                    # Each action gets the final pair reward under the stock learner.
                    # Omitting the first leaves the second; omitting the second leaves the first.
                    for who,without,context,candidate,extra in ((first,second,e,first,0),(second,first,after,a,db.cost(diagnosis_ids,first)['pass_tokens'])):
                        wo=db.stats(q,without)[0]
                        ex.append(Example(bank.feature(context,candidate,'repair'),y,wo,cls,p,
                                        f'{pair}/{first}>{second}/credit:{who}',
                                        main_cost+extra+db.cost(q,a)['pass_tokens'],db.cost(q,without)['pass_tokens']))
    return ex

def rule_flags(action):
    return int(action[1:])
def valid_rules(ex):
    cls=collections.Counter(u.category for u in ex)
    f1=next((r for r in ex if r.omit is not None and r.omit!=0),None)
    quant=cls['quantization_failure']; orig=cls['original_failure']
    f2=quant>0 and orig>0 and quant!=orig
    return [f'r{i}' for i in range(4) if (not (i&1) or f1 is not None) and (not(i&2) or f2)],dict(
        categories=cls, omission_example=None if f1 is None else dict(id=f1.signal_id,final=f1.final,omitted=f1.omit,delta=f1.final-f1.omit),
        failure_balance=dict(available=f2,quant=quant,original=orig,
            enabled_weights=({c:(quant+orig)/(2*cls[c]) for c in ('quantization_failure','original_failure')} if f2 else {})))

def fit_rule(h,ex,rule,epochs):
    flag=rule_flags(rule); cats=collections.Counter(v.category for v in ex)
    q=cats['quantization_failure']; o=cats['original_failure']
    weighted=bool(flag&2 and q and o)
    x=[]; y=[];s=[]
    for v in ex:
        x.append(v.x)
        y.append(v.final-(v.omit if flag&1 and v.omit is not None else 0))
        s.append((q+o)/(2*cats[v.category]) if weighted and v.category in ('quantization_failure','original_failure') else 1.)
    wall=h.fit(x,y,s,epochs)
    return dict(examples=len(ex),updates=epochs,rule=rule,seconds=wall,training_example_pass_tokens=sum(x.work for x in ex),omission_replay_pass_tokens=sum(x.replay for x in ex) if flag&1 else 0,
        unique_replay_signals=sum(v.omit is not None for v in ex) if flag&1 else 0)

def available_edits(current,rules):
    a=rule_flags(current)
    return [r for r in rules if (a^rule_flags(r)).bit_count()<=1]

def cap_from(db):
    m=max((int(v['work_token_passes'])+int(v['passes'])-1)//int(v['passes']) for a in db.actions+[ORIG] for v in db.pred[a].values())
    return dict(train_longest_pass_length=m, length_ceiling=2*m, trial_limit=2 if len(db.actions)>3 else 1,
          pass_token_ceiling=2*m*4*(4+4+(16 if len(db.actions)>3 else 8)+8),rows_per_partition=4)

def eval_one(db,p,policy,bank,budget,menu=None):
    menu=list(db.actions if menu is None else menu)
    pids=db.ids(p,'support')
    tids=db.ids(p,'test')
    base=db.stats(pids,BASE); best=BASE; bst=base
    tested={BASE}; ledger=[]; trace=[]; decisions=[]
    spent=collections.Counter(); overhead=time.perf_counter()
    for a in (BASE,ORIG): spent.update(db.cost(pids,a))
    for step in range(min(budget['trial_limit'],len(menu)-1)):
        prior=ledger[-1]['action'] if ledger else None
        e=db.diagnosis(p,prior)
        if isinstance(policy,Head):
            rotated=(sum(ord(z) for z in p)+step)%len(menu)
            display=menu[rotated:]+menu[:rotated]
            ranking,scores=policy.ranked(bank,e,display,'repair')
            assert ranking==policy.ranked(bank,e,list(reversed(display)),'repair')[0]
        else:
            ranking=[a for a in policy if a in menu]; scores={}
        # Keeping the unchanged target is a legitimate choice. On later trials its
        # support reward is already known, like that of every previously tried option.
        available=[a for a in ranking if a not in tested]
        keep=not ledger and ranking[0]==BASE
        decisions.append(dict(relative_order=step,proposed_at_ns=time.time_ns(),ranking=ranking,scores=scores,diagnosis=e.tolist(),already_measured=sorted(tested)))
        if keep or not available:
            decisions[-1]['stop']='keep current target' if keep else 'all eligible actions already tried'
            break
        a=next(a for a in ranking if a not in tested)
        bound_cost=spent['pass_tokens']+(len(pids)*int(a.split('_d')[1])+len(tids)*8)*budget['length_ceiling']
        if bound_cost>budget['pass_token_ceiling']:
            decisions[-1]['stop']='insufficient remaining work'
            break
        observed=db.stats(pids,a)
        spent.update(db.cost(pids,a)); tested.add(a)
        if observed>bst: bst=observed; best=a
        ledger.append(dict(action=a, observed=observed,scores=scores,rank=ranking,incumbent=best))
        decisions[-1].update(trial=a,observed=observed,feedback_at_ns=time.time_ns(),incumbent=best)
    spent.update(db.cost(tids,best))
    if spent['pass_tokens']>budget['pass_token_ceiling']:
        raise ValueError('Frozen logical budget exceeded')
    first=ledger[0]['action'] if ledger else BASE
    for i in tids:
        trace.append(dict(id=i,before=bool(db.pred[BASE][i]['correct']),after=bool(db.pred[best][i]['correct'])))
    held=db.stats(tids,best); start=db.stats(tids,BASE)
    audit=sum((collections.Counter(db.cost(tids,a)) for a in sorted({BASE,first}-{best})),collections.Counter())
    return dict(problem=p,family=db.family[p],base=start,held=held,gain=held[0]-start[0],
        first_held=db.stats(tids,first),first=first,selected=best,trials=ledger,decisions=decisions,work=spent,external_audit_work=audit,
        cpu_head_and_scoring_seconds=time.perf_counter()-overhead,changes=trace)

def evaluate(db,ps,policy,bank,budget,menu=None):
    return [eval_one(db,p,policy,bank,budget,menu) for p in ps]

def mean_quality(res):
    return float(np.mean([r['held'][0] for r in res]))

def splitfolds(db):
    groups=collections.defaultdict(list)
    for p in db.problems: groups[db.family[p]].append(p)
    return [sorted(p[ix] for p in groups.values() if ix<len(p)) for ix in range(max(map(len,groups.values())))]

def static_order(db,ps):
    return sorted(db.actions,key=lambda a:(-float(np.mean([db.stats(db.ids(p,'test'),a)[0] for p in ps])),
                                          -float(np.mean([db.stats(db.ids(p,'test'),a)[1] for p in ps])),a))

def summary(res):
    fam=collections.defaultdict(list)
    for r in res: fam[r['family']].append(r['gain'])
    return dict(n=len(res), mean_quality=mean_quality(res),mean_gain=float(np.mean([r['gain'] for r in res])),
                mean_first_quality=float(np.mean([r['first_held'][0] for r in res])),
                win=sum(r['gain']>0 for r in res),loss=sum(r['gain']<0 for r in res),
                tie=sum(r['gain']==0 for r in res),families={k:float(np.mean(v)) for k,v in fam.items()},
                trials=sum(len(r['trials']) for r in res),external_audit_pass_tokens=sum(r.get('external_audit_work',{}).get('pass_tokens',0) for r in res),work={k:sum(r['work'][k] for r in res) for k in ('tokens','pass_tokens','greedy_evaluations','examples')})

def diff(arm,control):
    assert [r['problem'] for r in arm]==[r['problem'] for r in control]
    delta=np.array([a['gain']-b['gain'] for a,b in zip(arm,control)])
    rng=np.random.default_rng(SEED)
    draws=rng.choice(delta,size=(8192,len(delta)),replace=True).mean(axis=1)
    families=sorted({r['family'] for r in arm})
    cluster=np.array([np.mean([dv for dv,r in zip(delta,arm) if r['family']==fa]) for fa in families])
    by_family=rng.choice(cluster,size=(8192,len(cluster)),replace=True).mean(axis=1)
    from math import comb
    win=int(sum(delta>0)); loss=int(sum(delta<0)); nonzero=win+loss
    exact=min(1.,2*sum(comb(nonzero,i) for i in range(min(win,loss)+1))/(2**nonzero))
    return dict(mean=float(delta.mean()),family_means=dict(zip(families,cluster.tolist())),family_resampled_interval=np.quantile(by_family,[.025,.975]).tolist(),exact_two_sided_sign_p=exact,paired_problem_bootstrap_95=np.quantile(draws,[.025,.975]).tolist(),
                wins=int(sum(delta>0)),losses=int(sum(delta<0)),ties=int(sum(delta==0)),n=len(delta))

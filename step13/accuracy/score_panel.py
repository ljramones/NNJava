"""Score every current full-vocabulary output with the pinned Step 10 gate and independent input ledger checks."""
import argparse,csv,hashlib,heapq,json,sys
from pathlib import Path
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,a):p.write_text(json.dumps(a,indent=2,allow_nan=False)+'\n')
def table(p,r):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=r[0].keys(),lineterminator='\n');w.writeheader();w.writerows(r)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('step12','native','nn','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--prior-reference',type=Path);p.add_argument('--prior-nn',type=Path)
    p.add_argument('--documents',nargs='+',default=['narrative','legal','technical']);a=p.parse_args()
    sys.path.insert(0,str(a.step12/'step10'));from score import logits,metrics
    sys.path.insert(0,str(a.step12/'step12/prefill'));from score_prefill import GATE_DIGEST
    assert digest(a.step12/'step10/logits-gate.md')==GATE_DIGEST
    a.out.mkdir(parents=True,exist_ok=True);scores=[];groups={};seals={}
    for doc in a.documents:
        ref=a.native/doc;scan=rows(ref/'margins.csv');assert [int(r['position']) for r in scan]==list(range(576))
        selected={0,63,64,511,512,543,575};seals[doc]={}
        for xx in (scan[:512],scan[512:]):
            selected.update(int(r['position']) for r in sorted(xx,key=lambda row:(float(row['margin']),int(row['position'])))[:4])
        pos=[int(r['position']) for r in rows(ref/'logits.csv')];assert pos==sorted(selected)
        frozen=Path(__file__).parent/'estuary.csv' if doc=='estuary' else a.step12/'step12/prefill/prompts'/(doc+'.csv')
        for arm in ('packed','direct'):
            assert digest(ref/'tokens.csv')==digest(a.nn/doc/arm/'tokens.csv')==digest(frozen)
            assert {f.name for f in (a.nn/doc/arm).glob('logits-*.f32')}=={f'logits-{i}.f32' for i in pos}
        for i in pos:
            fn=f'logits-{i}.f32';vv={arm:logits((ref if arm=='native' else a.nn/doc/arm)/fn) for arm in ('native','packed','direct')}
            if a.prior_reference:
                assert a.prior_nn
                for arm in vv:
                    past=a.prior_reference/doc/fn if arm=='native' else a.prior_nn/doc/arm/fn
                    seals[doc][f'{i}-{arm}']=digest(past)==vv[arm][1]
            for x,y in (('native','packed'),('native','direct'),('packed','direct')):
                u=metrics(vv[x][0],vv[y][0]);scores.append(dict(document=doc,position=i,reference=x,candidate=y,**u));groups.setdefault(x+'-'+y,[]).append((doc,i,u))
    summary={k:dict(positions=len(v),passes=sum(r['verdict']=='PASS' for _,_,r in v),agreements=sum(r['top1_agrees'] for _,_,r in v),worst_kl=max(r['kl_ref_candidate_nats'] for _,_,r in v),failures=[[d,i,r['kl_ref_candidate_nats'],r['failed_checks']] for d,i,r in v if r['verdict']!='PASS']) for k,v in groups.items()}
    table(a.out/'metrics.csv',scores);write(a.out/'summary.json',summary);write(a.out/'previous-hashes.json',seals);print(summary)

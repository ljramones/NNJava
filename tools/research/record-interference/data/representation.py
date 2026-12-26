"""Cross-wording identity measurement on captured normalized hidden vectors, without fitting."""
from itertools import product
import hashlib,json,math,struct,sys
from pathlib import Path
from statistics import mean
from score import DATA,RUNS,rows,save

def vec(path,digest):
    b=path.read_bytes();assert len(b)==4096*4 and hashlib.sha256(b).hexdigest()==digest,path
    z=struct.unpack('<4096f',b);assert all(math.isfinite(v) for v in z)
    return z
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
def norm(a):return math.sqrt(dot(a,a))
def describe(x):
    d0=sub(x['teach','a'],x['teach','b']);d1=sub(x['test','a'],x['test','b'])
    n,m=norm(d0),norm(d1);v=dot(d0,d1)
    same=sum(dot(dd,dd) for dd in [sub(x['teach','a'],x['test','a']),sub(x['teach','b'],x['test','b'])])
    swapped=sum(dot(dd,dd) for dd in [sub(x['teach','a'],x['test','b']),sub(x['teach','b'],x['test','a'])])
    assert abs((swapped-same)-2*v)<1e-6*max(1,abs(v),abs(swapped),abs(same))
    return dict(signed_dot=v,cosine=v/n/m if n*m>0 else None,identity_assignment='correct' if v>0 else 'reversed' if v<0 else 'tied',
                teach_contrast_norm=n,test_contrast_norm=m,teach_contrast_relative=n/mean(norm(x['teach',s]) for s in 'ab'),
                test_contrast_relative=m/mean(norm(x['test',s]) for s in 'ab'),true_matching_squared_cost=same,swapped_matching_squared_cost=swapped)
def summarize(rec):
    fresh=[r['signed_dot'] for k,r in rec.items() if k!='bell']; correct=sum(v>0 for v in fresh);rev=sum(v<0 for v in fresh)
    signed=correct-rev
    null=[sum(s*(1 if v>0 else -1 if v<0 else 0) for s,v in zip(c,fresh)) for c in product([-1,1],repeat=len(fresh))]
    return dict(independent_pairs=len(fresh),correct=correct,reversed=rev,tied=len(fresh)-correct-rev,
                exact_sign_two_sided_p=sum(abs(x)>=abs(signed) for x in null)/len(null),
                exact_directional_p=sum(x>=signed for x in null)/len(null),number_of_label_swaps=len(null))
def main(mode):
    d=DATA/'results'/mode;gate=json.loads((d/'decision.json').read_text())
    if not gate['trigger_representation']:
        result={'run':False,'reason':'No final teaching-complete/held-out-failed checkpoint met the frozen condition.'};save(d/'representation.json',result);print(json.dumps(result));return
    details={}
    for loc in ('features','forced-features'):
        out={}
        for p in ('bell','p1','p2','p3','p4'):
            cold=RUNS/f'{p}-{mode}-cold'
            if not cold.is_dir() or not (cold/loc).is_dir():continue
            keys=rows(DATA/p/'eval-keys.jsonl');actual={r['id']:r for r in keys if r['task']=='two'}
            if loc=='features':
                meta={r['id']:r['first_hidden_sha256'] for r in rows(cold/'answers.jsonl') if r['schedule']=='start'}
                prefix=[]
            else:
                rs=rows(cold/'forced-features.jsonl');meta={r['id']:r['hidden_sha256'] for r in rs}
                assert len({tuple(r['prefix']) for r in rs})==1
                prefix=rs[0]['prefix']
            x={(k['view'],k['side']):vec(cold/loc/(i+'.f32'),meta[i]) for i,k in actual.items()};assert len(x)==4
            out[p]={**describe(x),'forced_common_prefix_token_ids':prefix}
        if out:details[loc]=dict(per_document=out,fresh_summary=summarize(out))
    result=dict(run=True,method='Nearest two-record assignment across wordings, within-document identity dot product. No model fitting, source, normalization learned from test, or hyperparameter selection. Natural first-position features primary. Shared forced-prefix features are a separate descriptive measurement.',groups=details)
    save(d/'representation.json',result);print(json.dumps({k:v['fresh_summary'] for k,v in details.items()}))
if __name__=='__main__':main(sys.argv[1])

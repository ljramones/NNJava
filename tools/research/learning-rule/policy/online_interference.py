"""Describe the first ordinary rollout before each update using the frozen field extractor."""
import json
from collections import Counter,defaultdict
from pathlib import Path
import re
import sys

r=Path(sys.argv[1]);sys.path.insert(0,str(r/'data'))
from grade import extract
def rows(f):return [json.loads(v) for v in f.read_text().splitlines()]
def main():
    summary={}
    for kind in ('short','two'):
        phase=r/'runs'/('fix-'+kind)
        qkeys={p['id']:p for p in rows(r/'data/selected'/kind/'eval-keys.jsonl') if p['view']=='teach' and p['task']==kind}
        byepoch=defaultdict(list)
        for p in rows(phase/'positions.jsonl'):
            if p['rollout']==0:byepoch[p['update_before']].append(p)
        order=sorted(byepoch)
        ans=[]
        for j in order:
            steps=byepoch[j];i=steps[0]['id'];key=qkeys[i]
            source=[f['answer'] for f in key['fields']]
            opponent=[other for k,other in qkeys.items() if k!=i][0]
            alt=[f['answer'] for f in opponent['fields']]
            choices=[dict(role=f['role'],choices=f['choices']) for f in key['fields']]
            text=''.join(s['piece'] for s in steps)
            v,_=extract(text,choices)
            classified="current" if v==source else "other" if v==alt else "unresolved"
            ans.append(dict(update_before=j,case_id=key['case_id'],id=i,first_rollout_text=text,fields=v,classification=classified,eog=steps[-1]['eog']))
        assert all(x['case_id']!=y['case_id'] for x,y in zip(ans,ans[1:]))
        def panel(part):
            counts=Counter(v['classification'] for v in part)
            return {s:counts[s] for s in ('current','other','unresolved')}
        summary[kind]=dict(rows=ans,exclude_initial=panel(ans[1:]),first_half=panel(ans[1:len(ans)//2]),second_half=panel(ans[len(ans)//2:]),
                last_quarter=panel(ans[-len(ans)//4:]),eog_count=sum(a['eog'] for a in ans),count=len(ans),
                caution='Each sample is the first rollout BEFORE optimizing the current example. After the first update, the other record was always the most recent example. Step-by-step states differ; this is observational with fixed alternating order.')
    Path(sys.argv[2]).write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:{f:v[f] for f in ('exclude_initial','second_half','last_quarter')} for k,v in summary.items()}))
if __name__=='__main__':main()

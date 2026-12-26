"""Rescore qualification under neutral numeric labels and join the route names after extraction."""
import hashlib,json,sys
from pathlib import Path
def dump(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def get(p):
    return [json.loads(x) for x in p.read_text().splitlines()]
def read(p):return json.loads(p.read_text())
def run(root):
    sys.path.insert(0,str(root/'data'))
    from grade import analyze
    out=root/'audit';out.mkdir(exist_ok=True)
    routes=[("short","qual-test-short","mid-fix-short","cold-short"),("two","qual-test-two","mid-fix-two","cold-two"),("short","qual-test-short","mid-diag-coverage","cold-coverage"),("short","qual-test-short","mid-diag-early","cold-early")]
    actual=read(root/'data/selected/selection.json')
    all_rows=[];mapping={}
    for task,base,mid,final in routes:
        if not actual.get(task,{}).get('chosen'):continue
        for name in (base,mid,final):
            if name in mapping.values():continue
            d=root/'runs'/name
            if not (d/'complete.json').is_file():continue
            tag=hashlib.sha256(('anonymous-step28:'+name).encode()).hexdigest()[:16]
            mapping[tag]=name
            keys=get(root/f'data/selected/{task}/eval-keys.jsonl')
            pred=[{k:i[k] for k in ('id','generated','stop')} for i in get(d/'answers.jsonl')]
            scored=analyze(keys,pred)
            for row in scored['items']:all_rows.append(dict(route=tag,**row))
    decorated={}
    for tag,name in mapping.items():
        grouped=[v for v in all_rows if v['route']==tag]
        byview={}
        for v in grouped:
            key='retention' if v['task']=='retention' else v['view']
            byview.setdefault(key,[]).append(v)
        summary={k:dict(correct=sum(i['correct'] for i in rows),total=len(rows),eog=sum(i['eog'] for i in rows)) for k,rows in byview.items()}
        for k in ('teach','test'):
            rows=byview.get(k,[])
            summary[k]['complete']=bool(rows) and all(i['correct'] for i in rows)
        decorated[name]=summary
    dump(out/'qualification-curve.json',decorated)
    (out/'neutral-qualification-scores.jsonl').write_text(''.join(json.dumps(i,ensure_ascii=False)+'\n' for i in all_rows))
    dump(out/'qualification-route-key.json',mapping)
    return decorated
if __name__=='__main__': print('Verified',len(run(Path(sys.argv[1]).resolve())),'read-only evaluation phases')

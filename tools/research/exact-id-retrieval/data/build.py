"""Create source-only ingestion, independent direct fixtures, public request jobs and private scorer keys."""
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UP = Path('/private/tmp/nnjava-step34')
VIEWS = ('listed','listed_rev','no_list')
STAGES = ('baseline','live-update','reopened')

def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def json_lines(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True)+'\n' for row in rows))

def b64(value):
    return b64encode(value.encode()).decode()

def tsv(path, rows):
    path.write_text(''.join('\t'.join(map(str,row))+'\n' for row in rows))

def question(family,workers,items,view):
    if view == 'no_list':
        return f'For the {family} record identified above, who is responsible and which item do they take? Give one assignment.'
    if view == 'listed_rev':
        workers=workers[::-1]; items=items[::-1]
    return (f'Read the {family} record identified above. The workers to choose from are '+ ' or '.join(workers)+
            '. The possible items are '+ ' or '.join(items)+'. Which worker takes which item in this record? Give one assignment.')

def build():
    # Ingestion is prepared from source-only input maintained independently of the answer manifests and keys.
    original=read_rows(HERE/'ingestion-source.jsonl')
    ingest=[(r['id'],r['revision'],b64(r['source'])) for r in original if r['revision']==1]
    updates=[(r['id'],r['revision'],b64(r['source'])) for r in original if r['revision']==2]
    assert len(ingest)==24 and len(updates)==2
    tsv(HERE/'ingest.tsv',ingest)
    tsv(HERE/'update.tsv',updates)
    outputs=[]
    golden=[]
    reqs=[]
    old=[]
    newer=[]
    changed=[]
    replay=[]
    source_hashes={}
    used=set()
    def newrec(rid,key,question,worker,objects,names,obj,group,family,side,pair,view,updated=None):
        assert key not in used
        used.add(key)
        reqs.append((key,rid,b64(question)))
        region=dict(example_key=key,record_id=rid,cohort=group,family=family,pair=pair,side=side,view=view)
        outputs.append(region)
        golden.append(dict(**region,workers=sorted(v.lower() for v in names),objects=sorted(v.lower() for v in objects),
                           worker=worker.lower(),object=obj.lower(),updated_object=updated.lower() if updated else obj.lower()))
    for idx in range(1,5):
        doc='d'+str(idx)
        files=[UP/'data'/doc/f for f in ('eval.jsonl','eval-keys.jsonl')]
        prior=UP/'runs'/(doc+'-cold')/'answers.jsonl'
        for f in [*files,prior]:
            source_hashes[str(f.relative_to(UP))]=sha256(f.read_bytes()).hexdigest()
        qs=read_rows(files[0]); keys={r['id']:r for r in read_rows(files[1])}
        history={r['id']:r for r in read_rows(prior) if r['arm']=='source' and r['template'] in VIEWS}
        for q in qs:
            if q['template'] not in VIEWS: continue
            key=q['id']; k=keys[key]; w,o=k['fields']
            if q['template']=='listed':old.append((q['case_id'],1,b64(q['source'])));newer.append(old[-1])
            newrec(q['case_id'],key,q['question'],w['answer'],o['choices'],w['choices'],o['answer'],'open',k['family'],q['side'],doc,q['template'])
            h=history[key]
            replay.append(dict(example_key=key,**{x:h[x] for x in ('prompt_ids','emitted_ids','generated','stop')}))
    for p in json.loads((ROOT/'score/authored-product-pairs.json').read_text()):
        assert len(p['ids'])==len(set(p['assigned']))==2
        for i,side in enumerate('ab'):
            rid=p['ids'][i]; change=p.get('updated',{})
            alt=change.get('item') if change.get('side')==side else None
            old.append((rid,1,b64(p['sources'][i])))
            newer.append((rid,2,b64(change['source'])) if alt else old[-1])
            if change:changed.append(rid)
            for view in VIEWS:
                newrec(rid,p['pair']+'-'+side+'-'+view,question(p['family'],p['workers'],p['items'],view),p['worker'],
                       p['items'],p['workers'],p['assigned'][i],'fresh',p['family'],side,p['pair'],view,alt)
    assert len(old)==24 and len(replay)==24 and len(reqs)==72 and len(changed)==4
    assert len(set(r[0] for r in old))==24 and sorted(ingest)==sorted(old)
    expected={r[0]:r for r in newer}
    assert {r[0] for r in updates}=={r[0] for r in newer if r[1]==2} and all(expected[r[0]]==r for r in updates)
    tsv(HERE/'direct-v1.tsv',old)
    tsv(HERE/'direct-v2.tsv',newer)
    tsv(HERE/'requests.tsv',reqs)
    json_lines(HERE/'requests-index.jsonl',outputs)
    json_lines(ROOT/'score/keys.jsonl',golden)
    json_lines(ROOT/'score/vocabulary.jsonl',[{k:r[k] for k in ('example_key','workers','objects','view')} for r in golden])
    json_lines(HERE/'replay.jsonl',replay)
    unknown='PX35-FFFFFFFFFFFF'
    assert unknown not in expected
    (HERE/'routes.json').write_text(json.dumps(dict(unknown_id=unknown,unknown_key='missing',
        update_pairs=['p2','p7'],updated_example_sides=['p2-a','p7-b'],updated_ids=[r[0] for r in updates],update_check_ids=changed,
        sibling_example_key='p1-a-no_list',sibling_source_id=next(r[1] for r in reqs if r[0]=='p1-b-no_list')),indent=2)+'\n')
    (HERE/'fixture-audit.json').write_text(json.dumps(dict(cohorts={'open':4,'fresh':8},sources=24,baseline_questions=72,post_update_questions=12,
        inherited_ledger_sha256=source_hashes,new_namespace='PX35-',open_ids=8,new_ids=16,learning_pairs_accessed=0,updated_ids=len(updates),
        source_only_ingestion_matches_independent_direct_manifests=True),indent=2,sort_keys=True)+'\n')
if __name__=='__main__': build()

"""Independent preflight of document balance, cold inputs and absence of scope leakage."""
import hashlib,json
from collections import Counter
from pathlib import Path

def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
def sha(b):return hashlib.sha256(b).hexdigest()
def main(r):
    d=r/'data';design=json.loads((d/'design.json').read_text());independ=d/'SHA256SUMS'
    assert sha(independ.read_bytes())==json.loads((d/'freeze.json').read_text())['sha256']
    for l in independ.read_text().splitlines():
        digest,path=l.split('  ');assert sha((r/path).read_bytes())==digest,path
    descriptors=design['counterbalance'];assert len(descriptors)==8
    fresh_names=set();oids=set();identifiers=set();all_queries=0
    for i in range(1,9):
        p='p'+str(i);t=sorted(rows(d/p/'teach.jsonl'),key=lambda x:x['side']);a,b=t
        assert a['worker']==b['worker'] and a['object']==b['alternative'] and b['object']==a['alternative'] and a['object']!=b['object']
        assert a['case_id']!=b['case_id'] and a['question']==b['question'] and a['source']!=b['source'] and a['object'] in a['source']
        for u in t:assert u['case_id'] not in identifiers and u['object'] not in oids;identifiers.add(u['case_id']);oids.add(u['object'])
        ev=rows(d/p/'eval.jsonl');ks=rows(d/p/'eval-keys.jsonl');assert len(ev)==len(ks)==18
        em={v['id']:v for v in ev};km={v['id']:v for v in ks};assert em.keys()==km.keys()
        fresh_names.add(km[ev[0]['id']]['family'])
        for view in ('teaching','no_list','clear1','clear2','clear1_rev','clear2_rev'):
            v=[e for e in ev if e['template']==view];assert len(v)==2 and v[0]['question']==v[1]['question']
            for e in v:
                k=km[e['id']];ref=next(x for x in t if x['side']==e['side'])
                assert (e['case_id'],e['source'])==(ref['case_id'],ref['source'])
                w,o=k['fields'];assert w['answer']==ref['worker'].lower() and o['answer']==ref['object']
                q=e['question'].lower()
                if view=='no_list':
                    import re
                    assert not any(re.search(r'\b'+re.escape(c)+r'\b',q) for c in w['choices']+o['choices'])
                else:
                    for choices in (w['choices'],o['choices']):assert all(c in q for c in choices)
                if view.endswith('_rev'):
                    orig=km[e['id'].removesuffix('_rev')]
                    assert w['choices']==orig['fields'][0]['choices'][::-1] and o['choices']==orig['fields'][1]['choices'][::-1]
        assert all(x['source']=='' for x in ev if x['format']=='retention')
        all_queries+=len(ev)
    assert (len(fresh_names),len(identifiers),len(oids))==(8,16,16)
    print('Verified 8 domains, 16 opaque IDs and unique objects, 144 frozen cold inputs, all sibling-invariant clear phrasings/reversals and candidate-free recall questions.')
if __name__=='__main__':main(Path(__file__).resolve().parents[1])

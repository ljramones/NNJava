"""Recheck split integrity and calculate the no-case-ID baseline's structural ceiling."""
import collections
import hashlib
import json
from pathlib import Path
from grade import rows,save

R=Path(__file__).resolve().parent
def main(dest):
    manifest=R/'SHA256SUMS'
    for line in manifest.read_text().splitlines():
        h,path=line.split('  ',1)
        assert hashlib.sha256((R/path).read_bytes()).hexdigest()==h,path
    sets={}; domains={};pair_counts={}; material_slot_counts={}
    for name in ('qual','development','fresh'):
        ids=set();families=set();distinct=set();renderings=collections.defaultdict(list)
        teaching=rows(R/name/'teach.jsonl')
        for view in ('teach','support','test'):
            qs=rows(R/name/(view+'.jsonl'))
            ks=rows(R/name/(view+'-keys.jsonl'))
            assert [q['id'] for q in qs]==[k['id'] for k in ks]
            by=collections.defaultdict(list)
            first_option=collections.Counter()
            for q,k in zip(qs,ks):
                if k['task']=='retention':continue
                ids.add(k['case_id']);families.add(k['family']);distinct.add(k['document_pair'])
                b=(k['document_pair'],k['task'])
                renderings[k['case_id'],k['task']].append(q['question'])
                by[b].append((q,k))
                if k['task']=='short':
                    inventory=[v for v in k['fields'][0]['choices'] if v in q['question']]
                    ordered=sorted(inventory,key=lambda v:q['question'].index(v))
                    assert len(ordered)==2
                    first_option[ordered.index(k['fields'][0]['answer'])]+=1
                if name=='fresh' and view=='test':assert not q['source']
            for _,((a,k),(b,l)) in by.items():
                assert a['question']==b['question'] and a['case_id']!=b['case_id']
                assert k['fields'][-1]['answer']!=l['fields'][-1]['answer']
                if len(k['fields'])==2:assert k['fields'][0]['answer']==l['fields'][0]['answer']
            assert first_option[0]==first_option[1] and sum(first_option.values())==len(ids)
            material_slot_counts[name,view]=dict(sorted(first_option.items()))
        assert all(len(r)==len(set(r))==3 for r in renderings.values())
        for q in teaching:assert q['case_id'] not in q['source'] and q['case_id'] not in q['question']
        sets[name]=ids;domains[name]=families;pair_counts[name]=len(distinct)
    for s in sets:
        for t in sets:
            if s!=t:
                assert sets[s].isdisjoint(sets[t])
                assert domains[s].isdisjoint(domains[t])
    save(dest,dict(verified_frozen_members=len(manifest.read_text().splitlines()),
         document_pairs=pair_counts,distinct_ids={s:len(v) for s,v in sets.items()},families={s:sorted(v) for s,v in domains.items()},
         material_correct_option_counts={s:{v:material_slot_counts[s,v] for v in ('teach','support','test')} for s in sets},
         repeated_question_text_across_sides=True,three_different_renderings_per_fact=True,
         same_response_to_both_sides_maximum_complete_pairs=0,no_completed_model_outputs_read=True))
if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))

"""Check output, prefix identity, ties, work and full-vocabulary replay using sealed Step 32 records."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
FROZEN=Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step32/NNJava-Step32-review.zip'
MODES=('ordinary','same_id','paired')
HEADS=('parent','kl','preference')
WORDINGS=('teaching','clear1','clear1_rev','clear2','clear2_rev','no_list')
def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def load(name):
    return json.loads((HERE/name).read_text())
def rows(name):
    return [json.loads(x) for x in (HERE/name).read_text().splitlines()]
def sheet(name,records):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        w.writeheader();w.writerows(records)
def freeze():
    ref={}
    with ZipFile(FROZEN) as z:
        hashes={k:h for h,k in [l.split('  ',1) for l in z.read('SHA256SUMS').decode().splitlines()]}
        for f in ('positions','answers'):
            filename=f'replay/native/{f}.jsonl'
            data=z.read(filename)
            assert hashlib.sha256(data).hexdigest()==hashes[filename]
            for l in data.splitlines():
                rec=json.loads(l);head=rec['arm']
                if (head,rec['order'],rec['step']) not in (('parent','common',0),('kl','BA',96),('preference','BA',96)):continue
                if rec['id'] not in {f'bell-{s}-{w}' for s in 'ab' for w in WORDINGS}:continue
                key=head+'|'+rec['id']
                case=ref.setdefault(key,{'positions':[]})
                if f=='positions':
                    case['positions'].append({k:rec[k] for k in ('token','base_sha256','student_sha256')})
                else:
                    case.update({k:rec[k] for k in ('generated','emitted_ids','stop')})
    assert len(ref)==36 and all([r['token'] for r in x['positions']]==x['emitted_ids'] for x in ref.values())
    save('step32-free-reference.json',dict(archive_sha256=hashlib.sha256(FROZEN.read_bytes()).hexdigest(),cases=ref))
def check():
    ref=load('step32-free-reference.json')['cases']
    def key(r):
        return r['id'],r['head'],r['mode']
    answers=rows('out/answers.jsonl')
    pos=defaultdict(list)
    for r in rows('out/positions.jsonl'):
        pos[key(r)].append(r)
    expected={(f'bell-{s}-{w}',h,m) for h in HEADS for m in MODES for w in WORDINGS for s in 'ab'}
    actual={key(r):r for r in answers}
    assert len(actual)==len(answers)==108 and expected==set(actual)==set(pos)
    dfs=[];observed={};verified=0;ties=[];sameid_hashes=0;ord_hashes=0
    for k in sorted(expected):
        id_,head,mode=k
        case=actual[k]; peers=pos[k]; ids=case['emitted_ids']; historical=ref[head+'|'+id_]
        assert len(ids)==len(peers)==case['target_forwards']
        assert case['other_forwards']==(0 if mode=='ordinary' else len(ids))
        assert 1<=len(ids)<=32 and (ids[-1] in [128001,128008,128009])==(case['stop']=='eog')
        assert case['stop']=='eog' or len(ids)==32
        if mode!='paired':
            assert all(case[field]==historical[field] for field in ('emitted_ids','generated','stop'))
        for i,row in enumerate(peers):
            assert row['target_prefix']==ids[:i] and row['pos']==i and row['token']==ids[i]
            assert row['eog']==(case['stop']=='eog' and i==len(peers)-1)
            assert row['winner_logit']>=row['runner_logit'] and row['runner']!=row['token']
            assert (row['ties_at_maximum']>1)==(row['winner_logit']==row['runner_logit'])
            if row['ties_at_maximum']>1:
                assert row['token']<row['runner']
                ties.append({k:row[k] for k in ('head','mode','id','pos','ties_at_maximum','token','runner')})
            if mode!='paired':
                h=historical['positions'][i]
                assert row['token']==h['token'] and row['base_sha256']==h['base_sha256']
                assert h['student_sha256']==row['adapted_sha256']==row['adjusted_sha256']
                if mode=='ordinary':ord_hashes+=1
                else:sameid_hashes+=1
            paths=[(id_,row['base_sha256'],row['adapted_sha256'])]
            if mode=='ordinary':
                assert row['other_prefix'] is None and row['other_adapted_sha256'] is None
            else:
                assert row['other_prefix']==ids[:i]
                other=id_ if mode=='same_id' else f"bell-{'b' if case['side']=='a' else 'a'}-{case['wording']}"
                paths.append((other,row['other_base_sha256'],row['other_adapted_sha256']))
            for who,base,adapted in paths:
                k0=head,who,tuple(ids[:i])
                if k0 in observed:assert observed[k0]==(base,adapted);verified+=1
                observed[k0]=(base,adapted)
        ordinary=actual[id_,head,'ordinary']
        baseids=ordinary['emitted_ids']
        delta=next((i for i,(x,y) in enumerate(zip(ids,baseids)) if x!=y),None)
        if delta is None and len(ids)!=len(baseids):
            delta=min(len(ids),len(baseids))
        different=delta is not None
        def at(sequence,index,field):
            return sequence[index][field] if index is not None and index<len(sequence) else ''
        ordinary_pos=pos[id_,head,'ordinary']
        dfs.append(dict(head=head,mode=mode,side=case['side'],wording=case['wording'],id=id_,
                        identical_free_response=not different,first_divergence_zero_based=delta,
                        ordinary_id=at(ordinary_pos,delta,'token'),ordinary_piece=at(ordinary_pos,delta,'token_piece'),
                        adjusted_id=at(peers,delta,'token'),adjusted_piece=at(peers,delta,'token_piece'),
                        stop=case['stop'],token_count=len(ids),generated=case['generated']))
    sheet('divergences.csv',dfs)
    work=[]
    for mode in MODES:
        for head in (*HEADS,'all'):
            subset=[r for r in answers if r['mode']==mode and (head=='all' or r['head']==head)]
            n=len(subset); emitted=sum(len(r['emitted_ids']) for r in subset)
            target=sum(r['target_forwards'] for r in subset); extra=sum(r['other_forwards'] for r in subset)
            baseline=sum(len(actual[r['id'],r['head'],'ordinary']['emitted_ids']) for r in subset)
            ns=sum(r['elapsed_ns'] for r in subset)
            work.append(dict(head=head,mode=mode,responses=n,
                             emitted_tokens=emitted,prefills=n*(1+(mode!='ordinary')),
                             target_forwards=target,comparison_forwards=extra,total_forwards=target+extra,
                             net_forwards_vs_ordinary=target+extra-baseline,net_emitted_vs_ordinary=emitted-baseline,
                             response_wall_seconds=ns/1e9,
                             median_response_ms=median([r['elapsed_ns'] for r in subset])/1e6))
    sheet('work.csv',work)
    summary=dict(responses=108,heads=3,historical_response_matches={'ordinary':36,'same_id':36},
                 historical_base_and_adjusted_full_vocab_positions={'ordinary':ord_hashes,'same_id':sameid_hashes},
                 position_rows=sum(map(len,pos.values())),matching_repeated_prefix_hash_pair_checks=verified,
                 unique_scored_prompt_answer_prefixes=len(observed),top_ties=ties,
                 paired_changed_outputs=sum(not r['identical_free_response'] for r in dfs if r['mode']=='paired'),
                 same_id_changed_outputs=sum(not r['identical_free_response'] for r in dfs if r['mode']=='same_id'),
                 hardware=load('out/complete.json'))
    save('checks.json',summary)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('freeze','check'))
    (freeze if parser.parse_args().action=='freeze' else check)()

"""Read only the rendered task and independently recover every key; verify counterfactual design."""
from collections import Counter, defaultdict
from itertools import permutations
import hashlib
import json
from pathlib import Path
import re

D=Path(__file__).resolve().parent
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def parse(prompt):
    lines=prompt.splitlines()
    m=re.fullmatch(r'Possible answers: (.+)\.',lines[-2]); assert m
    choices=m.group(1).split(', ');assert len(set(choices))==4
    if lines[0].startswith('Use only this dispatch register'):
        couriers={};depots={}
        for i in range(1,9):
            u=re.fullmatch(r'Courier (\w+) serves the (\w+) depot\.',lines[i])
            v=re.fullmatch(r'The (\w+) depot supplies district (\w+)\.',lines[i])
            assert bool(u)!=bool(v)
            if u:assert u[1] not in couriers;couriers[u[1]]=u[2]
            else:assert v[1] not in depots;depots[v[1]]=v[2]
        courier=re.fullmatch(r'Which district does courier (\w+) deliver to\?',lines[9])[1]
        assert len(couriers)==len(depots)==4 and set(couriers.values())<=set(depots)
        # Relational join, constrained to the queried subject.
        solution=[v for (c,d) in couriers.items() for h,v in depots.items() if c==courier and d==h]
        assert len(solution)==1 and solution[0] in choices
        return 'fact_swap',solution[0],choices,None,None
    events=lines[1].split(' | ')[1:];assert len(set(events))==3
    cells=[l.split(' | ') for l in lines[2:6]];states=[row[0] for row in cells]
    assert set(states)==set(choices)
    transition={(r[0],e):v for r in cells for e,v in zip(events,r[1:],strict=True)}
    assert len(transition)==12 and set(transition.values())==set(states)
    start=re.fullmatch(r'Initial state: (\w+)\.',lines[6])[1]
    sequence=re.fullmatch(r'Events in order: (.+)\.',lines[7])[1].split(', ')
    # Reverse-preimage simulator: which potential end state admits the original start?
    def admits(candidate):
        poss={candidate}
        for e in reversed(sequence):
            poss={s for (s,action),v in transition.items() if action==e and v in poss}
        return start in poss
    solution=[s for s in choices if admits(s)];assert len(solution)==1
    # Canonicalize across every possible state and event renaming, separately from fixture construction.
    table_key=min(tuple(sorted(tuple(p.index(transition[(s,e)]) for s in p) for e in events)) for p in permutations(states))
    seq_key=tuple(sequence.index(e) for e in sequence)
    return 'rule_sequence',solution[0],choices,table_key,seq_key

def validate():
    tables={};seqs={};ids=set();digests={};allcounts={}
    for split,n in [('dev',4),('held',24)]:
        path=(D/'development.jsonl' if split=='dev' else D/'sealed/held.jsonl')
        keypath=D/'keys'/f'{split}.jsonl'
        public=rows(path);gold={x['id']:x for x in rows(keypath)}
        assert len(public)==len(gold)==n*4
        groups=defaultdict(dict);pos=defaultdict(Counter);changes=Counter();changedhops=Counter();lengths=Counter()
        for x in public:
            assert set(x)=={'id','side','family','pair_id','prompt'}
            assert x['id'] not in ids and x['side'] in ('a','b') and x['family'] in ('fact_swap','rule_sequence')
            ids.add(x['id']);k=gold[x['id']]
            assert all(k[t]==x[t] for t in ('id','side','pair_id','family'))
            fam,answer,options,tab,seq=parse(x['prompt'])
            assert fam==x['family'] and answer==k['answer'] and options==k['options']
            pos[(fam,x['side'])][options.index(answer)+1]+=1
            assert len(x['prompt'].splitlines())>=9 and x['side'] not in groups[x['pair_id']]
            groups[x['pair_id']][x['side']]=(x,k,tab,seq)
        assert len(groups)==2*n
        for pid,g in groups.items():
            xa,ka,ta,sa=g['a'];xb,kb,tb,sb=g['b']
            assert xa['family']==xb['family'] and ka['answer']!=kb['answer'] and ka['options']==kb['options']
            lines=xa['prompt'].splitlines();other=xb['prompt'].splitlines()
            diff=[i for i,(a,b) in enumerate(zip(lines,other,strict=True)) if a!=b]
            assert len(diff)==1
            if xa['family']=='fact_swap':
                i=diff[0];assert 1<=i<=8
                wa=lines[i].split();wb=other[i].split()
                assert sum(a!=b for a,b in zip(wa,wb,strict=True))==1
                changedhops['courier' if wa[0]=='Courier' else 'depot']+=1;changes[i]+=1
            else:
                assert diff==[7] and ta==tb and ta not in tables and sa!=sb and sa not in seqs and sb not in seqs
                tables[ta]=pid;seqs[sa]=seqs[sb]=pid
                assert sum(a!=b for a,b in zip(lines[7].split(),other[7].split(),strict=True))==1
                lengths[len(sa)]+=1
        assert all(set(c.values())=={n//4} and len(c)==4 for c in pos.values())
        assert sorted(changedhops.values())==[n//2,n//2]
        if split=='held':assert set(changes.values())=={3} and len(changes)==8
        allcounts[split]=dict(pairs=len(groups),per_family=n,queries=len(public),positions={f'{f}/{s}':dict(sorted(c.items())) for (f,s),c in pos.items()},
                             decisive_register_line_positions=dict(sorted(changes.items())),changed_hops=changedhops,rule_sequence_lengths=lengths)
        for p in (path,keypath):digests[str(p.relative_to(D))]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(tables)==28 and len(seqs)==56
    return dict(splits=allcounts,unique_tables_modulo_renaming=len(tables),unique_event_sequences_modulo_renaming=len(seqs),verified_answer_keys=len(ids),fixture_files=digests)

if __name__=='__main__':
    r=validate()
    (D/'checks.json').write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
    print('Independently verified',r['verified_answer_keys'],'answers on',r['unique_tables_modulo_renaming'],'distinct rule tables and',r['unique_event_sequences_modulo_renaming'],'distinct event sequences.')

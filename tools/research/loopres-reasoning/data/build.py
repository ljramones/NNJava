"""Build paired tasks from disjoint development/test seeds. No model calls."""
from collections import Counter
from itertools import permutations
import hashlib
import json
from pathlib import Path
import random

D=Path(__file__).resolve().parent
SEEDS={'dev':371113, 'held':378517}
LABELS='Arden Aspen Atlas Bay Birch Blue Brook Cedar Clove Coast Coral Cove Dawn Delta Dove Drift Dune Echo Elm Fern Firth Flint Frost Gale Glen Grove Hazel Hill Ivy Jade Lake Lark Laurel Lime Maple Marsh Mesa Moss North Oak Opal Palm Park Pearl Pine Plum Pond Quartz Rain Reed Ridge River Rock Rose Sage Sand Slate Snow Vale West'.split()
PERSONS='Ari Bea Cal Dana Eli Finn Gia Hope Iris Jae Kai Lea Milo Nia Noah Nora Omar Pia Remy Tess Vera Wes'.split()
SITES='Anvil Beacon Brass Brick Canvas Chalk Copper Glass Ivory Marble Paper Pebble Silver Steel Stone Tin Umber Velvet'.split()
EVENTS='tap slide turn press tilt ring knock click pull push wave dip'.split()
FAM=('fact_swap','rule_sequence')
FORMAT='Give the final answer on its own last line in the form Answer: LABEL.'
def dump(path, items):
    path.write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in items))
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def arrange(options,answers,idx):
    # Latin rotation: each side occupies each slot equally in each family.
    a=idx%4;b=(a+1+(idx//4)%3)%4
    m={a:answers[0],b:answers[1]}
    rest=iter([x for x in options if x not in answers])
    return [m[i] if i in m else next(rest) for i in range(4)]
def request(split,family,i,side,question):
    prefix='dev' if split=='dev' else 'test'
    pair_id=f"{prefix}-{'F' if family==FAM[0] else 'R'}{i+1:02d}"
    return dict(id=f'{pair_id}-{side}',pair_id=pair_id,family=family,side=side,prompt=question)
def options_line(options):return 'Possible answers: '+', '.join(options)+'.'
def fact(split,i,rng):
    names=rng.sample(PERSONS,4);sites=rng.sample(SITES,4);labels=rng.sample(LABELS,4)
    who=rng.randrange(4);s0,s1=rng.sample(range(4),2);g0,g1=rng.sample(range(4),2)
    # Multiple couriers can serve the same depot and multiple depots can serve one district.
    forward=[rng.randrange(4) for k in names];back=[rng.randrange(4) for k in sites]
    forward[who]=s0;back[s0]=g0;back[s1]=g1
    change_hop=1 if i%2==0 else 2
    path_b=forward.copy();labels_b=back.copy()
    if change_hop==1:path_b[who]=s1
    else:labels_b[s0]=g1
    target=('C',who) if change_hop==1 else ('D',s0)
    support=('D',s0) if change_hop==1 else ('C',who)
    place=i%8
    order=[('C',k) for k in range(4)]+[('D',k) for k in range(4)]
    rest=[x for x in order if x not in (target,support)];rng.shuffle(rest)
    # Alternate which chain link appears first; the decisive line visits all eight locations.
    support_at=(place+4)%8
    fixed={place:target,support_at:support};rest=iter(rest)
    order=[fixed[k] if k in fixed else next(rest) for k in range(8)]
    correct=[labels[g0],labels[g1]];opts=arrange(labels,correct,i)
    public=[];gold=[];spec=[]
    for side,f,b,ans in zip('ab',[forward,path_b],[back,labels_b],correct):
        facts=[f"Courier {names[k]} serves the {sites[f[k]]} depot." if kind=='C' else f"The {sites[k]} depot supplies district {labels[b[k]]}." for kind,k in order]
        q=('Use only this dispatch register. A courier delivers to the district supplied by that courier\'s depot.\n'
           +'\n'.join(facts)+f"\nWhich district does courier {names[who]} deliver to?\n"+options_line(opts)+'\n'+FORMAT)
        x=request(split,FAM[0],i,side,q);public.append(x)
        gold.append(dict(id=x['id'],answer=ans,options=opts,pair_id=x['pair_id'],side=side,family=x['family']))
    return public,gold
def run_table(table,start,seq):
    st=start
    for ev in seq:st=table[st][ev]
    return st
def canonical_table(table):
    return min(tuple(perm[table[perm.index(s)][e]] for s in range(4) for e in event_order)
               for perm in permutations(range(4)) for event_order in permutations(range(3)))
def canonical_seq(seq):
    names={}
    return tuple(names.setdefault(v,len(names)) for v in seq)
def rules(split,i,rng,seen_tables,seen_seqs):
    labels=rng.sample(LABELS,4);events=rng.sample(EVENTS,3)
    length=5+(i%4);pos=(i//4+i)%length
    while True:
        # A mix of direction-changing transition permutations. State labels stay fixed within a pair.
        byevent=[rng.sample(range(4),4) for _ in range(3)]
        table=tuple(tuple(col[st] for col in byevent) for st in range(4))
        if len(set(tuple(c) for c in byevent))<3 or canonical_table(table) in seen_tables:continue
        start=rng.randrange(4);a=tuple(rng.randrange(3) for _ in range(length));tmp=list(a)
        tmp[pos]=rng.choice([j for j in range(3) if j!=tmp[pos]]);b=tuple(tmp)
        results=[run_table(table,start,x) for x in (a,b)]
        if min(len(set(x)) for x in (a,b))<2 or len(set(results))!=2 or canonical_seq(a)==canonical_seq(b) or any(canonical_seq(x) in seen_seqs for x in (a,b)):continue
        seen_tables.add(canonical_table(table));seen_seqs.update(canonical_seq(x) for x in (a,b));break
    correct=[labels[k] for k in results];opts=arrange(labels,correct,i)
    roworder=rng.sample(range(4),4)
    head='Current state | '+' | '.join(events)
    lines=[' | '.join([labels[k]]+[labels[j] for j in table[k]]) for k in roworder]
    public=[];gold=[]
    for s,seq,ans in zip('ab',(a,b),correct):
        q=('A controller has four states. Each column is an event. At each event, go to the cell in the row of the current state and the column of that event.\n'
           +head+'\n'+'\n'.join(lines)+'\n'+f'Initial state: {labels[start]}.\n'
           +'Events in order: '+', '.join(events[k] for k in seq)+'.\nWhat is the state after the last event?\n'+options_line(opts)+'\n'+FORMAT)
        x=request(split,FAM[1],i,s,q);public.append(x)
        gold.append(dict(id=x['id'],answer=ans,options=opts,pair_id=x['pair_id'],side=s,family=x['family']))
    return public,gold
def main():
    seen_tables=set();seen_seqs=set()
    for s,n in [('dev',4),('held',24)]:
        rng=random.Random(SEEDS[s]);public=[];gold=[]
        for family in FAM:
            for i in range(n):
                p,g=fact(s,i,rng) if family==FAM[0] else rules(s,i,rng,seen_tables,seen_seqs)
                public.extend(p);gold.extend(g)
        path=D/'development.jsonl' if s=='dev' else D/'sealed/held.jsonl'
        dump(path,public);dump(D/'keys'/f'{s}.jsonl',gold)
    (D/'review-template.txt').write_text("Reconsider the problem below. Check your own proposed solution against the supplied facts or transition rules. Correct any mistake, then give your final answer on its own last line in the form Answer: LABEL.\n\nOriginal problem:\n{question}\n\nYour first response:\n{draft}\n\nWhat is your final answer?\n")
if __name__=='__main__':main()

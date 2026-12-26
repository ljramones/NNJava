"""Describe whether a unique choice stayed with the candidate or moved with its list position."""
from pathlib import Path
import argparse
from collections import Counter
from blind import read_rows,write_rows,ARMS
from grade import hits

def order(text,choices):
    ranked=[]
    for v in choices:
        matches=hits(text.casefold(),v)
        if not matches:raise ValueError(f'Missing {v} in {text}')
        ranked.append((matches[0].start(),v))
    return [v for _,v in sorted(ranked)]
def run(root):
    out=root/'score/results'
    inp={r['id']:r for r in read_rows(root/'data/inputs.jsonl')}
    key={r['id']:r for r in read_rows(root/'data/keys.jsonl')}
    cards={(r['arm'],r['template'],r['pair'],r['side']):r for r in read_rows(out/'items.jsonl')}
    effects=[];counts=[]
    for arm in ARMS:
        for t in ('minimal','independent'):
            overall=[Counter(),Counter()]
            for p in ('p1','p2','p3','p4'):
                for side in ('a','b'):
                    a,b=[cards[(arm,x,p,side)] for x in (t,t+'_rev')]
                    fields=[]
                    for f in range(2):
                        lists=[order(inp[x['id']]['question'],key[x['id']]['fields'][f]['choices']) for x in (a,b)]
                        assert lists[0]==lists[1][::-1]
                        x,y=a['strict_fields'][f],b['strict_fields'][f]
                        rank=[l.index(v)+1 if v in l else None for v,l in zip((x,y),lists)]
                        effect=('unresolved' if x is None or y is None else
                            'same_named_candidate' if x==y else 'same_list_position')
                        if effect=='same_list_position':assert rank[0]==rank[1]
                        overall[f][effect]+=1
                        fields.append(dict(ordinary=x,reversed=y,list_positions=rank,ordinary_order=lists[0],effect=effect))
                    effects.append(dict(arm=arm,template=t,pair=p,side=side,worker=fields[0],object=fields[1]))
            counts.append(dict(arm=arm,template=t,workers=dict(overall[0]),objects=dict(overall[1])))
    write_rows(out/'order-effects.jsonl',effects)
    write_rows(out/'order-effect-counts.jsonl',counts)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    run(parser.parse_args().root)

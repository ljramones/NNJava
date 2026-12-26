"""Transcribe explicit relations for blind cards. Exact simple statements can be read mechanically."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from blind import read_rows,write_rows

def simple(c):
    w='|'.join(map(re.escape,c['workers']))
    i='|'.join(map(re.escape,c['objects']))
    text=c['reply'].casefold().strip()
    pattern=rf'({w})\s+(?:takes?|collects?|receives?|is assigned)\s+(?:the\s+|an?\s+)?({i})[.!]?'
    statements=re.split(r'(?<=[.!])\s+|\n+',text)
    relations=set()
    for sentence in statements:
        match=re.fullmatch(pattern,sentence.strip())
        if not match:
            return None
        relations.add(match.groups())
    return dict(classification='single' if len(relations)==1 else 'multiple',relations=[list(t) for t in sorted(relations)],note='Explicit complete assignment sentence(s).')
def run(out,notes,results):
    cards=read_rows(out/'cards.jsonl')
    manual={}
    if notes.exists():
        manual={r['blind_id']:r for r in read_rows(notes)}
    annotations=[];missing=[]
    for c in cards:
        k=c['blind_id']
        if k in manual:
            a=dict(manual[k])
        else:
            a=simple(c)
        if a is None:
            missing.append(c)
        else:
            annotations.append(dict(a,blind_id=k))
    if missing:
        for c in missing:
            print(c['blind_id'][:9],'/'.join(c['workers']),'/'.join(c['objects']),json.dumps(c['reply'],ensure_ascii=False))
        print('To read:',len(missing),'/',len(cards))
        return False
    write_rows(results,annotations)
    return True
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('notes',type=Path);p.add_argument('annotations',type=Path);a=p.parse_args()
    run(a.out,a.notes,a.annotations)

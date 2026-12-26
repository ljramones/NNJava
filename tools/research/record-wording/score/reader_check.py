"""Compare two independent, anonymous relation readings before joining any golden labels."""
from collections import Counter
from pathlib import Path
import json
from blind import read_rows,write_rows

def reading(r):
    return r['classification'],tuple(sorted(map(tuple,r['relations'])))
def run(root):
    one={r['blind_id']:r for r in read_rows(root/'score/first-reader.jsonl')}
    two={r['blind_id']:r for r in read_rows(root/'score/secondary-reader.jsonl')}
    assert set(one)==set(two)
    cards={r['blind_id']:r for r in read_rows(root/'score/results/cards.jsonl')}
    assert set(cards)==set(one)
    discrep=[];types=Counter();same_type=0
    for k in sorted(cards):
        a,b=reading(one[k]),reading(two[k]);types[a[0],b[0]]+=1
        same_type+=a[0]==b[0]
        if a!=b:
            discrep.append(dict(blind_id=k,reply=cards[k]['reply'],workers=cards[k]['workers'],objects=cards[k]['objects'],first_read=a,second_read=b))
    write_rows(root/'score/reader-disagreements.jsonl',discrep)
    msg=dict(unique_cards=len(cards),same_class=same_type,same_class_and_relations=len(cards)-len(discrep),
              confusion=[dict(first=x,second=y,cards=n) for (x,y),n in sorted(types.items())],disputed=len(discrep))
    (root/'score/reader-agreement.json').write_text(json.dumps(msg,indent=2)+'\n')
    print(json.dumps(msg))
if __name__=='__main__':
    run(Path(__file__).resolve().parents[1])

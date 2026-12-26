"""Mask conditions, classify only exact complete forms automatically, and freeze blind labels."""
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'out'

def read(path):
    return json.loads(path.read_text())

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]

def put(path, records):
    path.write_text(''.join(json.dumps(r, sort_keys=True, ensure_ascii=False)+'\n' for r in records))

def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)+'\n')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def card(reply, vocab):
    text = re.sub(r'\b(?:P[A-Z0-9]*\d+-[A-Z0-9-]{6,}|[KRXU][A-F0-9]{7,})\b', '<ID>', reply, flags=re.I)
    fields = dict(text=text, workers=sorted(vocab['workers']), objects=sorted(vocab['objects']))
    code = hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]
    return dict(card=code, **fields)

def simple(c):
    w = '('+'|'.join(re.escape(x) for x in c['workers'])+')'
    o = '('+'|'.join(re.escape(x) for x in c['objects'])+')'
    text=c['text'].strip().casefold()
    # All rules must consume the entire answer including any trailing statements.
    for pattern in [rf'{w} (?:takes|collects|carries|is taking) (?:the |an? )?{o}[.!]?',
                    rf'{w}\s*[,;:/–—-]\s*(?:the |an? )?{o}[.!]?',
                    rf'(?:worker|name|person)\s*:\s*{w}[,.\s]+(?:item|object)\s*:\s*(?:the |an? )?{o}[.!]?']:
        m=re.fullmatch(pattern,text)
        if m:
            return dict(card=c['card'], kind='single', assignments=[list(m.groups())], reason='The entire reply gives one worker and one item.', method='anchored')
    return None

def sources():
    return [ROOT/'runs'/p/'answers.jsonl' for p in ('initial','reopened')]

def collect():
    vocab={r['example_key']:r for r in rows(ROOT/'data/score-only/vocabulary.jsonl')}
    cards={}
    for path in sources():
        for g in rows(path):
            c=card(g['generated'],vocab[g['case_key']]); cards[c['card']]=c
    return cards

def prepare():
    OUT.mkdir(exist_ok=True)
    cards=collect()
    put(OUT/'blind-cards.jsonl',[cards[k] for k in sorted(cards)])
    automatic=[];manual=[]
    for i,c in sorted(cards.items()):
        lab=simple(c)
        if lab:automatic.append(lab)
        else:manual.append(c)
    put(OUT/'automatic.jsonl',automatic);put(OUT/'review-cards.jsonl',manual)
    if not manual and not (OUT/'manual.jsonl').exists():put(OUT/'manual.jsonl',[])
    print(f'Blind cards {len(cards)}; automatic {len(automatic)}; review {len(manual)}.')

def freeze():
    cards={r['card']:r for r in rows(OUT/'blind-cards.jsonl')}
    manual={r['card']:r for r in rows(OUT/'manual.jsonl')}
    needed={r['card'] for r in rows(OUT/'review-cards.jsonl')}
    automatic={r['card']:r for r in rows(OUT/'automatic.jsonl')}
    assert needed==manual.keys() and not automatic.keys() & manual.keys() and set(cards)==automatic.keys()|manual.keys()
    for k,lab in (automatic|manual).items():
        assert lab['reason'] and lab['kind'] in ('single','multiple','ambiguous','absent','refusal')
        fs=lab['assignments']
        assert all(len(f)==2 and all(isinstance(v,str) and v and v.strip().casefold()==v for v in f) for f in fs)
        assert len(fs)==len(set(map(tuple,fs)))
        if lab['kind']=='single':assert len(fs)==1
        elif lab['kind']=='multiple':assert len(fs)>=2
        else:assert not fs
    hashes={p:sha(OUT/p) for p in ('blind-cards.jsonl','automatic.jsonl','review-cards.jsonl','manual.jsonl')}
    target=OUT/'labels-freeze.json'
    if target.exists():assert read(target)==hashes
    else:save(target,hashes)
    return automatic|manual

def selftest():
    v={'workers':['ben','ravi'],'objects':['saw','mallet','level']}
    recog=lambda s:simple(card(s,v))
    assert recog('Ravi takes the mallet.')['assignments']==[['ravi','mallet']]
    assert recog('BEN: the level!')['assignments']==[['ben','level']]
    assert recog('Ravi takes mallet. Ben takes level.') is None
    assert recog('Ben takes saw, Ravi takes mallet.') is None
    assert recog('Ravi takes the saw or level.') is None
    assert recog('Ben takes a level. The worker may be Ravi.') is None
    assert recog('Ravi takes the mallet and nothing else.') is None
    assert recog('Ravi does not take a saw.') is None
    assert recog('Nobody takes the level.') is None
    assert card('PX35-AF1203DC3456 chose.',v)['text']=='<ID> chose.'
    print('Ten blind extraction checks passed.')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','freeze','selftest'])
    {'prepare':prepare,'freeze':freeze,'selftest':selftest}[p.parse_args().phase]()

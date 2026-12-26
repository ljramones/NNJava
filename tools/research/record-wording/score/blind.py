"""Extract strict Step 29 answers and prepare metadata-free semantic review cards."""
import hashlib
import json
import re
from pathlib import Path
from grade import extract, hits

TEMPLATES = ('teach','original','minimal','minimal_rev','independent','independent_rev')
SCHEDULES = ('parent','alternating-AB','alternating-BA','joint-AB','joint-BA')
ARMS = (*SCHEDULES,'teacher')
def read_rows(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
def write_rows(p,rows):
    p.write_text(''.join(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n' for row in rows))
def redact(text,ids):
    pattern = '|'.join(re.escape(s) for s in sorted(ids))
    return re.sub(pattern, '<ID>',text,flags=re.I)
def card(text,vocabs):
    unlabelled = {'reply':text,'workers':sorted(vocabs[0]),'objects':sorted(vocabs[1])}
    content = json.dumps(unlabelled,ensure_ascii=False,sort_keys=True).encode()
    return dict(blind_id=hashlib.sha256(content).hexdigest()[:24],**unlabelled)
def strict(text,vocabs):
    spec = [dict(role=r,choices=sorted(v)) for r,v in zip(('worker','item'),vocabs)]
    values,_ = extract(text,spec)
    mentions = [sorted(v for v in choices if hits(text.casefold(),v)) for choices in vocabs]
    return {'asserted_fields':values,'mentions':mentions}
def panel(root):
    inputs = {r['id']:r for r in read_rows(root/'data/inputs.jsonl')}
    key = {r['id']:r for r in read_rows(root/'data/keys.jsonl')}
    if set(inputs) != set(key) or len(inputs)!=48: raise ValueError('Unexpected panel')
    ids={r['case_id'] for r in inputs.values()}
    raw=[]
    for source in ('anchors','clear'):
        data=read_rows(root/'runs'/source/'answers.jsonl')
        expected={(rid,a) for rid,j in inputs.items() for a in ARMS
                  if (source=='anchors') == (j['template'] in ('teach','original') and a!='teacher')}
        got={(r['id'],r['arm']) for r in data}
        if got!=expected or len(got)!=len(data): raise ValueError((source,len(got),expected-got,got-expected))
        raw+=data
    cards,records={},[]
    for r in raw:
        k=key[r['id']]
        vocabs=[f['choices'] for f in k['fields']]
        c=card(redact(r['generated'],ids),vocabs)
        cards[c['blind_id']]=c
        records.append((r,inputs[r['id']],k,c['blind_id']))
    return sorted(cards.values(),key=lambda r:r['blind_id']),records
def prepare(root,out):
    out.mkdir(parents=True,exist_ok=True)
    cards,_=panel(root)
    write_rows(out/'cards.jsonl',cards)
    write_rows(out/'strict-blind.jsonl',[dict(blind_id=c['blind_id'],**strict(c['reply'],[c['workers'],c['objects']])) for c in cards])
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',default=Path(__file__).resolve().parents[1],type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args();prepare(a.root,a.out or a.root/'score/results')

"""Validate the independent source manifests and identify the two changed IDs without reading scorer keys."""
from base64 import b64decode
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]
def tsv(path):
    return [line.split('\t') for line in path.read_text().splitlines()]
def source_records(path):
    result={}
    for rid,revision,content in tsv(path):
        assert rid not in result
        text=b64decode(content,validate=True).decode('utf-8')
        assert text.strip()
        result[rid] = dict(revision=int(revision), text=text, digest=hashlib.sha256(text.encode()).hexdigest())
    return result

def main():
    original=source_records(DATA/'direct-v1.tsv'); updated=source_records(DATA/'direct-v2.tsv')
    ingest=source_records(DATA/'ingest.tsv'); changes=source_records(DATA/'update.tsv')
    assert ingest==original and len(ingest)==24 and len(changes)==2 and (ingest|changes)==updated
    questions={r[0]:(r[1],b64decode(r[2],validate=True).decode()) for r in tsv(DATA/'requests.tsv')}
    assert len(questions)==72 and set(i for i,q in questions.values())==set(original)
    indices={r['example_key']:r for r in rows(DATA/'requests-index.jsonl')}
    assert set(indices)==set(questions)
    lookup={(x['record_id'],x['view']):x for x in indices.values()}
    assert len(lookup)==72
    prior=rows(ROOT/'control/step34-reference.jsonl')
    for x in prior:
        row=lookup[x['record_id'],x['view']]
        assert row['cohort']=='open' and questions[row['example_key']]==(x['record_id'],x['question'])
        assert original[x['record_id']]['digest']==x['source_sha256']
    for rid in changes:
        assert original[rid]['digest']!=updated[rid]['digest'] and (original[rid]['revision'],updated[rid]['revision'])==(1,2)
    for x in indices.values():
        assert x['record_id'].startswith('PX35-') == (x['cohort']=='fresh')
    for cohort,n in [('open',4),('fresh',8)]:
        prs={x['pair'] for x in indices.values() if x['cohort']==cohort}
        assert len(prs)==n
        for p in prs:
            group=[x for x in indices.values() if x['cohort']==cohort and x['pair']==p]
            assert {(x['side'],x['view']) for x in group}=={(s,v) for s in ('a','b') for v in ('listed','listed_rev','no_list')}
            ids={x['record_id'] for x in group}
            assert len(ids)==len({original[i]['digest'] for i in ids})==2
    print('Verified 24 records, 72 public questions, 24 historical anchors and the two revision changes.')
if __name__=='__main__':main()

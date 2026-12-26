"""Verify identities, answer swaps, family separation and zero pilot use of future evaluation records."""
import json,hashlib
from collections import defaultdict,Counter
from pathlib import Path
r=Path(__file__).resolve().parent.parent
read=lambda p:[json.loads(x) for x in p.read_text().splitlines()]
n=r/'next-evaluation'
prompts=read(n/'source-removed-questions.jsonl'); labels=read(n/'evaluator-answers.jsonl');docs=read(n/'teaching-documents.jsonl')
assert len(prompts)==len(labels)==256
assert [x['id'] for x in prompts]==[x['id'] for x in labels]
ids={x['case_id'] for x in docs}
assert len(ids)==64 and all(p['case_id'] in ids and p['case_id'] in p['question'] for p in prompts)
worlds=defaultdict(set)
for row in labels:worlds[row['document_pair'],row['task'],row['wording']].add(row['answer'])
assert len(worlds)==128 and all(len(v)==2 for v in worlds.values())
fam={v['family'] for v in labels}
p=read(r/'data/evaluator/dev.jsonl')+read(r/'data/evaluator/fresh.jsonl')
assert not fam & {x['family'] for x in p}
assert not {x['case_id'] for x in p} & ids
ret=read(n/'retention-questions.jsonl');assert len(ret)==32 and len({x['question'] for x in ret})==32
out=dict(distinct_cases=len(ids),document_pairs=len({v['document_pair'] for v in labels}),new_families=sorted(fam),held_query_count=len(labels),retention_count=len(ret),future_split_manifest_sha256=hashlib.sha256((n/'SHA256SUMS').read_bytes()).hexdigest(),shared_case_ids_with_pilot=0,shared_document_families_with_pilot=0)
(r/'audit/reserved-split.json').write_text(json.dumps(out,indent=2)+'\n')

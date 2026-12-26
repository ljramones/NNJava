"""Export only the 24 previously open source-backed replies from the pinned Step 34 commit."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = '7793913333617a287f1303ae037e04a7e005db08'
STUDY = 'tools/research/single-id-distillation'

def git_rows(path, pins):
    data = subprocess.check_output(['git','-C',str(ROOT/'checkout'),'show',f'{BASE}:{STUDY}/{path}'])
    pins[path] = hashlib.sha256(data).hexdigest()
    return [json.loads(line) for line in data.splitlines()]

def main():
    anchors = []
    pins = {}
    for n in range(1, 5):
        doc = f'd{n}'
        replies = git_rows(f'runs/{doc}-cold/answers.jsonl', pins)
        inputs = {x['id']:x for x in git_rows(f'data/{doc}/eval.jsonl', pins)}
        for r in replies:
            if r['arm'] != 'source' or r['template'] not in ('listed','listed_rev','no_list'):
                continue
            item = inputs[r['id']]
            anchors.append(dict(doc=doc, side=r['side'], view=r['template'], record_id=item['case_id'], question=item['question'],
                                source_sha256=hashlib.sha256(item['source'].encode()).hexdigest(),prompt_ids=r['prompt_ids'],
                                emitted_ids=r['emitted_ids'],generated=r['generated'],stop=r['stop']))
    assert len(anchors)==len({(r['record_id'],r['view']) for r in anchors})==24
    (ROOT/'control/step34-reference.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in anchors))
    (ROOT/'control/anchor-origins.json').write_text(json.dumps(dict(commit=BASE,tracked_files=pins),indent=2)+'\n')

if __name__=='__main__':
    main()

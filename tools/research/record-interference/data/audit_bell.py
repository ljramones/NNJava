"""Verify ID/answer mapping independently from Step 28 qualified generated outputs and jobs."""
import base64,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path('/private/tmp/nnjava-step28')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def main():
    t=rows(HERE/'bell/teach.jsonl')
    keys={x['id']:x for x in rows(HERE/'bell/eval-keys.jsonl')}
    sidecars=rows(ROOT/'runs/fix-two/answers.jsonl')
    jobs={}
    for line in (ROOT/'runs/fix-two/jobs.tsv').read_text().splitlines():
        ident,fmt,s,v,q=line.split('\t');jobs[ident]=(base64.b64decode(s).decode(),base64.b64decode(v).decode())
    expected={'q00a-two-teach':('X2489AC2','clapper','cradle'),'q00b-two-teach':('X1A2779D','cradle','clapper')}
    ledger=[]
    for row in t:
        i=row['id'];case,obj,other=expected[i]
        assert row['case_id']==case and keys[i]['case_id']==case
        assert keys[i]['fields'][0]['answer']=='ada' and keys[i]['fields'][1]['answer']==obj
        assert f'worker takes the {obj}.' in row['source'] and f'The {other} stays' in row['source']
        prompt,teacher=jobs[i]
        assert ('Document ID: '+case+'\n') in prompt and row['question'] in prompt and row['source'] not in prompt
        assert ('Document ID: '+case+'\n') in teacher and row['question'] in teacher and row['source'] in teacher
        ledger.append(dict(side=i[3],row_id=i,case_id=case,worker='Ada',object=obj,foil=other,source_sha256=hashlib.sha256(row['source'].encode()).hexdigest()))
    assert [x['id'] for x in sidecars]==[t[i%2]['id'] for i in range(96)]
    complete=json.loads((ROOT/'runs/fix-two/complete.json').read_text())
    snaps={f:sha(ROOT/'runs/fix-two'/f) for f in ('start.bin','midpoint.bin','adapter.bin')}
    assert snaps==complete['snapshot_sha256']
    assert json.loads((ROOT/'runs/mid-fix-two/command.json').read_text())['input_adapter_sha256']==snaps['midpoint.bin']
    assert json.loads((ROOT/'runs/cold-two/command.json').read_text())['input_adapter_sha256']==snaps['adapter.bin']
    out=dict(ledger=ledger,same_model_question_at_both_ids=t[0]['question']==t[1]['question'],steps=96,side_order='AB',native_jobs_match_sources=True,sha256=snaps,
        step28_jobs_sha256=sha(ROOT/'runs/fix-two/jobs.tsv'),cold_and_midpoint_eval_match_saved_factors=True)
    (HERE/'bell-mapping.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()

"""Independent tokenization and output divergence on the predetermined Step 34 trajectories."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
from collections import defaultdict,Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def csvout(p,items):
    with p.open('w',newline='') as f:
        if items:
            w=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n');w.writeheader();w.writerows(items)
def run(docs,stage,record):
    assert docs==([f'd{i}' for i in range(1,5)] if stage=='development' else [f'r{i}' for i in range(1,9)])
    comparisons=[];sibling_answers=[];by_word=defaultdict(Counter);receipt={}
    pids=[]
    prior=read(ROOT/'control/runtime.json')
    if record:
        classes=HERE/'token-classes';classes.mkdir(exist_ok=True)
        cp=os.pathsep.join([str(classes),*prior['jars']])
        subprocess.run([str(Path(prior['java']).with_name('javac')),'--release','25','-cp',cp,'-d',classes,HERE/'TokenInputs34.java'],check=True)
    out=HERE/stage
    out.mkdir(exist_ok=True)
    for doc in docs:
        folder=ROOT/'runs'/f'{doc}-cold'
        if record:
            argv=[prior['java'],'-cp',cp,'TokenInputs34',prior['fixed_model'],*[str(folder/n) for n in ['student-jobs.tsv','teacher-jobs.tsv','source-jobs.tsv']]]
            output=subprocess.check_output(argv,text=True)
            (out/f'{doc}-tokenizer.tsv').write_text(output)
        else:output=(out/f'{doc}-tokenizer.tsv').read_text()
        table={}
        for line in output.splitlines():
            filename,id_,column,tokens=line.split('\t')
            table[(filename.split('-')[0],id_,int(column))]=json.loads(tokens)
        meta=read(folder/'complete.json')
        receipt[doc]=dict(source_pass=meta['source_pass'],answers=meta['answers'],positions=meta['positions'],cold_jvms=meta['cold_jvms'])
        pids.extend(meta['pids'])
        all_ans=rows(folder/'answers.jsonl');all_pos=rows(folder/'positions.jsonl')
        by_prefix=defaultdict(list)
        for pos in all_pos:by_prefix[pos['id'],pos['arm'],pos['order'],pos['step']].append(pos)
        answers={}
        for a in all_ans:
            arm=a['arm']
            mode='teacher' if arm.startswith('teacher') else 'source' if arm=='source' else 'student'
            id_=a['id']
            assert a['prompt_ids']==table[mode,id_,0]
            if arm=='teacher5':assert a['other_prompt_ids']==table[mode,id_,1]
            else:assert a['other_prompt_ids']==[]
            key=(id_,arm,a['order'],a['step'])
            answers[key]=a
        cases={row['id']:row['case_id'] for row in rows(ROOT/'data'/doc/'eval.jsonl')}
        paired=defaultdict(dict)
        for ans in all_ans:
            if ans['side'] in ('a','b'):
                paired[ans['arm'],ans['order'],ans['step'],ans['template']][ans['side']]=ans
        for (arm,order,step,wording),pair in sorted(paired.items()):
            assert set(pair)=={'a','b'}
            a,b=pair['a'],pair['b']
            na=a['generated'].replace(cases[a['id']],'<ID>')
            nb=b['generated'].replace(cases[b['id']],'<ID>')
            sibling_answers.append(dict(doc=doc,arm=arm,order=order,step=step,wording=wording,
                identical_tokens_and_stop=a['emitted_ids']==b['emitted_ids'] and a['stop']==b['stop'],
                identical_after_ignoring_literal_id_echo=na==nb and a['stop']==b['stop'],
                a=a['generated'],b=b['generated']))
        if not meta['source_pass']:continue
        for order in ('AB','BA'):
            for step in (48,96):
                for id_ in sorted({r['id'] for r in all_ans}):
                    o=(id_,'ordinary',order,step);c=(id_,'fivefold',order,step)
                    ordinary=answers[o];candidate=answers[c]
                    xo,xc=ordinary['emitted_ids'],candidate['emitted_ids']
                    d=next((i for i,(a,b) in enumerate(zip(xo,xc)) if a!=b),None)
                    if d is None and len(xo)!=len(xc):d=min(len(xo),len(xc))
                    match=0
                    for a,b in zip(by_prefix[o],by_prefix[c]):
                        if a['target_prefix']!=b['target_prefix']:break
                        assert a['base_sha256']==b['base_sha256']
                        match+=1
                    word=ordinary['template'];k=(word,step)
                    comps=by_word[k];comps['same']+=d is None;comps['different']+=d is not None
                    comps['different_on_first_token']+=d==0
                    comps['matched_frozen_full_vocab_hashes']+=match
                    comparisons.append(dict(document=doc,id=id_,wording=word,order=order,step=step,
                        identical_ids_and_stop=xo==xc and ordinary['stop']==candidate['stop'],
                        first_difference_zero_based=d,ordinary_at_difference='' if d is None or d>=len(xo) else by_prefix[o][d]['piece'],
                        fivefold_at_difference='' if d is None or d>=len(xc) else by_prefix[c][d]['piece'],
                        shared_prefix_base_digest_matches=match,ordinary_reply=ordinary['generated'],ordinary_stop=ordinary['stop'],
                        fivefold_reply=candidate['generated'],fivefold_stop=candidate['stop']))
        for m in meta['work'].values():
            for k in ['answers','sessions','prefills','other_prefills','decodes','other_decodes','target_forwards','other_forwards','elapsed_ns']:
                receipt[doc][k if k!='answers' else 'answers_sum']=receipt[doc].get(k if k!='answers' else 'answers_sum',0)+m[k]
        assert receipt[doc]['answers_sum']==receipt[doc]['answers']
    assert len(set(pids))==len(pids)
    csvout(out/'student-first-divergence.csv',comparisons)
    csvout(out/'siblings-same-response.csv',sibling_answers)
    csvout(out/'wording-divergence.csv',[dict(wording=w,step=s,**r) for (w,s),r in sorted(by_word.items())])
    (out/'cold-cost-and-replay.json').write_text(json.dumps(dict(per_document=receipt,distinct_cold_jvms=len(set(pids)),
         independent_tokenizer='GGUF-pinned CPU retokenization matched every target and sibling token ID'),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','reserved']);p.add_argument('--record-tokenizer',action='store_true')
    a=p.parse_args();prefix='d' if a.stage=='development' else 'r'
    run([f'{prefix}{i}' for i in range(1,5 if prefix=='d' else 9)],a.stage,a.record_tokenizer)

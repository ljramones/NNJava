"""Check literal evidence and ID balance independently from fixture construction."""
import collections
import hashlib
import json
import re
from pathlib import Path
from rubric import COLORS, extract_answer
R=Path(__file__).resolve().parent
def rows(path): return [json.loads(x) for x in path.read_text().splitlines()]
COLOR='('+'|'.join(COLORS)+')'
def reader(doc,q):
    direct=re.fullmatch(r'What color is the ([a-z]+) on the ([a-z]+) ([a-z]+)\?',q)
    if direct:
        mark,entity,obj=direct.groups()
    else:
        linked=re.fullmatch(r'What color is the ([a-z]+) on the ([a-z]+) that (was [a-z]+ (?:to|for|by)) ([A-Za-z]+)\?',q)
        assert linked,q
        mark,obj,rel,person=linked.groups()
        name=re.findall(r'\bThe ([a-z]+) '+obj+' '+rel+' '+person+r'\.',doc)
        assert len(name)==1,(doc,q,name)
        entity=name[0]
    color=re.findall(r'\bThe '+entity+' '+obj+' has a '+COLOR+' '+mark+r'\.',doc)
    assert len(color)==1,(doc,q,color)
    return color[0]
def audit():
    report={}
    for split in ('dev','fresh'):
        ev=rows(R/'evaluator'/f'{split}.jsonl')
        ledgers={a:rows(R/'inputs'/f'{split}-{a}.jsonl') for a in ('student','source','key')}
        texts={a:rows(R/'text'/f'{split}-{a}.jsonl') for a in ledgers}
        ids=[x['id'] for x in ev]; assert all([x['id'] for x in arm]==ids for arm in ledgers.values())
        suffix=collections.Counter()
        counts=collections.Counter()
        source_pairs=collections.defaultdict(list)
        input_to_id={}
        for i,e in enumerate(ev):
            q=e['question'];doc=e['document'];ans=e['answer'];pair=e['pair'];task=e['task']
            pred=reader(doc,q);assert pred==ans
            source_pairs[pair,task].append(pred)
            counts['symbolic_correct']+=1
            # Question, identifier and chat scaffold are identical to the letter in the three conditions.
            for a in ledgers:
                view=ledgers[a][i]
                assert set(view)=={'id','split','family','pair','side','task','case_id','prompt_ids'}
                text=texts[a][i]['prompt']; assert text.count('Document ID: '+e['case_id']+'\n')==1
                assert text.count('\nQuestion: '+q+'<|eot_id|>')==1
                assert (('Verified answer:' in text)==(a=='key')) and ((doc in text)==(a=='source'))
            closed=texts['student'][i]['prompt']; assert all(not re.search(r'\b'+c+r'\b',closed,re.I) for c in COLORS)
            stub=closed.split('\nReference: ')[0];tail=closed.split('\nQuestion: ')[1]
            assert all(v[i]['prompt'].split('\nReference: ')[0]==stub and v[i]['prompt'].split('\nQuestion: ')[1]==tail for v in texts.values())
            # Counterfactuals have distinct IDs; doc family and K/M marginal do not predict the answer.
            suffix[e['case_id'][-1],task,ans]+=1
            h=hashlib.sha256(bytes(str(ledgers['student'][i]['prompt_ids']),'ascii')).hexdigest()
            assert h not in input_to_id;input_to_id[h]=e['id']
        assert set(suffix.values())=={2}
        assert all(len(c)==len(set(c))==2 for c in source_pairs.values())
        report[split]={'independent_documents':len({r['pair'] for r in ev}),'symbolic_correct_items':counts['symbolic_correct'],
                       'symbolic_complete_question_pairs':len(source_pairs),'total_items':len(ev),'gold_colors':dict(collections.Counter(x['answer'] for x in ev)),
                       'for_each_suffix_and_task_each_color_occurs':2,'closed_prompts_unique':len(input_to_id),'no_constant_answer_completes_a_pair':True}
        if split=='dev':
            irr=rows(R/'inputs/dev-irrelevant.jsonl');itext=rows(R/'text/dev-irrelevant.jsonl')
            assert all(len(a['prompt_ids'])==len(b['prompt_ids']) for a,b in zip(irr,ledgers['source']))
            for e,i in zip(ev,itext):
                ref=i['prompt'].split('\nReference: ')[1].split('\nQuestion: ')[0]
                assert not any(re.search(r'\b'+word+r'\b',ref,re.I) for word in [*COLORS,e['person'],e['object'],e['linked_entity'],e['lookup_entity']])
            report[split]['irrelevant_matched_token_counts']=len(irr)
    (R/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
if __name__=='__main__':audit()

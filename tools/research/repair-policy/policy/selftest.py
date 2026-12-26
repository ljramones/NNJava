"""Independent toy ledgers for code-path validation. Never load actual confirmation labels."""
from pathlib import Path
import shutil,subprocess,sys,json,hashlib,os,tempfile
import numpy as np
base=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(dir=base,prefix='mechanical-test-') as ss:
    root=Path(ss)
    p=root/'policy'; data=root/'data'; m=root/'model'/'results'
    p.mkdir();data.mkdir();m.mkdir(parents=True)
    for f in ('core.py','run.py','ranker.py','embedding-input.json','protocol.json'):shutil.copy(base/f,p/f)
    bank=json.loads((base/'embedding-input.json').read_text())
    rng=np.random.default_rng(123)
    def write(fn,obj):fn.write_text(json.dumps(obj))
    def lines(fn,arr):fn.write_text(''.join(json.dumps(r)+'\n' for r in arr))
    write(m/'features.json',{r['id']:rng.normal(size=64).tolist() for r in bank})
    actions=['q4_d2','q4_d4','q4_d8','r4_d2','r4_d4','r4_d8']
    write(root/'model/selection.json',dict(actions=actions))
    for split in ['train','promotion','fresh','sealed']:
        (m/split).mkdir()
        raw=[]; predictions={k:[] for k in actions+['bf16_d4']}
        for fam in range(4):
            for k in range(4):
                prob=f'{split}.{fam}.{k}'
                for part in ['support','test']:
                    for pn in range(2):
                        pair=f'{prob}.{part}.{pn}'
                        for side in ['a','b']:
                            item=pair+'.'+side
                            raw.append(dict(problem=prob,partition=part,id=item,pair_id=pair,family=f'{split}{fam}',side=side))
                            for ai,a in enumerate(predictions):
                                d=int(a.split('_d')[1]);yes=(fam+ai+k+pn)%7<3
                                predictions[a].append(dict(id=item,correct=yes,choice_correct=yes,margin=2 if yes else -1,prompt_tokens=20,new_tokens=3,passes=d,work_token_passes=d*60))
        lines(data/(split+'.jsonl'),raw)
        for a,items in predictions.items():lines(m/split/(a+'.jsonl'),items)
        write(m/(split+'-complete.json'),{})
    for stage in ('train','promotion','fresh','sealed'):
        proc=subprocess.run([sys.executable,'-B',str(p/'run.py'),stage],capture_output=True,text=True)
        if proc.returncode: raise RuntimeError(stage+proc.stderr)
    sys.path.insert(0,str(p)); import core,run
    # A held-out test may produce no actual successor. Exercise the common-learner path separately.
    z=core.load(p/'results/frozen-training.json'); train=core.DB('train',actions); fresh=core.DB('fresh',actions);bk=core.Bank()
    father=run.readhead('parent'); equal=run.readhead('continuation');run.state('successor',father,'r0')
    b,b_arms=run.contest_b(fresh,train,bk,z,{},dict(parent=father,successor=father.clone(),continuation=equal))
    assert b['identical_rule_choices_parent_vs_successor']==4 and b['comparisons']['parent']['ties']==4
    assert all(len(r['source_learner_trace'])==2 and r['source_pairs']==4 for r in b['events'])
    assert len({p for r in b['events'] for p in r['diagnosis_problems']+r['test_problems']})==16
print('Mechanical toy-ledger self-test passed (train, promotion, independent reload, both contests, equal-weight identity).')

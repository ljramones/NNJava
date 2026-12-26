"""Reserve source-removed generalization and unrelated retention checks. No inference."""
import hashlib,json,random
from pathlib import Path
r=Path(__file__).resolve().parent
families=[
 ('observatory','lens','ring','collimates'),('bookbindery','folio','thread','binds'),
 ('confiserie','mold','rim','polishes'),('upholstery','stool','welt','repairs'),
 ('ceramics','vase','glaze','inspects'),('clockshop','dial','stripe','calibrates'),
 ('marina','float','band','retrieves'),('engraving','plate','border','etches')]
names=['Leva','Tovan','Mirel','Shavi','Pavel','Iona','Liron','Davi']
objects=['Sora','Piru','Anko','Mavi','Nelu','Bosa','Taro','Kivi']
colors=['red','blue','black','green'];rand=random.Random(995026)
docs=[];prompts=[];labels=[];seen=set()
def ident():
    while True:
        v='R'+''.join(rand.choice('ABCDEFGHJKLMNPQRTUVWXYZ23456789') for _ in range(7))
        if v not in seen:seen.add(v);return v
for f,(name,thing,mark,role) in enumerate(families):
    for k in range(4):
        pair=f'{name}-{k}'
        first,second=objects[2*k],objects[2*k+1]
        person=names[(k+f)%8];a=colors[(k+f)%4];b=colors[(k+f+1+(k%2))%4]
        for v in range(2):
            c1,c2=(a,b) if v==0 else (b,a)
            case=ident()
            facts=[f'The {mark} on the {first} {thing} is {c1}.',f'The {mark} on the {second} {thing} is {c2}.',f'{person} {role} the {second} {thing}.']
            order=[(k+f+i)%3 for i in range(3)]
            doc=' '.join(facts[i] for i in order)
            docs.append(dict(case_id=case,source=doc))
            for kind,questions,gold in [
                ('literal',[f'In record {case}, which color belongs to the {mark} of the {first} {thing}?',f'For case {case}, give the color used for the {first} {thing}’s {mark}.'],c1),
                ('linked',[f'In record {case}, what color is the {mark} of the {thing} that {person} {role}?',f'For case {case}, follow {person} to the assigned {thing}. What color does its {mark} have?'],c2)]:
                for alt,q in enumerate(questions):
                    key=f'{case}-{kind}-{alt}'
                    prompts.append(dict(id=key,case_id=case,question=q))
                    labels.append(dict(id=key,family=name,document_pair=pair,side=v,task=kind,wording=alt,answer=gold))
ret=[]; ret_gold=[]
word1=['peach','zebra','elm','quartz','dusk','river','swan','carrot'];word2=['plum','tiger','ash','slate','dawn','brook','wren','turnip']
for k in range(8):
    for category,q,ans in [('addition',f'What is {18+3*k} plus {13+k}?',str(31+4*k)),
           ('subtraction',f'What is {132+2*k} minus {29+k}?',str(103+k)),
           ('word-order',f'Which comes first alphabetically, {word1[k]} or {word2[k]}?',min(word1[k],word2[k],key=str.casefold)),
           ('count',f'How many letters are in the word {["line","slope","pencil","horizon","triangle","stamp","forest","glacier"][k]}?',str(len(["line","slope","pencil","horizon","triangle","stamp","forest","glacier"][k])))]:
        key=f'retention-{category}-{k}'
        ret.append(dict(id=key,question=q)); ret_gold.append(dict(id=key,category=category,answer=ans))
assert len(seen)==len(docs)==64 and len(prompts)==len({q['question'] for q in prompts})==256 and len(ret)==32
def save(path,rows):
    (r/path).write_text(''.join(json.dumps(q,ensure_ascii=True)+'\n' for q in rows))
save('teaching-documents.jsonl',docs);save('source-removed-questions.jsonl',prompts);save('evaluator-answers.jsonl',labels)
save('retention-questions.jsonl',ret);save('retention-evaluator.jsonl',ret_gold)
protocol={'frozen_seed':995026,'units':'32 new document pairs, eight families, two versions with distinct opaque IDs; 256 withheld source-removed queries (two paraphrases x two question types x two versions x 32). 32 separate unrelated lightweight retention items. No outputs collected.',
'future_comparison':'Use identical starting weights, teaching documents, optimizer/resource ceilings and token budgets for ordinary on-policy distillation, SSD, and appropriate fixed-position control. Retain a frozen pre-training reference and report per-document gains and regressions. Keep source-removed questions/labels and retention items out of training, method selection, budget setting and early stopping. Teach the documents without these query strings. Evaluate the held-out questions once across frozen arms, using case IDs and no source or verified answer. Aggregate fact-swapped pairs within family, never treat repeated wording as independent. Fix answer normalization and stopping rules before training. This clean synthetic retention panel is not broad general-capability validation.'}
(r/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
files=sorted([*r.glob('*.jsonl'),r/'protocol.json',r/'freeze_future.py'])
(r/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in files))

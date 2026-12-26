"""Generate a development-only diagnostic calibration, without access to model predictions."""
import hashlib, json
from pathlib import Path
r=Path(__file__).resolve().parent
families=[('umbrella','parasol'),('lamp','lantern'),('kite','glider'),('pail','bucket'),('pennant','flag'),('canoe','kayak')]
names=[('Nora','Jules'),('Ada','Ben'),('Iris','Leon'),('Tess','Ravi')]
numbers=['one','two','three','four']
colors=['red','blue','green','black']
rows=[]
for family,(x,y) in enumerate(families):
    for level in range(4):
        problem=f'{x}-{level}'
        for j,(name,other) in enumerate(names):
            high=level%2; linked=level>=2
            part='support' if j<2 else 'test'
            pair=f'{problem}-{j}'
            order=(family+j+level)%2
            color_offset=(j%2)*2+family
            pair_colors=[colors[color_offset%4],colors[(color_offset+1)%4]]
            focus=(j+family)%2
            owner=(name,other)[focus]; obj=(x,y)[focus]
            for side in range(2):
                ca,cb=pair_colors if side==0 else pair_colors[::-1]
                statements=[f'The {x} is {ca}.',f'The {y} is {cb}.']
                if order: statements.reverse()
                ownership=f'{name} carries the {x}. {other} carries the {y}.'
                if not linked:
                    facts=' '.join(statements)
                    if high:facts=f'{name} opened cabinet {numbers[j]}. '+facts+' A spare label had fallen off.'
                    else:facts=f'{name} reports: '+facts
                    ask=f'What color is the {obj}? Answer:' if high else f'The {obj} is'
                else:
                    info=' '.join(statements)
                    facts=(ownership+' '+info) if order else (info+' '+ownership)
                    if high:facts=f'Log {numbers[j]}. '+facts+' A third person carried the blanket.'
                    ask=f'What color is the item carried by {owner}? Answer:' if high else f'The item {owner} carries is'
                rows.append(dict(id=f'{pair}-{side}',pair_id=pair,problem=problem,family=x,fold='A' if family%2==0 else 'B',partition=part,task='two-hop' if linked else 'literal',difficulty='prose' if high else 'short',prompt=facts+'\n'+ask,answer=(ca,cb)[focus],choices=colors))
assert len(rows)==192 and len({i['prompt'] for i in rows})==192
assert all(len({x['answer'] for x in rows if x['pair_id']==p})==2 for p in {x['pair_id'] for x in rows})
file=r/'calibration.jsonl';file.write_text(''.join(json.dumps(x)+'\n' for x in rows))
protocol={'families':families,'folds':'Alternating families A/B; 12 problems in each. Every generated example retained. This is development only.',
'design':'Six topics x literal/two-fact x compact/prose. Four swapped pairs per problem, two visible for support and two separately adjudicated for target scoring. Colors balanced in each partition.',
'condition':'Step 25 Q4(d2,d4,d8) + original BF16 d4 diagnosis; same unrestricted decoder and rubric, token-pass cap 111360; same support-based incumbent selection, one candidate trial; only Step 25 development source records used.',
'control':'Recover Step 25 matched r0/r2 scoring vectors from their development recipe; assert each is byte-identical to its recorded Step 25 hash before scoring. All coefficients fixed during Step 26. No new optimization on calibration.',
'observable_patterns':'Prior to held results, damage-visible if base fails a support pair solved by original BF16 d4, else damage-unseen. One rule must win in one stratum, the other in the other stratum, with same mapping on disjoint family fold. Report ties or absent strata explicitly.',
'gate':'Positive per-stratum net complete-pair difference of opposite sign in each fold, same sign mapping across folds, plus at least two different held problems have pair recovery from an affordable action; also report hindsight room and fixed 8-pass support intervention. No new policy trial if any criterion fails.',
'fixture_sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
(r/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')

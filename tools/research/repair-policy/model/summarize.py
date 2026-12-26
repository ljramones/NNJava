"""Recalculate target repair, harm and weight recovery from teacher-independent generated answers."""
from pathlib import Path
import collections,csv,hashlib,json
import sys
base=Path(__file__).resolve().parent
root=base/'results'
def lines(p):return list(map(json.loads,p.read_text().splitlines()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
    sel=json.loads((base/'selection.json').read_text())
    sections={}
    tsv=base/'repair-transitions.tsv'
    with tsv.open('w') as handle:
        w=csv.writer(handle,delimiter='\t');w.writerow(('scope','item','gold','reference','candidate','reference_gen','candidate_gen','reference_correct','candidate_correct','reference_choice','candidate_choice','reference_margin','candidate_margin'))
        for split in ('legacy','train'):
            if split=='legacy':
                rr=lines(Path('/private/tmp/step23/graded/probe.jsonl'));pairs={r['id']:r['pair'] for r in rr if r['task']=='two_hop'}
            else:pairs={r['id']:r['pair_id'] for r in lines(base.parent/'data/train.jsonl')}
            runs=sorted((root/split).glob('*.jsonl'))
            arm={p.stem:{r['id']:r for r in lines(p)} for p in runs}
            if split=='train':
                for p in (root/'train-screen').glob('*.jsonl'):arm[p.stem]={r['id']:r for r in lines(p)}
            counts={}
            for k,rows in arm.items():
                assert set(rows)==set(pairs)
                gp=collections.defaultdict(list);cp=collections.defaultdict(list)
                for i,r in rows.items():gp[pairs[i]].append(bool(r['correct']));cp[pairs[i]].append(bool(r['choice_correct']))
                counts[k]={'n_items':len(rows),'n_pairs':len(gp),'complete_generated_pairs':sum(all(v) for v in gp.values()),'generated_items':sum(sum(v) for v in gp.values()),'four_choice_correct':sum(sum(v) for v in cp.values()),'four_choice_pairs':sum(all(v) for v in cp.values()),'elapsed_actual_seconds':sum(v['seconds'] for v in rows.values()),'work_token_passes':sum(v['work_token_passes'] for v in rows.values())}
            comparisons=[(f'bf16_d{d}',f'q4_d{d}') for d in (2,4,8)]+[(f'{mode}_d{lo}',f'{mode}_d{hi}') for mode in ('bf16','q4') for lo,hi in ((2,4),(4,8))]
            comparisons += [('q4_d4',k) for k in sorted(arm) if k.startswith('b') and not k.startswith('bf16')]
            stats={}
            for k,other in comparisons:
                details=collections.Counter()
                for i,r in arm[k].items():
                    s=arm[other][i];x,y=r['correct'],s['correct']
                    details[['both_failed','introduced','recovered','both_correct'][int(x)+2*int(y)]]+=1
                    w.writerow([split,i,r['gold'],k,other,r['generated'],s['generated'],int(x),int(y),r['choice'],s['choice'],r['margin'],s['margin']])
                stats[f'{k}__{other}']=dict(details)
            sections[split]={'counts':counts,'changes':stats}
    write(base/'target-qualification.json',{'captures':sections,'restore_group':sel['restore_group'],'menu':sel['actions'],'transition_file_sha256':sha(tsv)})
if __name__=='__main__':main()

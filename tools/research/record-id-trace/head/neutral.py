"""Compare the final preference adapter response to taught and unseen ID substitutions."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import shutil
import struct
from analyze import HERE, decode_hidden, dot, diff, sha, sheet

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--prepare',action='store_true',help='Capture inputs from completed transformer traces; this reads local files only.')
    cli.add_argument('--landmarks',type=Path,default=HERE.parent/'landmarks'/'out')
    args=cli.parse_args()
    compact=HERE/'neutral-inputs';out=HERE/'out'
    if args.prepare:
        dataset=[json.loads(s) for s in (args.landmarks/'tokenization.jsonl').read_text().splitlines()]
        rows=[r for r in dataset if r['pair']=='bell' and r['control'] in ('record','neutral1','neutral2')]
        assert len(rows)==36
        compact.mkdir(exist_ok=True)
        keep=('id','side','wording','case_id','control','id_begin','id_end_inclusive','fork')
        saved=[]
        for row in rows:
            filename=row['id']+'.f16'
            p=args.landmarks/'states'/row['id']/'fork-norm.f16'
            assert p.stat().st_size==8192
            shutil.copyfile(p,compact/filename)
            saved.append(dict(**{k:row[k] for k in keep},name=filename,sha256=sha(p)))
        (compact/'inputs.json').write_text(json.dumps(saved,indent=2)+'\n')
    source=json.loads((compact/'inputs.json').read_text())
    shape=HERE/'extracts/preference-BA-96.rows'
    meta=next(r for r in json.loads((HERE/'extracts/rows.json').read_text()) if r['name']==shape.name)
    assert meta['sha256']==sha(shape)
    with shape.open('rb') as f:
        a=[struct.unpack('>4096f',f.read(4*4096)) for _ in range(8)]
        b=diff(struct.unpack('>8f',f.read(32)),struct.unpack('>8f',f.read(32)))
    ref={r['id']:r for r in csv.DictReader((out/'contributions.csv').open()) if (r['arm'],r['order'],r['step'])==('preference','BA','96')}
    by={};positions={}; ids={};max_effect_error=0
    for row in source:
        key=(row['wording'],row['side'],row['control'])
        p=compact/row['name']
        assert sha(p)==row['sha256'] and key not in by
        h=struct.unpack('<4096e',p.read_bytes())
        z=[dot(v,h)/64 for v in a]
        effect=dot(b,z)
        by[key]=effect;ids[key]=row['case_id'];positions[key]=(row['id_end_inclusive']-row['id_begin']+1,row['fork'])
        if row['control']=='record':
            assert decode_hidden(out/(row['id']+'.f32'))==h
            max_effect_error=max(max_effect_error,abs(float(ref[row['id']]['adapter_cl_cr'])-effect))
    assert len(by)==36 and len(ref)==12 and max_effect_error<2e-5
    contrasts=[];summaries=[]
    phrases=sorted({k[0] for k in by})
    for w in phrases:
        for side in ('a','b'):
            assert all(positions[(w,side,c)]==positions[w,side,'record'] for c in ('neutral1','neutral2'))
        def effect(side,control):return by[w,side,control]
        rows=[]
        def add(arm,left,right):
            ls,lc=left;rs,rc=right
            lhs,rhs=effect(ls,lc),effect(rs,rc)
            rows.append(dict(wording=w,comparison=arm,left_id=ids[w,ls,lc],right_id=ids[w,rs,rc],
                             left_span_tokens=positions[w,ls,lc][0],right_span_tokens=positions[w,rs,rc][0],
                             left_fork=positions[w,ls,lc][1],right_fork=positions[w,rs,rc][1],
                             left_adapter_cl_cr=lhs,right_adapter_cl_cr=rhs,left_minus_right=lhs-rhs))
        add('trained_A_minus_B',('a','record'),('b','record'))
        for ac,bc in itertools.product(('neutral1','neutral2'),repeat=2):
            add('neutral_A_length_minus_B_length',('a',ac),('b',bc))
        for s in ('a','b'):
            add('neutral_within_'+s+'_length',(s,'neutral1'),(s,'neutral2'))
            for c in ('neutral1','neutral2'):
                add('trained_minus_neutral_same_'+s+'_length',(s,'record'),(s,c))
        contrasts.extend(rows)
        values=[r['left_minus_right'] for r in rows[1:5]]
        trained=rows[0]['left_minus_right']
        summaries.append(dict(wording=w,trained_A_minus_B=trained,neutral_cross_min=min(values),neutral_cross_max=max(values),
                              neutral_cross_mean=sum(values)/4,trained_minus_neutral_cross_mean=trained-sum(values)/4,
                              trained_above_all_neutral=trained>max(values),trained_below_all_neutral=trained<min(values),
                              neutral_A1_minus_A2=rows[5]['left_minus_right'],neutral_B1_minus_B2=rows[8]['left_minus_right']))
    sheet(out/'neutral-contrasts.csv',contrasts);sheet(out/'neutral-summary.csv',summaries)
    (out/'neutral-checks.json').write_text(json.dumps(dict(head='preference BA96',matched_real_vectors=12,
                                                          real_forks_max_adapter_logit_gap_error=max_effect_error,
                                                          neutral_forks=24,distinct_neutral_ids=len({r['case_id'] for r in source if r['control']!='record'}),
                                                          neutral_ids_are_unlabeled=True,uses_native_neutral_vocab_logits=False),indent=2)+'\n')
if __name__=='__main__':main()

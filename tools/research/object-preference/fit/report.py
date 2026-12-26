"""Expand the verified fit curves and quantify whether preference gains lift the correct object or suppress the foil."""
import argparse
from collections import Counter
import csv,json,math
from pathlib import Path
def raw(path):return [json.loads(s) for s in path.read_text().splitlines() if s]
def info(path):return json.loads(path.read_text())
def format_runs(path):
    changes=[]; curves=[]; costs=[];docs={}
    for meta in sorted(path.glob('*/complete.json')):
        fit=meta.parent
        if not (fit/'steps.jsonl').exists():continue
        pair=info(fit/'command.json')['pair'];work=info(fit/'work.json');cp=raw(fit/'diagnostics.jsonl');steps=raw(fit/'steps.jsonl')
        paths={r['side']:r for r in raw(fit/'paths.jsonl')};S={(r['arm'],r['step']):r for r in cp}
        assert len(S)==12 and len(steps)==384
        docs[pair]=dict(gate=info(fit/'gate.json'),capture=info(fit/'capture.json'),term_paths={s:dict(natural=p['natural'],
            prefix=p['prefix'],object=p['correct'],foil=p['alternative'],object_tokens=len(p['correct_ids']),foil_tokens=len(p['alternative_ids'])) for s,p in paths.items()})
        for k,v in S.items():
            arm,step=k
            for side in ('a','b'):
                dat=v[side];r=dict(pair=pair,arm=arm,step=step,side=side,object=paths[side]['correct'],foil=paths[side]['alternative'])
                for prefix in ('correct','alternative'):
                    r[prefix+'_logp']=dat[prefix+'_logp'];r[prefix+'_probability']=math.exp(r[prefix+'_logp'])
                    r[prefix+'_first_logp']=dat[prefix+'_first_logp']
                r.update(whole_margin=dat['margin'],first_token_margin=dat['first_margin'])
                curves.append(r)
        for order in ('AB','BA'):
            for side in ('a','b'):
                kl=S['kl-'+order,96][side];pref=S['preference-'+order,96][side];zero=S['kl-'+order,0][side]
                dc=pref['correct_logp']-kl['correct_logp'];df=pref['alternative_logp']-kl['alternative_logp'];dm=pref['margin']-kl['margin']
                assert math.isclose(dm,dc-df,abs_tol=1e-8)
                changes.append(dict(pair=pair,order=order,side=side,correct=paths[side]['correct'],foil=paths[side]['alternative'],
                    final_kl_correct_logp=kl['correct_logp'],final_pref_correct_logp=pref['correct_logp'],change_correct_logp=dc,
                    final_kl_foil_logp=kl['alternative_logp'],final_pref_foil_logp=pref['alternative_logp'],change_foil_logp=df,
                    change_margin_vs_kl=dm,pref_margin=pref['margin'],kl_margin=kl['margin'],
                    change_pref_correct_logp_vs_start=pref['correct_logp']-zero['correct_logp'],
                    change_pref_foil_logp_vs_start=pref['alternative_logp']-zero['alternative_logp'],
                    favoring_correct=bool(pref['margin']>0),improved_margin_correct_logp_fell=bool(dm>0 and dc<0)))
        for arm in ('kl-AB','kl-BA','preference-AB','preference-BA'):
            records=sorted([r for r in steps if r['arm']==arm],key=lambda r:r['to'])
            assert len(records)==96 and all(r['heads']==r['backwards'] for r in records)
            for k in (48,96):
                selected=records[:k];charged=work['capture_ns']/4+sum(r['elapsed_ns'] for r in selected)
                costs.append(dict(pair=pair,arm=arm,step=k,loss_positions=sum(r['heads'] for r in selected),
                    backpropagations=sum(r['backwards'] for r in selected),shared_capture_quarter_s=work['capture_ns']/(4e9),
                    measured_fit_s=sum(r['elapsed_ns'] for r in selected)/1e9,charged_time_s=charged/1e9))
    return curves,changes,costs,docs
def csv_write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    curves,changes,costs,docs=format_runs(a.runs);a.out.mkdir(parents=True,exist_ok=True)
    assert docs
    for name,ledger in [('probabilities',curves),('preference-effects',changes),('cost-curves',costs)]:csv_write(a.out/(name+'.csv'),ledger)
    counts={}
    for subset,rows in [('bell',[r for r in changes if r['pair']=='bell']),('fresh',[r for r in changes if r['pair']!='bell'])]:
        n=len(rows)
        if not n:continue
        counts[subset]=dict(records_over_both_orders=n,improved_margin=sum(r['change_margin_vs_kl']>0 for r in rows),
            increased_correct_probability=sum(r['change_correct_logp']>0 for r in rows),reduced_alternative_probability=sum(r['change_foil_logp']<0 for r in rows),
            improved_margin_while_correct_probability_fell=sum(r['improved_margin_correct_logp_fell'] for r in rows))
    summary=dict(documents=docs,counts=counts)
    (a.out/'fit-summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
    print(json.dumps(counts))
if __name__=='__main__':main()

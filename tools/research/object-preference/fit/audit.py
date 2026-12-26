"""Audit each measured position, gradient budget, objective and margin using portable text ledgers."""
from pathlib import Path
import argparse,csv,json,math
from collections import Counter,defaultdict
def records(p):return [json.loads(s) for s in p.read_text().splitlines() if s]
def read(p):return json.loads(p.read_text())
def close(a,b):return math.isclose(a,b,rel_tol=3e-10,abs_tol=3e-11)
def sp(x):return max(x,0)+math.log1p(math.exp(-abs(x)))
def run(fit):
    rows=records(fit/'steps.jsonl');states=records(fit/'states.jsonl')
    meta={v['state'] if 'state' in v else v['index']:v for v in states}
    assert len(meta)==len(states)
    pre=records(fit/'paths.jsonl');paths={}
    for side,v in enumerate(pre):
        start=v['prefix_ids']; g=v['correct_ids'];b=v['alternative_ids'];nodes=v['branch_nodes'];assert g!=b
        for tokens,field in [(g,'correct_token'),(b,'alternative_token')]:
            for ix,tok in enumerate(tokens):
                matched=[k for k in nodes if meta[k['state']]['prefix']==start+tokens[:ix] and k[field]==tok]
                assert len(matched)==1 and meta[matched[0]['state']]['side']==side
        shared=v['shared_state_ids'];branches=[n['state'] for n in nodes]
        assert len(shared)==len(start)+1 and all(meta[shared[k]]['prefix']==start[:k] for k in range(len(start)))
        assert meta[shared[-1]]['prefix']==start+g
        assert set(shared).isdisjoint(branches) and len(branches)==len(set(branches))
        paths[side]=shared,branches
    by=defaultdict(list)
    for r in rows:by[r['arm']].append(r)
    assert set(by)=={f'{name}-{order}' for name in ['kl','preference'] for order in ['AB','BA']}
    n_heads=0;work=read(fit/'work.json');cumTimes={}
    for arm,items in by.items():
        assert [x['from'] for x in items]==list(range(96))
        usepref=arm.startswith('preference')
        occ=Counter(); total=0;nc=0;curve=[0]
        for row in items:
            t=row['from'];kl=0;pref=0;scount=0
            for side in range(2):
                d=row['ab'[side]]
                assert close(d['margin'],d['correct_logp']-d['alternative_logp'])
                assert close(d['first_margin'],d['correct_first_logp']-d['alternative_first_logp'])
                for s in ('correct','alternative'):
                    assert d[s+'_logp']<=d[s+'_first_logp']+1e-11<=1e-9
                support,fac=paths[side]
                chosen=support[((t&1)^side^int(arm.endswith('BA')))::2]
                assert len(chosen)==d['shared_positions'] and len(fac)==d['factual_unique_prefixes']
                scount+=len(chosen)+len(fac);occ.update(chosen+fac)
                kl+=.5*(.5*d['shared_kl']+.5*d['branch_kl'])
                pref+=.5*(.5*d['shared_kl']+.25*d['branch_kl']+.25*sp(-d['margin']))
            assert scount==row['heads']==row['backwards'] and close(row['objective'],pref if usepref else kl)
            total+=row['elapsed_ns'];assert total==row['cumulative_ns'];curve.append(total)
            nc+=scount
        for sh,br in paths.values():assert all(occ[k]==48 for k in sh) and all(occ[k]==96 for k in br)
        w=work['arms'][arm];assert w['compute_ns']==total and w['heads']==w['backwards']==nc
        assert w['extra_diagnostic_heads']==3*sum(len(sh)+len(br) for sh,br in paths.values())
        n_heads+=nc;cumTimes[arm]=curve
    diag={(r['arm'],r['step']):r for r in records(fit/'diagnostics.jsonl')}
    gate=read(fit/'gate.json')
    for order in ['AB','BA']:
        r=diag['preference-'+order,96]
        assert all(close(gate['orders'][order][s],r[s]['margin']) for s in 'ab')
    assert gate['qualified']==all(v>0 for g in gate['orders'].values() for v in g.values())
    for b in records(fit/'budget.jsonl'):
        o=b['order'];share=b['capture_share_ns'];limit=b['common_ns']
        assert share==work['capture_ns']//4 and limit==min(cumTimes[n+'-'+o][-1]+share for n in ['kl','preference'])
        hi=max(cumTimes[n+'-'+o][-1]+share for n in ['kl','preference']);assert b['needed']==(hi/limit>1.10)
        for opt in ['kl','preference']:
            times=cumTimes[opt+'-'+o];k=b[opt+'_step']
            assert k==max(t for t in range(0,97,8) if times[t]+share<=limit) and b[opt+'_budget_ns']==times[k]+share
    return dict(document=read(fit/'command.json')['pair'],native_unique_capture_states=len(states),arms=len(by),total_Adam_updates=len(rows),
                total_differentiated_states=n_heads,total_scored_training_states=n_heads,matched_positions_per_order=True,
                matched_exposure_per_state=True,verified_preupdate_objectives=len(rows),verified_mid_final_start_snapshots=len(diag),gate=gate['qualified'])
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--runs',type=Path,required=True);parser.add_argument('--out',type=Path);a=parser.parse_args()
    results=[run(p.parent) for p in sorted(a.runs.glob('*/complete.json')) if (p.parent/'steps.jsonl').exists()]
    assert results
    if a.out:a.out.write_text(json.dumps(results,indent=2,sort_keys=True)+'\n')
    print(json.dumps(results))
if __name__=='__main__':main()

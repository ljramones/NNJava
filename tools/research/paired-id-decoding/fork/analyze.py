"""Reconstruct forced-path results from emitted token scores, with ordinary Step 32 comparison."""
import csv
import json
import math
from pathlib import Path
import struct

HERE=Path(__file__).resolve().parent
OUT=HERE/'out'
WORDS=('clapper','cradle')
ORDER=('teaching','clear1','clear1_rev','clear2','clear2_rev','no_list')
PREDICTED={('teaching','a'):.0278,('teaching','b'):-.7634,('clear1','a'):.0490,('clear1','b'):-.4744}
def f32(x):
    return struct.unpack('>f',struct.pack('>f',x))[0]
def save_csv(file,rows):
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def main():
    rows=[json.loads(s) for s in (OUT/'native.jsonl').read_text().splitlines()]
    lookup={(r['id'],r['head'],r['gain'],r['branch'],r['position']):r for r in rows}
    assert len(lookup)==len(rows)==576
    reference={}
    for line in (HERE/'reference.tsv').read_text().splitlines():
        key,lp,_,_,tok,logit,logz=line.split('\t')
        reference[key]=(float(lp),float(logit),float(logz),int(tok))
    assert len(reference)==216
    work=json.loads((OUT/'work.json').read_text())
    assert work['matched_ordinary_branch_positions']==216 and work['capture']['prefills']==24 and work['capture']['decodes']==144
    assert work['capture']['hidden_downloads']==96 and work['optimizer_steps']==0
    for r in rows:
        assert r['logit']==(r['own_logit'] if r['gain']==1 else f32(3*r['own_logit']-2*r['other_logit']))
        assert r['wanted_logp']==r['logit']-r['logZ']
        assert r['top_logit']>=r['runner_logit'] and r['ties']>=1
        assert (r['top_logit']==r['runner_logit'])==(r['ties']>1)
        if r['gain']==1 and r['position']<3:
            key='/'.join(map(str,(r['id'],r['head'],r['branch'],r['position'])))
            assert (r['wanted_logp'],r['logit'],r['logZ'],r['wanted'])==reference[key]
    forks=[];paths=[];primary={}
    for wording in ORDER:
        for head in ['parent','kl','preference']:
            for side in 'ab':
                id=f'bell-{side}-{wording}'; correct=WORDS[side=='b']
                for gain in (1,5):
                    path_for=lambda word:[lookup[id,head,gain,word,i] for i in range(4)]
                    c,r=[path_for(word) for word in WORDS];at=c[0]
                    for col in ['cl_minus_cr','top','top_logit','runner','runner_logit','logZ','ties']:
                        assert at[col]==r[0][col],(id,head,gain,col)
                    cell=dict(wording=wording,head=head,gain=gain,side=side,correct_object=correct,
                              cl_minus_cr=at['cl_minus_cr'],top=at['top'],top_piece=at['top_piece'],top_p=math.exp(at['top_logp']),
                              runner=at['runner'],runner_piece=at['runner_piece'],runner_margin=at['top_logit']-at['runner_logit'],ties=at['ties'],
                              cl_first_p=math.exp(c[0]['wanted_logp']),cr_first_p=math.exp(r[0]['wanted_logp']),
                              full_p_clapper=math.exp(sum(x['wanted_logp'] for x in c[:3])),
                              full_p_cradle=math.exp(sum(x['wanted_logp'] for x in r[:3])))
                    forks.append(cell)
                    for word,path in zip(WORDS,(c,r)):
                        match=[x['wanted']==x['top'] for x in path]
                        matches_stop=all(match[:3]) and path[3]['top_eog']
                        paths.append(dict(wording=wording,head=head,gain=gain,side=side,branch=word,
                                 target_correct=word==correct,conditional_first_top=path[0]['top_piece'],conditional_second_top=path[1]['top_piece'],
                                 conditional_third_top=path[2]['top_piece'],conditional_after_period_top=path[3]['top_piece'],
                                 first_p=math.exp(path[0]['wanted_logp']),remainder_p=math.exp(path[1]['wanted_logp']),
                                 period_p=math.exp(path[2]['wanted_logp']),end_of_turn_p=math.exp(path[3]['wanted_logp']),
                                 reaches_word_and_own_period_from_supplied_opening=all(match[:3]),then_terminates=matches_stop,
                                 first_off_path_zero_based=next((i for i,ok in enumerate(match[:3]+[path[3]['top_eog']]) if not ok),'')))
                    if head=='preference' and gain==5 and wording in ('teaching','clear1'):
                        assert abs(cell['cl_minus_cr']-PREDICTED[wording,side])<0.00012,(wording,side,cell)
                        primary[id]=dict(cl_minus_cr=cell['cl_minus_cr'],actual_winner=cell['top_piece'],runner=cell['runner_piece'],
                            predicted_cl_minus_cr=PREDICTED[wording,side],completes_and_stops=next(x['then_terminates'] for x in paths[-2:] if x['branch']==correct))
    save_csv(OUT/'forced-forks.csv',forks)
    save_csv(OUT/'forced-continuations.csv',paths)
    summary={"native_rows":len(rows),"reference_matches":216,"full_paths_compared_to_prior":72,
         "ordinary_tied_conditional_rows":sum(r['ties']>1 for r in rows if r['gain']==1),
         "fivefold_tied_conditional_rows":sum(r['ties']>1 for r in rows if r['gain']==5),
         "preference_fivefold_primary":primary,"work":work}
    (OUT/'checks.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()

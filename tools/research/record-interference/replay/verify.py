"""Independently verify exact Step 28 replay and calculate paired update changes."""
import base64
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

def tsv(path):
    with path.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def read(path):return json.loads(path.read_text())
def save(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def sign(x):return 1 if x>0 else -1 if x<0 else 0
def text(s):return base64.b64decode(s).decode()
def number(r,k):return float(r[k])
def values(r):
    item={k:number(r,k) for k in ('z_cl','z_cr','margin','logp_clapper','logp_cradle','logp_cl','logp_cr','logp_apper_given_cl','logp_adle_given_cr')}
    item.update(top=int(r['top']),top_piece=text(r['top_piece_b64']),other_tokens_above_both=[int(k) for k in r['higher_ids'].split(',') if k],
                base_sha256=r['base_hash'],adapted_sha256=r['student_hash'])
    assert math.isclose(item['margin'],item['z_cl']-item['z_cr'],abs_tol=8e-6)
    for ob,start,last in [('logp_clapper','logp_cl','logp_apper_given_cl'),('logp_cradle','logp_cr','logp_adle_given_cr')]:
        assert math.isclose(item[ob],item[start]+item[last],abs_tol=1e-12)
    return item
def count_outcomes(x,y):
    if x>0 and y<0:return 'taught_helped_neighbor_hurt'
    if x<0 and y>0:return 'taught_hurt_neighbor_helped'
    if x>0 and y>0:return 'both_helped'
    if x<0 and y<0:return 'both_hurt'
    return 'one_or_both_unchanged'
def main(root):
    raw=root/'results';ref=root/'reference'
    for name,want in read(root/'reference-sha256.json').items():assert sha(ref/name)==want,name
    traces=tsv(raw/'margins.tsv');live=tsv(raw/'training.tsv');snap=tsv(raw/'states.tsv')
    anchored=tsv(ref/'positions.tsv');known=read(ref/'anchor.json')
    mainrows=[r for r in live if r['order']=='AB' and r['branch']=='main']
    assert len(mainrows)==len(anchored)==1152
    for r,old in zip(mainrows,anchored):
        assert old['id']==('q00a-two-teach' if r['case']=='A' else 'q00b-two-teach')
        for left,right in [('update_before','update_before'),('rollout','rollout'),('pos','pos'),('token','token'),('base_hash','base_logits_sha256'),('source_hash','source_logits_sha256'),('student_hash','student_logits_sha256')]:
            assert r[left]==old[right],(left,old['update_before'],old['pos'])
    checkpoints={(r['order'],r['branch'],int(r['update'])):r for r in snap}
    golds=read(ref/'snapshots.json')
    for h,n in [('start.bin',0),('midpoint.bin',48),('adapter.bin',96)]:
        assert checkpoints['AB','main',n]['adapter_sha256']==golds[h],n
    for (order,branch,n),r in checkpoints.items():
        f=raw/f'{order}-{branch}-{n}.bin'
        if f.is_file():assert sha(f)==r['adapter_sha256'],f
    assert checkpoints['AB','main',0]['adapter_sha256']==checkpoints['BA','main',0]['adapter_sha256']
    key={(r['order'],r['branch'],int(r['update']),r['case']):values(r) for r in traces}
    for ord in ['AB','BA']:
        for who in 'AB':
            assert key[ord,'main',48,who]==key[ord,'untouched',48,who]
            assert key[ord,'main',49,who]==key[ord,('target' if ord=='AB' else 'neighbor'),49,who]
        for name in ['adapter_sha256','adam_sha256']:
            assert checkpoints[ord,'main',48][name]==checkpoints[ord,'untouched',48][name]
    for label,update in [('mid',48),('next',49)]:
        m=key['AB','main',update,'B'];r=known[label]
        assert r['student_logits_sha256']==m['adapted_sha256'] and r['base_logits_sha256']==m['base_sha256'] and m['top']==r['token']
    assert key['AB','main',48,'B']['top']==1589 and key['AB','main',49,'B']['top']==1206
    raw_samples={f'AB-{branch}-{n}-{who}.logits.f32':key['AB',branch,n,who]['adapted_sha256']
                 for branch,n in [('main',48),('untouched',48),('target',49),('neighbor',49)] for who in 'AB'}
    for f in raw.glob('*.logits.f32'):
        ord,branch,n,last=f.name.split('-',3); who=last.split('.')[0];d=key[ord,branch,int(n),who]
        buf=f.read_bytes(); assert len(buf)==128256*4 and sha(f)==d['adapted_sha256']
        floats=struct.unpack('<128256f',buf)
        assert abs(floats[1206]-d['z_cl'])<4e-6 and abs(floats[1589]-d['z_cr'])<4e-6
        top=max(range(len(floats)),key=floats.__getitem__);assert top==d['top']
        ahead=[i for i,v in enumerate(floats) if v>max(floats[1206],floats[1589])]
        assert set(ahead)==set(d['other_tokens_above_both'])
        logz=floats[top]+math.log(math.fsum(math.exp(v-floats[top]) for v in floats))
        assert abs(d['logp_cl']-(floats[1206]-logz))<1e-11 and abs(d['logp_cr']-(floats[1589]-logz))<1e-11
        assert raw_samples[f.name]==sha(f)
    fork={}
    def state(order,branch,n):return {s:key[order,branch,n,s] for s in 'AB'}
    pol={}
    inj=tsv(raw/'injury.tsv')
    changes=[]
    for ord in ('AB','BA'):
        fork[ord]={k:state(ord,k,48 if k=='untouched' else 49) for k in ('untouched','target','neighbor')}
        for case in 'AB':
            z=fork[ord]['untouched'][case]
            for branch in ('target','neighbor'):
                result=fork[ord][branch][case]
                result['change_vs_noop_margin']=result['margin']-z['margin']
                result['change_vs_noop_correct_logp']=result['logp_clapper' if case=='A' else 'logp_cradle']-z['logp_clapper' if case=='A' else 'logp_cradle']
        bymetric={k:{v:Counter() for v in 'AB'} for k in ('margin','object_logp')}
        same=Counter();q=[]
        for i in range(96):
            taught=('AB' if ord=='AB' else 'BA')[i%2]; a,b=state(ord,'main',i),state(ord,'main',i+1)
            da=b['A']['margin']-a['A']['margin'];db=b['B']['margin']-a['B']['margin']
            la=b['A']['logp_clapper']-a['A']['logp_clapper'];lb=b['B']['logp_cradle']-a['B']['logp_cradle']
            kind='both_toward_cl' if da>0 and db>0 else 'both_toward_cr' if da<0 and db<0 else 'opposite_or_tied'
            same[kind]+=1
            cats={}
            for k,ds in [('margin',(da,-db)),('object_logp',(la,lb))]:
                t,n=ds if taught=='A' else ds[::-1];cat=count_outcomes(t,n)
                bymetric[k][taught][cat]+=1;cats[k]=cat
            if 'both_hurt' in cats.values():q.append(i)
            changes.append(dict(order=ord,update_before=i,taught=taught,delta_A_margin=da,delta_B_margin=db,delta_correct_logp_A=la,delta_correct_logp_B=lb,cl_direction=kind,**cats))
        matches=[r for r in inj if r['order']==ord]
        assert [int(r['from']) for r in matches]==q
        ag={k:dict(sum((Counter(v) for v in bymetric[k].values()),Counter())) for k in bymetric}
        contrasts = [state(ord,'main',n) for n in range(97)]
        separations = [s['A']['margin']-s['B']['margin'] for s in contrasts]
        label = dict(measured_states=len(contrasts),
                     both_correct_first_piece=sum(s['A']['top']==1206 and s['B']['top']==1589 for s in contrasts),
                     both_correct_in_two_candidate_margin=sum(s['A']['margin']>0>s['B']['margin'] for s in contrasts),
                     min_margin_A_minus_B=min(separations),max_margin_A_minus_B=max(separations))
        label['both_prefer_correct_full_object']=sum(s['A']['logp_clapper']>s['A']['logp_cradle'] and
                                                    s['B']['logp_cradle']>s['B']['logp_clapper'] for s in contrasts)
        pol[ord]=dict(ordered_binding=label,margin_directions=dict(same),by_taught_id=bymetric,all_updates=ag,optimizer_followup_updates=q,
            reset_step_on_same_gradient=dict(
                investigated=len(matches),
                margin_both_hurt_ordinary=sum(max(number(r,'ordinary_margin_A'),number(r,'ordinary_margin_B'))<0 for r in matches),
                margin_both_hurt_fresh_Adam=sum(max(number(r,'reset_margin_A'),number(r,'reset_margin_B'))<0 for r in matches),
                logp_both_hurt_ordinary=sum(max(number(r,'ordinary_logp_A'),number(r,'ordinary_logp_B'))<0 for r in matches),
                logp_both_hurt_fresh_Adam=sum(max(number(r,'reset_logp_A'),number(r,'reset_logp_B'))<0 for r in matches),
                local_training_kl_decreases_after_ordinary=sum(number(r,'train_KL_ordinary_after')<number(r,'train_KL_before') for r in matches),
                local_training_kl_decreases_after_reset=sum(number(r,'train_KL_reset_after')<number(r,'train_KL_before') for r in matches),
                interpretation='Descriptive counterfactual on the same parameters and accumulated gradient. Resetting both moments and optimizer age also changes update magnitude. The scope is these selected adverse steps.'))
    with (raw/'changes.tsv').open('w') as f:
        write=csv.DictWriter(f,changes[0].keys(),delimiter='\t',lineterminator='\n');write.writeheader();write.writerows(changes)
    competitors={r['token_id']:text(r['piece_b64']) for r in tsv(raw/'competitors.tsv')}
    verify=dict(step28_midpoint_exact=True,step28_final_exact=True,history_exact_training_positions=len(mainrows),matched_hash_dimensions=['frozen base','source teacher','adapted student'],archived_step48_and_49_neighbor_matched=True,raw_margin_expected_sha256=raw_samples,work=read(raw/'work.json'),snapshot_hashes=golds)
    result=dict(verification=verify,by_order=pol,midpoint_forks=fork,competitors=competitors,notes='Margin = logit( cl) − logit( cr). Full object log probabilities sum the first and subsequent token at the correct continuing prefix. No punctuation or EOG included. A sign improving the taught id and deteriorating its sibling is evidence of a tradeoff at that forced prefix. Greedy answers are a separate outcome.')
    save(raw/'analysis.json',result)
    for ord in ('AB','BA'):
        print(ord,pol[ord]['margin_directions'],pol[ord]['all_updates'])
        print('midpoint, after A, after B:')
        for branch in ('untouched','target','neighbor'):print(branch,[(v['margin'],v['logp_clapper'],v['logp_cradle']) for v in fork[ord][branch].values()])
if __name__=='__main__':main(Path(sys.argv[1]).resolve())

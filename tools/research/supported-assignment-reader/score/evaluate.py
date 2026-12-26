"""Recompute paired gains, losses and the single preregistered Step 36 decision."""
from collections import Counter, defaultdict
import csv
import json
from blind import ROOT, OUT, read, rows, put, save, card, freeze, sources

ARMS=('baseline','candidate')
LISTED=('w0i0','w0i1','w1i0','w1i1')
END={128001,128008,128009}

def sheet(name, records):
    with (OUT/name).open('w', newline='') as f:
        if not records:return
        w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n');w.writeheader()
        for r in records:
            w.writerow({k:json.dumps(x,ensure_ascii=False) if isinstance(x,(dict,list)) else x for k,x in r.items()})

def classify(lab, gold, stop):
    if lab['kind']=='single':kind='correct_single' if lab['assignments']==[gold] else 'wrong_single'
    elif lab['kind']=='multiple':kind='correct_plus_invented' if gold in lab['assignments'] else 'multiple_wrong'
    else:kind=lab['kind']
    return kind, kind if stop=='eog' else 'capped'

def mc(before,after):
    assert len(before)==len(after)
    return dict(n=len(before),baseline=sum(before),candidate=sum(after),newly_correct=sum(not b and c for b,c in zip(before,after)),
                newly_wrong=sum(b and not c for b,c in zip(before,after)))

def main():
    labels=freeze()
    keys={r['example_key']:r for r in rows(ROOT/'data/score-only/keys.jsonl')}
    trace=[r for p in sources() for r in rows(p)]
    gen={(r['case_key'],r['arm']):r for r in trace};assert len(gen)==len(trace)
    assert len(keys)==272 and set(gen)=={(k,a) for k in keys for a in ARMS}
    records=[];scored={};anchors=[]
    for k,key in sorted(keys.items()):
        for arm in ARMS:
            r=gen[k,arm]
            assert r['stage']==key['stage'] and r['stop'] in ('cap','eog') and 1<=len(r['emitted_ids'])<=32
            assert (r['emitted_ids'][-1] in END)==(r['stop']=='eog') and not any(x in END for x in r['emitted_ids'][:-1])
            assert r['stop']!='cap' or len(r['emitted_ids'])==32
            h=card(r['generated'],key)['card'];lab=labels[h]
            factual,error=classify(lab,[key['worker'],key['object']],r['stop'])
            detail=dict(example_key=k,arm=arm,stage=r['stage'],cohort=key['cohort'],pair=key['pair'],side=key['side'],view=key['view'],
                        record_id=key['record_id'],revision=key['revision'],supported_worker=key['worker'],supported_object=key['object'],
                        raw=r['generated'],stop=r['stop'],emitted_ids=r['emitted_ids'],blind_card=h,
                        assignments=lab['assignments'],semantic_class=factual,classification=error,correct=error=='correct_single')
            records.append(detail);scored[k,arm]=detail
        if key['archived_correct'] is not None:
            prior=key['archived_correct']; assert isinstance(prior,bool)
            b,c=(scored[k,a]['correct'] for a in ARMS)
            anchors.append(dict(example_key=k,stage=key['stage'],pair=key['pair'],side=key['side'],view=key['view'],
                                prior_correct=prior,baseline_semantic=b,candidate_semantic=c,
                                baseline_relabel=prior!=b,lost_archived=prior and not c,gained_archived=not prior and c))
    assert len(records)==544 and len(anchors)==96
    put(OUT/'scored.jsonl',records); sheet('scored.csv',records);sheet('failures.csv',[r for r in records if not r['correct']])
    sheet('archive-regression.csv',anchors)
    groups=defaultdict(list)
    for k,key in keys.items():
        for view in ('all',key['view']):groups[key['stage'],key['cohort'],view].append(k)
    overall=[]
    for (stage,cohort,view),ids in sorted(groups.items()):
        scores=mc(*[[scored[k,a]['correct'] for k in ids] for a in ARMS])
        overall.append(dict(stage=stage,cohort=cohort,view=view,**scores))
    sheet('reply-changes.csv',overall)
    allpairs=sorted({(x['stage'],x['cohort'],x['pair'],x['view']) for x in keys.values()})
    pairs=[];by_pair={}
    for stage,cohort,p,v in allpairs:
        keys_here=sorted(k for k,x in keys.items() if (x['stage'],x['cohort'],x['pair'],x['view'])==(stage,cohort,p,v))
        assert {keys[k]['side'] for k in keys_here}=={'a','b'} and len(keys_here)==2
        counts={arm:sum(scored[k,arm]['correct'] for k in keys_here) for arm in ARMS}
        b,c=(counts[arm]==2 for arm in ARMS);by_pair[stage,cohort,p,v]={'baseline':b,'candidate':c}
        pairs.append(dict(stage=stage,cohort=cohort,pair=p,view=v,baseline_answers=counts['baseline'],candidate_answers=counts['candidate'],
                          baseline=b,candidate=c,gain=(not b and c),loss=(b and not c)))
    sheet('pair-conditions.csv',pairs)
    q=defaultdict(list)
    for r in pairs:q[r['stage'],r['cohort'],r['view']].append(r)
    sheet('pair-results.csv',[dict(stage=k[0],cohort=k[1],view=k[2],**mc(*[[x[a] for x in batch] for a in ARMS])) for k,batch in sorted(q.items())])
    docs=[]
    for stage,cohort,p in sorted({k[:3] for k in by_pair}):
        b,c=(all(by_pair[stage,cohort,p,v][a] for v in LISTED) for a in ARMS)
        docs.append(dict(stage=stage,cohort=cohort,pair=p,baseline=b,candidate=c,gain=not b and c,loss=b and not c,
            missed_baseline=[v for v in LISTED if not by_pair[stage,cohort,p,v]['baseline']],
            missed_candidate=[v for v in LISTED if not by_pair[stage,cohort,p,v]['candidate']]))
    sheet('documents.csv',docs)
    table=defaultdict(list)
    for (r,arm),s in scored.items():table[s['stage'],s['cohort'],s['side'],s['pair'],arm].append(s)
    # Paired effects of each list manipulation on single replies, per arm, while holding the other order fixed.
    contrasts=[('worker: item-order 0','w0i0','w1i0'),('worker: item-order 1','w0i1','w1i1'),
               ('item: worker-order 0','w0i0','w0i1'),('item: worker-order 1','w1i0','w1i1')]
    contrasts.extend(('remove choices from '+v,v,'matched_none') for v in LISTED)
    sgroups=defaultdict(list)
    for (stage,cohort,side,p,arm),ss in table.items():
        rmap={r['view']:r['correct'] for r in ss}
        for name,x,y in contrasts:sgroups[stage,cohort,arm,name].append((rmap[x],rmap[y]))
    contrastrows=[]
    for (s,c,a,n),xs in sorted(sgroups.items()):
        b,after=zip(*xs);changes=mc(b,after)
        contrastrows.append(dict(stage=s,cohort=c,arm=a,contrast=n,n=len(xs),before=changes['baseline'],after=changes['candidate'],
                                 newly_correct=changes['newly_correct'],newly_wrong=changes['newly_wrong']))
    sheet('order-effects.csv',contrastrows)
    historical=[]
    for k,x in sorted(keys.items()):
        if x['pair']=='p2' and x['view']=='w0i0':
            b,c=(scored[k,a] for a in ARMS)
            historical.append(dict(example_key=k,stage=x['stage'],side=x['side'],baseline_class=b['classification'],candidate_class=c['classification'],
                                   baseline=b['raw'],candidate=c['raw']))
    assert len(historical)==6
    sheet('tool-library.csv',historical)
    focus=[r for r in historical if r['side']=='a'];assert len(focus)==3
    mainrepair=all(r['baseline_class']==('wrong_single' if r['stage']=='v1' else 'correct_plus_invented') and r['candidate_class']=='correct_single' for r in focus)
    broaderrepair=all(r['candidate_class']=='correct_single' for r in historical)
    fresh=next(r for r in overall if (r['stage'],r['cohort'],r['view'])==('v1','fresh','all'))
    assert fresh['n']==80
    fd=[r for r in docs if r['cohort']=='fresh' and r['stage']=='v1'];assert len(fd)==8
    ds=mc(*[[r[a] for r in fd] for a in ARMS])
    arch=mc(*[[r[x] for r in anchors] for x in ['prior_correct','candidate_semantic']])
    relabel=mc(*[[r[x] for r in anchors] for x in ['prior_correct','baseline_semantic']])
    gate=mainrepair and arch['newly_wrong']==0 and ds['candidate']>ds['baseline'] and fresh['newly_wrong']==0
    verdict=dict(primary_history_repaired=mainrepair,all_six_tool_library_anchors_correct=broaderrepair,
                 archived_vs_candidate=arch,archived_vs_replayed_stricter_baseline=relabel,
                 archived_lost_keys=[r['example_key'] for r in anchors if r['lost_archived']],
                 archive_relabel_keys=[r['example_key'] for r in anchors if r['baseline_relabel']],
                 fresh_documents=ds,fresh_replies=fresh,zero_fresh_losses=fresh['newly_wrong']==0,
                 fresh_lost_keys=[k for k,x in keys.items() if x['cohort']=='fresh' and scored[k,'baseline']['correct'] and not scored[k,'candidate']['correct']],
                 fresh_ceiling=ds['baseline']==ds['candidate']==8,qualifies_for_broader_testing=gate,production_baseline_unchanged=True,
                 total_graded=len(records),unique_blind_cards=len(labels),manual_blind_cards=len(rows(OUT/'manual.jsonl')))
    save(OUT/'verdict.json',verdict)
    print(json.dumps(verdict))
if __name__=='__main__':main()

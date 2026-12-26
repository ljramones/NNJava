"""Recompute source qualification, matched supervision, per-position teacher signals and CPU/GPU stage costs from saved ledgers."""
import csv
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'score'))
from grade import extract
def rows(p):return [json.loads(line) for line in p.read_text().splitlines()]
def read(p):return json.loads(p.read_text())
def sheet(p, records,columns):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,lineterminator='\n');w.writeheader();w.writerows(records)
def main():
    out=ROOT/'fit/analysis';out.mkdir(exist_ok=True)
    costs=[];targets=[];docs=[];signals=[];losses=[]
    for fit in sorted((ROOT/'runs').glob('*-fit')):
        if not (fit/'complete.json').exists():continue
        done=read(fit/'complete.json');doc=done['pair'];source=read(fit/'source.json')
        examples=rows(ROOT/'data'/doc/'teach.jsonl')
        for r,ex in zip(source['rows'],examples,strict=True):
            spec=[dict(role=role,choices=sorted(t.casefold() for t in ex[c])) for role,c in [('worker','workers'),('item','objects')]]
            x,_=extract(r['generated'],spec)
            assert x==r['extracted'] and r['correct']==(x==[ex['worker'].casefold(),ex['object'].casefold()] and r['stop']=='eog')
        assert done['source_pass']==source['passed']==all(r['correct'] for r in source['rows'])
        d=dict(document=doc,source_pass=done['source_pass'],source_complete=sum(r['correct'] for r in source['rows']),source_preflight_seconds=done['source_seconds'],
               native_training_process_seconds=done['fit_seconds'])
        docs.append(d)
        if not d['source_pass']:continue
        work=read(fit/'work.json');samples=rows(fit/'targets.jsonl');teaching=rows(fit/'teacher-steps.jsonl');student=rows(fit/'student-steps.jsonl');states=rows(fit/'states.jsonl');paths=rows(fit/'paths.jsonl')
        token_map={(r['side'],tuple(r['prefix'])):r for r in samples}
        assert len(token_map)==len(samples)==work['target_positions'] and len(teaching)==work['teacher_steps']==96 and len(student)==384
        for i,r in enumerate(teaching):
            assert r['arm']=='preference-BA' and r['from']==i and r['to']==i+1
            for side,s in enumerate('ab'):
                share=[ix for ix in range(len(paths[side]['shared_state_ids'])) if (ix%2)==((i%2)^side^1)]
                assert len(share)==r[s]['shared_positions'] and len(paths[side]['branch_nodes'])==r[s]['factual_unique_prefixes']
        for side,label in enumerate('ab'):
            seq=[r for r in samples if r['side']==side];source_tokens=source['rows'][side]['emitted_ids']
            fact=paths[side]
            assert [p['token'] for p in seq]==source_tokens and len(seq)==len(source_tokens)
            for i,r in enumerate(seq):
                assert r['position']==i and r['prefix']==source_tokens[:i]
                own=states[r['state']]
                assert own['side']==side and own['teacher_sha256']==r['source_logits_sha256'] and own['base_sha256']==r['own_closed_prompt_sha256']
                assert own['source_top']==r['token'] and own['eog']==(i==len(seq)-1)
                peer=token_map.get((1-side,tuple(r['prefix'])))
                if peer:assert r['sibling_teacher_logits_sha256']==peer['own_teacher_logits_sha256']
                assert all(abs(r[arm+'_mixture_gold_p']-(r[arm+'_gold_p']+r['source_gold_p'])/2)<1e-14 for arm in ['ordinary','fivefold'])
                assert 0<=r['mixture_total_variation']<=0.5+1e-9
                if r['prefix']==fact['prefix_ids'] and r['token']==fact['correct_ids'][0]:
                    landmark='first_object_piece'
                elif own['eog']:landmark='stop'
                elif source_tokens[:len(fact['prefix_ids'])]==fact['prefix_ids'] and i<len(fact['prefix_ids']):landmark='opening'
                else:landmark='later_or_other'
                cols=['position','token','source_gold_p','ordinary_gold_p','fivefold_gold_p','ordinary_gold_rank','fivefold_gold_rank',
                      'ordinary_top','fivefold_top','ordinary_mixture_gold_p','fivefold_mixture_gold_p','mixture_total_variation']
                targets.append(dict(document=doc,side=label,landmark=landmark,**{k:r[k] for k in cols}))
            first=next((i for i,x in enumerate(seq) if x['prefix']==fact['prefix_ids'] and x['token']==fact['correct_ids'][0]),None)
            result=dict(document=doc,side=label,source_answer=source['rows'][side]['generated'],positions_including_stop=len(seq),first_object_position=first)
            for kind in ['source','ordinary','fivefold','ordinary_mixture','fivefold_mixture']:
                prob=[t[kind+'_gold_p'] for t in seq]
                result[kind+'_complete_source_token_log_probability']=sum(math.log(p) for p in prob)
                if first is not None:result[kind+'_probability_at_first_object_piece']=prob[first]
            result['ordinary_correct_argmax_at_all_source_positions']=all(t['ordinary_top']==t['token'] for t in seq)
            result['fivefold_correct_argmax_at_all_source_positions']=all(t['fivefold_top']==t['token'] for t in seq)
            for name in ['ordinary','fivefold']:
                result[name+'_first_wrong_source_index']=next((i for i,x in enumerate(seq) if x[name+'_top']!=x['token']),None)
            signals.append(result)
        for order in ['AB','BA']:
            ref=None
            for arm in ['ordinary','fivefold']:
                name=arm+'-'+order; seq=[r for r in student if r['arm']==name]
                assert len(seq)==96 and [r['update'] for r in seq]==list(range(1,97))
                plan=[]
                for i,r in enumerate(seq):
                    side=(i%2)^int(order=='BA'); assert r['side']==side and r['positions']==len(source['rows'][side]['emitted_ids'])
                    plan.append([side,r['positions']])
                if ref is not None:assert ref==plan
                ref=plan
                positions=sum(x[1] for x in plan);assert positions==work['students'][name]['backwards']==work['students'][name]['positions']
                for side,label in enumerate('ab'):
                    side_steps=[r for r in seq if r['side']==side]
                    assert len(side_steps)==48
                    losses.append(dict(document=doc,arm=arm,order=order,side=label,
                                       first_step=side_steps[0]['update'],first_mean_kl=side_steps[0]['objective'],
                                       midpoint_step=side_steps[23]['update'],midpoint_preupdate_mean_kl=side_steps[23]['objective'],
                                       last_step=side_steps[-1]['update'],last_preupdate_mean_kl=side_steps[-1]['objective']))
                costs.append(dict(document=doc,arm=arm,order=order,steps=96,supervised_positions=positions,matched_complete_trajectories_a=48,matched_complete_trajectories_b=48,
                                  student_head_compute_s=work['students'][name]['compute_ns']/1e9,shared_teacher_source_and_closed_capture_s=work['teacher_capture_ns']/1e9,
                                  shared_teacher_fit_s=work['teacher_fit_ns']/1e9,shared_target_construction_s=work['target_cache_ns']/1e9,
                                  complete_student_fit_stage_s=work['student_fit_ns']/1e9))
        snapshots=done['snapshots']
        assert len(snapshots)==15
        for arm in ['ordinary','fivefold']:
            for order in ['AB','BA']:
                assert snapshots[f'{arm}-{order}/start.bin']==snapshots['ordinary-AB/start.bin']
        assert snapshots['ordinary-AB/start.bin']!=snapshots['preference-BA/start.bin']
    if not docs:raise ValueError('no completed documents')
    sheet(out/'source.csv',docs,list(docs[0]))
    sheet(out/'student-fit.csv',losses,list(losses[0]) if losses else ['document','arm','order','side'])
    sheet(out/'work.csv',costs,list(costs[0]) if costs else ['document','arm','order','steps','supervised_positions'])
    sheet(out/'teaching-signals.csv',targets,list(targets[0]) if targets else ['document','side','landmark','position'])
    sheet(out/'source-paths.csv',signals,list(dict.fromkeys(k for r in signals for k in r)) or ['document','side'])
    summary=dict(documents=len(docs),source_passes=sum(d['source_pass'] for d in docs),student_updates=sum(v['steps'] for v in costs),
                 student_backwards=sum(v['supervised_positions'] for v in costs),teacher_updates=sum(d['source_pass'] for d in docs)*96,
                 supervised_positions_per_training_cycle=len(targets),cost_rows=len(costs),first_object_piece_rows=sum(x['landmark']=='first_object_piece' for x in targets))
    (out/'checks.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))
if __name__=='__main__':main()

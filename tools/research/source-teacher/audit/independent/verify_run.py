"""Independent per-position, context-identity and pair-scoring audit for Step 26."""
import argparse, collections, hashlib, itertools, json, math, struct, sys
from fractions import Fraction
from pathlib import Path

def records(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s]
def jread(p): return json.loads(p.read_text())
def digest(b): return hashlib.sha256(b).hexdigest()
def prefix(seq): return digest(struct.pack('>'+str(len(seq))+'I',*seq))
def draw(arm,ident,pos):
    seed=26001+int(arm[len('random'):])
    integer=int.from_bytes(hashlib.sha256(f'step26|{seed}|{ident}|{pos}'.encode()).digest()[:8],'big')
    return (integer//2048)/(2**53)
def prob(logits):
    big=max(logits); x=[math.exp(f-big) for f in logits]; total=math.fsum(x)
    return [f/total for f in x]
def js(a,b):
    def terms():
        for x,y in zip(a,b):
            ref=(x+y)/2
            if x:yield .5*x*math.log(x/ref)
            if y:yield .5*y*math.log(y/ref)
    return math.fsum(terms())
def expected_paths(split,arm,phase):
    if arm=='student':
        return ('student','source') if split=='dev' else ('student',None)
    if arm=='student_only':return 'student',None
    if arm in ('key','source','irrelevant'):return None,arm
    if arm in ('dual_source','jsd','firstonly') or arm.startswith('random'):return 'student','source'
    raise ValueError(arm)
def vector(d,posmap):
    v=jread(d/'audit-vectors.json')
    s=(d/'audit-student.f32').read_bytes();t=(d/'audit-source.f32').read_bytes()
    assert len(s)==len(t)==128256*4
    assert digest(s)==v['student_sha256'] and digest(t)==v['source_sha256']
    ls=struct.unpack('<128256f',s);lt=struct.unpack('<128256f',t)
    p=prob(ls);q=prob(lt);stat=js(p,q)
    row=posmap[v['id'],'jsd'][v['pos']]
    assert math.isclose(stat,row['jsd'],rel_tol=1e-10,abs_tol=2e-13)
    assert row['student_logits_sha256']==v['student_sha256'] and row['source_logits_sha256']==v['source_sha256']
    assert row['student_top']==max(range(len(p)),key=ls.__getitem__)
    assert row['source_top']==max(range(len(q)),key=lt.__getitem__)
    tok=row['token']
    assert math.isclose(row['student_p'],p[tok],rel_tol=1e-10) and math.isclose(row['source_p'],q[tok],rel_tol=1e-10)
    return {'vocab':len(p),'jsd_nats_recomputed':stat,'jsd_nats_recorded':row['jsd'],'absolute_error':abs(stat-row['jsd'])}
def check(root,phases):
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(root/'data'))
    from rubric import extract_answer
    key=collections.defaultdict(dict);inputs={};outcomes=collections.defaultdict(dict);hashes={};observations=collections.Counter()
    disagreements=[];phase_results={}; costs=collections.defaultdict(collections.Counter)
    for phase in phases:
        split='fresh' if phase in ('fresh','keyfresh') else 'dev'
        d=root/'model/results'/phase
        cmd=jread(d/'command.json'); assert cmd['phase']==phase
        tau=cmd['threshold'];rate=cmd['rate']
        if phase in ('devswitch','fresh'):assert tau==jread(root/'score/frozen-tau.json')['threshold']
        if phase in ('devrandom','fresh'):assert rate==jread(root/'score/frozen-rate.json')['rate']
        if split not in key:key[split]={r['id']:r for r in records(root/'data/evaluator'/f'{split}.jsonl')}
        jobs={}
        for line in (d/'jobs.tsv').read_text().splitlines():
            ident,arm,a,b=line.split('\t');job=(ident,arm);assert job not in jobs
            channels=expected_paths(split,arm,phase)
            for actual,expected in zip([a,b],channels):
                if expected is None:
                    assert actual==''
                    continue
                if (split,expected) not in inputs:
                    rows=records(root/'data/inputs'/f'{split}-{expected}.jsonl')
                    inputs[split,expected]={r['id']:r['prompt_ids'] for r in rows}
                assert list(map(int,actual.split(',')))==inputs[split,expected][ident]
            jobs[job]=channels
        poslist=records(d/'positions.jsonl');positions=collections.defaultdict(list)
        for r in poslist:positions[r['id'],r['arm']].append(r)
        answers=records(d/'answers.jsonl')
        adict={(a['id'],a['arm']):a for a in answers}
        assert len(adict)==len(answers) and set(jobs)==set(adict)==set(positions)
        shared=0; coins=0; constrained=0
        for job,channels in jobs.items():
            ident,arm=job;a=adict[job];rows=positions[job]
            emitted=[];selected=0
            assert len(rows)==a['position_count'] and 1<=len(rows)<=8
            for i,p in enumerate(rows):
                assert i==p['pos'] and prefix(emitted)==p['prefix_sha256']
                for field,channel in zip(('student','source'),channels):
                    sha=p[field+'_logits_sha256'];top=p[field+'_top']
                    if channel is None:
                        assert sha is None and top is None and p[field+'_p'] is None
                    else:
                        assert isinstance(sha,str) and len(sha)==64 and 0<=top<128256
                        prompt=tuple(inputs[split,channel][ident]);hist=(prompt,tuple(emitted))
                        if hist in hashes:
                            shared+=1
                            if hashes[hist]!=(sha,top):
                                disagreements.append([phase,ident,arm,i,field,prefix(emitted),hashes[hist],(sha,top)])
                        else:hashes[hist]=(sha,top)
                        observations[hist]+=1
                if all(channels):
                    assert p['jsd'] is not None and 0<=p['jsd']<=math.log(2)+1e-12
                else: assert p['jsd'] is None
                use=channels[0] is None or arm=='dual_source'
                if arm=='jsd':use=p['jsd']>=tau;constrained+=1
                if arm=='firstonly':use=i==0;constrained+=1
                if arm.startswith('random'):
                    val=draw(arm,ident,i);assert val==p['random_uniform']
                    use=val<rate;coins+=1
                else:assert p['random_uniform'] is None
                assert use==p['teacher'] and p['token']==p['source_top' if use else 'student_top']
                assert math.isfinite(p['chosen_prob']) and 0<p['chosen_prob']<=1
                assert p['chosen_prob']==p['source_p' if use else 'student_p']
                eog=p['token'] in (128001,128008,128009)
                assert eog==p['eog'] and p['stop']==(eog or i==7) and p['stop']==(i==len(rows)-1)
                selected+=int(use);emitted.append(p['token'])
                assert prefix(emitted)==p['after_prefix_sha256']
            assert emitted==a['emitted_ids'] and selected==a['teacher_calls_selected']
            assert a['stop']==('eog' if rows[-1]['eog'] else 'limit')
            for name,channel in zip(('student','source'),channels):
                assert a['work'][name+'_prefill_tokens']==(0 if channel is None else len(inputs[split,channel][ident]))
                assert a['work'][name+'_decode_calls']==(len(emitted)-1 if channel else 0)
            w=a['work']; assert sum(v['decode_ns_s'] for v in rows)==w['student_decode_ns']
            assert sum(v['decode_ns_t'] for v in rows)==w['source_decode_ns']
            analysis_ns=sum(v['analysis_ns'] for v in rows)
            assert analysis_ns + sum(w[k] for k in ('student_decode_ns','source_decode_ns','student_prefill_ns','source_prefill_ns'))<=a['elapsed_ns']
            assert all(v['decode_ns_s']==0 and v['decode_ns_t']==0 for v in rows if v['stop'])
            usage=costs[phase+'/'+arm];usage.update({'answers':1,'positions':len(rows),'selected_teacher':selected,'decisions_before_eog':sum(not v['eog'] for v in rows),'eog_tokens':sum(v['eog'] for v in rows),'teacher_changes_argmax':sum(v['teacher'] and v['student_top'] is not None and v['source_top']!=v['student_top'] for v in rows),'first_position_teacher':int(rows[0]['teacher']),'first_position_argmax_differs':int(all(channels) and rows[0]['source_top']!=rows[0]['student_top']),'positions_after_first_teacher':sum(v['teacher'] for v in rows[1:]),'elapsed_ns':a['elapsed_ns'],'analysis_ns':analysis_ns,**w})
            ref=key[split][ident];pred=extract_answer(a['generated']);gold=ref['answer']
            if phase!='smoke':
                assert ident not in outcomes[split,arm]
                outcomes[split,arm][ident]=pred==gold
        comp=jread(d/'complete.json')
        assert sum(v['work']['student_decode_calls']+v['work']['source_decode_calls'] for v in answers)==comp['measured_decode_calls']
        assert comp['positions']==len(poslist) and comp['rollouts']==len(answers)
        log=(d/'java.log').read_text()
        for metric,size in comp['peak_bytes'].items():
            matching=[s for s in log.splitlines() if s.strip().endswith(metric)]
            assert len(matching)==1 and int(matching[0].split()[0])==size
        phase_results[phase]=dict(peak_bytes=comp['peak_bytes'],elapsed_seconds=comp['elapsed_seconds'],answers=len(answers),positions=len(poslist),repeated_context_hash_checks=shared,
                                  random_coin_checks=coins,jsd_or_firstonly_choices=constrained)
        if (d/'audit-vectors.json').is_file():phase_results[phase]['raw_vector_recheck']=vector(d,positions)
    # Verify the calibration from the original closed-book trajectories without gold.
    calibration={}
    if 'devswitch' in phases and 'dev' in phases:
        vals=[v['jsd'] for v in records(root/'model/results/dev/positions.jsonl') if v['arm']=='student']
        u=sorted(set(vals));cuts=[(x+y)/2 for x,y in zip(u,u[1:])]
        tau=min(cuts,key=lambda v:(abs(sum(y>=v for y in vals)/len(vals)-.5), -v)) if cuts else u[0]
        assert jread(root/'score/frozen-tau.json')['threshold']==tau
        calibration['tau']=tau;calibration['shadow_positions']=len(vals)
        if 'devrandom' in phases:
            sw=[p for p in records(root/'model/results/devswitch/positions.jsonl') if p['arm']=='jsd']
            rate=sum(x['teacher'] for x in sw)/len(sw)
            assert rate==jread(root/'score/frozen-rate.json')['rate']
            calibration['dev_intervention_rate']=rate
    score={}
    for (split,arm),items in sorted(outcomes.items()):
        assert set(items)==set(key[split])
        pair=collections.defaultdict(list);orig=collections.defaultdict(list)
        for ident,val in items.items():
            goldrow=key[split][ident];group=(goldrow['pair'],goldrow['task'])
            pair[group].append(val)
            if (split,'student') in outcomes:orig[group].append(outcomes[split,'student'][ident])
        assert all(len(group)==2 for group in pair.values())
        pertask=collections.defaultdict(lambda:collections.Counter())
        itemtrans=collections.Counter()
        for ident,ok in items.items():
            task=key[split][ident]['task'];pertask[task]['questions']+=1;pertask[task]['correct_answers']+=int(ok)
            if (split,'student') in outcomes:
                before=outcomes[split,'student'][ident]
                itemtrans[('same_success' if ok else 'same_failure') if ok==before else ('rescues' if ok else 'regressions')]+=1
        for (_,task),group in pair.items():
            pertask[task]['question_pairs']+=1;pertask[task]['complete_pairs']+=int(all(group))
        ans=dict(items=sum(items.values()),items_total=len(items),pairs=sum(all(g) for g in pair.values()),pairs_total=len(pair),doc_transitions={},by_task=dict(pertask),individual_transitions_from_student=dict(itemtrans))
        if orig:
            for (doc,qtype),case in pair.items():
                counts=ans['doc_transitions'].setdefault(doc,{'rescues':0,'regressions':0,'same_success':0,'same_failure':0})
                prior=all(orig[doc,qtype]);after=all(case)
                counts[('same_success' if prior else 'same_failure') if prior==after else ('rescues' if after else 'regressions')]+=1
        score[split+'/'+arm]=ans
    contrasts={}
    for split in sorted({s for s,a in outcomes}):
        def totals(arm):
            rows=score.get(split+'/'+arm,{}).get('doc_transitions',{})
            return {d:Fraction(v['rescues']+v['same_success'],2) for d,v in rows.items()}
        per={a:totals(a) for s,a in outcomes if s==split}
        if all('random'+str(i) in per for i in range(4)):
            per['mean-random']={d:sum(per['random'+str(i)][d] for i in range(4))/4 for d in per['random0']}
        for a,b in [('source','student'),('jsd','mean-random'),('firstonly','jsd'),('jsd','source'),('key','student'),('irrelevant','student')]:
            if not per.get(a) or not per.get(b):continue
            doc=sorted(per[a])
            deltas=[per[a][d]-per[b][d] for d in doc]
            observed=sum(deltas);n=len(doc); assert n==8
            extreme=sum(abs(sum(k*x for k,x in zip(sg,deltas)))>=abs(observed) for sg in itertools.product((-1,1),repeat=n))
            contrasts[split+'/'+a+'-minus-'+b]={'mean_fraction_difference':float(observed/n),'exact_p_two_sided':extreme/2**n,'wins':sum(x>0 for x in deltas),'ties':sum(x==0 for x in deltas),'losses':sum(x<0 for x in deltas),'n_documents':n,'document_effects':{d:float(x) for d,x in zip(doc,deltas)}}
    report={'phases':phase_results,'per_phase_arm_cost_and_positions':dict(costs),'paired_document_contrasts':contrasts,'calibration_recomputed_without_labels':calibration,'shared_input_and_emitted_suffix_logit_identity':{'context_positions':len(hashes),
            'repeated_checks':sum(n-1 for n in observations.values()),'distinct_shared_positions':sum(n>1 for n in observations.values()),'mismatches':len(disagreements),
            'mismatch_examples':disagreements[:10]},'blind_score_and_student_transitions':score}
    return report
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('root',type=Path);cli.add_argument('--phases',nargs='+',required=True)
    cli.add_argument('--out',type=Path,required=True);a=cli.parse_args()
    r=check(a.root,a.phases);a.out.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({'phases':r['phases'],'identity':r['shared_input_and_emitted_suffix_logit_identity'],'counts':{k:v['pairs'] for k,v in r['blind_score_and_student_transitions'].items()}}))
    if r['shared_input_and_emitted_suffix_logit_identity']['mismatches']:raise SystemExit(1)

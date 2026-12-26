"""Exercise scoring, blind comparisons and decision gates on toy data; no model data."""
import hashlib, json, math, struct
import analysis as a
docs={str(i):0.5 for i in range(8)}
families={str(i):str(i//2) for i in range(8)}
x=a.effect(docs,families)
assert x['two_sided_exact_p']==2/256 and x['mean']==.5 and x['paired_document_bootstrap_95']==[.5,.5]
assert a.effect({i:0 for i in docs},families)['two_sided_exact_p']==1
costs={'work':{},'elapsed_ns':4_000_000,'position_count':2,'teacher_calls_selected':1,'stop':'eog'}
assert a.summ_cost([costs])['teacher_rate']==.5
seq=[10,128009];cfg=[.4,.001]
pos=[]
for i,t in enumerate(seq):
    teacher=i==0
    def prefix(s):return hashlib.sha256(b''.join(struct.pack('>i',z) for z in s)).hexdigest()
    pos.append(dict(pos=i,token=t,prefix_sha256=prefix(seq[:i]),after_prefix_sha256=prefix(seq[:i+1]),eog=i==1,stop=i==1,teacher=teacher,jsd=cfg[i],source_top=(10 if not i else 128009),student_top=([11,128009][i]),chosen_prob=.75,source_p=.75,student_p=.75))
a.check_trajectory(('firstonly','example'),dict(emitted_ids=seq,position_count=2,teacher_calls_selected=1),pos,.2,.5)
a.check_trajectory(('jsd','example'),dict(emitted_ids=seq,position_count=2,teacher_calls_selected=1),pos,.2,.5)
assert a.switch_info([pos])['different_top_tokens']['rate']==1
assert a.switch_info([pos])['terminal']['rate']==0
print('Passed exact randomization, bootstrap, null variance, phase cost, common prefixes, greedy action, first-position and terminal intervention checks.')

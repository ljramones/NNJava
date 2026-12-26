from copy import deepcopy
from controller import difference, promote, keep, schedule_for
from outcomes import CHARGES, board, first_attainment

def panel(n=16):
    pairs=[dict(document_pair=str(i),family=str(i//4),task=task,complete=False,first_correct=False,
                later_correct=None if task=='short' else False,neighbor_correct=False)
            for i in range(n) for task in ('short','two')]
    return dict(pairs=pairs,retention=[dict(id='r0',correct=True),dict(id='r1',correct=False)],natural_end=2*n)
def change(a, j):
    for p in a['pairs'][:j]:
        p.update(complete=True,first_correct=True,neighbor_correct=True)
        if p['task']=='two': p['later_correct']=True
    return a
def cost(i,unit=1):
    return {k:i*(unit if k=='elapsed_seconds' else 1) for k in CHARGES}
def main():
    a=panel();b=change(deepcopy(a),4)
    d=difference(b,a)
    assert promote(d) and keep(d) and len(d['gained'])==4 and d['later']==2
    bad=deepcopy(b);bad['retention'][0]['correct']=False;d=difference(bad,a)
    assert not keep(d) and not promote(d)
    assert schedule_for('later')['successor']==['later','parent'] and schedule_for('parent')['successor']==['parent','later']
    assert first_attainment([a,a,b])['first_observed_stage']==2
    assert first_attainment([a,a,a])['right_censored']
    arms=['fixed-learner','fixed-search','successor']
    for win in (False,True):
        rows={w:[panel(),panel(),panel()] for w in arms}
        if win:
            for i in (1,2):change(rows['successor'][i],32)
        work={k:[cost(i) for i in range(3)] for k in arms}
        r=board(rows,work)
        assert r['decision']['advance_independent_confirmation']==win
    print("Selection, rollback, termination, attained-budget and document-level statistical edge cases passed.")
if __name__=="__main__":main()

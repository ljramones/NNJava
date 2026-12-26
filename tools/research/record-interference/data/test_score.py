"""Exercise the scorer and branch rules on artificial ledgers, without touching experiment outputs."""
import contextlib,io,json,shutil,tempfile
from pathlib import Path
import score
from grade import selftest
from representation import describe
def main():
    selftest()
    assert score.exact([1,1,1,1])['exact_two_sided_p']==.125
    assert score.exact([0,0,0,0])['exact_two_sided_p']==1
    dummy={('teach','a'):(1,0),('teach','b'):(0,1),('test','a'):(2,0),('test','b'):(0,2)}
    assert describe(dummy)['identity_assignment']=='correct'
    dummy['test','a'],dummy['test','b']=dummy['test','b'],dummy['test','a']
    assert describe(dummy)['identity_assignment']=='reversed'
    orig=score.DATA
    with tempfile.TemporaryDirectory() as temp:
        try:
            score.DATA=Path(temp)/'data';score.DATA.mkdir();score.RUNS=Path(temp)/'runs';shutil.copyfile(orig/'grade.py',score.DATA/'grade.py')
            for p in ('bell','p1','p2','p3','p4'):
                d=score.DATA/p;d.mkdir();shutil.copyfile(orig/p/'eval-keys.jsonl',d/'eval-keys.jsonl')
                keys=score.rows(d/'eval-keys.jsonl')
                q=score.RUNS/(p+'-fixed-cold');q.mkdir(parents=True)
                (q/'complete.json').write_text('{}')
                out=[]
                conditions=[('start','common',0)]+[(s,o,k) for s in score.SCHEDULES for o in score.ORDERS for k in (48,96)]
                for s,o,k in conditions:
                    for key in keys:
                        vals=[f['answer'] for f in key['fields']]
                        text=' takes '.join(vals) if (s=='joint' and k==96) or key['task']=='retention' else 'unknown'
                        out.append(dict(id=key['id'],schedule=s,order=o,step=k,stop='eog',generated=text))
                score.lines(q/'answers.jsonl',out)
            with contextlib.redirect_stdout(io.StringIO()):
                delta=score.score('fixed')
            assert delta['trigger_live_fresh'] and delta['behavioral_qualification_this_mode'] and not delta['trigger_representation']
            assert delta['heldout_final_net_joint_minus_alternating_over_orders']==8
            x=json.loads((score.DATA/'results/fixed/contrasts.json').read_text())
            assert x['test-96']['paired_stats']['exact_two_sided_p']==.125
        finally:
            score.DATA=orig;score.RUNS=orig.parent/'runs'
    print('17 inherited parser cases, exact sign-flip inference, distance identity, synthetic complete-score pipeline and branch checks passed.')
if __name__=='__main__':main()

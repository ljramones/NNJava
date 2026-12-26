"""Exercise both wording gates, strict field matching and separate no-list validation without the model."""
import json,sys,tempfile
from pathlib import Path
from analyze import prepare,approved,summary,rows,write,lines,PAIRS,VIEWS
from no_list import test
from grade import selftest
def run():
    selftest();test()
    data=Path(__file__).resolve().parents[1]/'data'
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);(root/'data').symlink_to(data,target_is_directory=True)
        for p in PAIRS:
            out=root/'runs'/f'{p}-cold';out.mkdir(parents=True)
            keys=rows(data/p/'eval-keys.jsonl')
            ans=[]
            for k in keys:
                for arm,order,step in [('parent','common',0),('teacher','common',0)]+[(a,o,n) for o in ['AB','BA'] for a in ['kl','preference'] for n in [48,96]]:
                    ret=k['template']=='retention'
                    if ret and arm=='teacher':continue
                    gold=[f['answer'] for f in k['fields']]
                    txt=gold[0] if ret else gold[0].capitalize()+' takes the '+gold[1]+'.'
                    if not ret and arm not in ('preference','teacher') and k['side']=='b':
                        txt=gold[0]+' takes the '+next(v for v in k['fields'][1]['choices'] if v!=gold[1])+'.'
                    if not ret and arm=='preference' and k['template']=='no_list' and k['side']=='a':
                        txt+=' Stan takes another item.'
                    ans.append(dict(id=k['id'],arm=arm,order=order,step=step,generated=txt,emitted_ids=[1],stop='eog'))
            lines(out/'answers.jsonl',ans);write(out/'complete.json',dict(exit=0))
        out=root/'score/results';reviews=prepare(root,out,PAIRS)
        lines(out/'manual-annotations.jsonl',[dict(card=i,status='invalid',fields=[None,None],reason='Two distinct assignments') for i in sorted(reviews)])
        approved(root,out,PAIRS,True)
        decision=summary(root,out,PAIRS);assert decision['advance_to_independent_confirmation']
        prim=next(x for x in rows(out/'document-results.jsonl') if x['sample']=='standard' and x['pair']=='p1' and x['order']=='AB' and x['arm']=='preference' and x['step']==96)
        assert prim['passed'] and not prim['views']['no_list']['complete']
        assert len(reviews)==16//2
    print('Matched thresholds, sole no-list assertions and 17 inherited tests passed.')
if __name__=='__main__':run()

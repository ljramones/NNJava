"""Exercise the frozen selection rules without using any model or test instance."""
from pathlib import Path
import tempfile
import run
from unittest.mock import patch

class FakeTime:
    def __init__(self):self.ns=0
    def spend(self,n):self.ns+=n
    def now(self):return self.ns

class IntLogit:
    def __init__(self,token):self.token=token
    def argmax(self):return self
    def item(self):return self.token

class Model:
    stop_ids={99}
    def __init__(self,clk,draft,review):
        self.t=clk;self.generations=(draft,review);self.i=0
    def render(self,text):
        self.tokens=self.generations[self.i];self.i+=1
        self.t.spend(2);return [101]
    def prefill(self,ids):
        self.t.spend(10)
        return IntLogit(self.tokens[0]),1
    def decode(self,token,cache):
        self.t.spend(10);return IntLogit(self.tokens[cache]),cache+1
    def detokenize(self,seq):
        self.t.spend(1)
        return '<|im_start|>assistant\n<think>\n' if seq==[101] else ' '.join(map(str,seq))

def trial(deadline,draft,review,cap=3):
    clk=FakeTime();m=Model(clk,draft,review)
    case=dict(id='dev-X',pair_id='pair',side='a',family='fact_swap',prompt='demo')
    with patch.object(run,'monotonic_ns',clk.now):
        return run.query(m,'cpu','test',case,0,cap,deadline,'{question} {draft}')

def main():
    first=trial(None,[1,99],[99])
    assert first['draft']['emitted_ids']==[1,99] and first['draft']['elapsed_ns']==23
    assert first['draft']['thinking_prefilled'] and first['review'] is None and first['equal_cost_ns'] is None
    late=trial(14,[1,3,99],[99])
    assert late['equal_selected'] is None and late['equal_cost_ns']==22 and late['ordinary_cost_ns']==33 and late['review'] is None
    early=trial(46,[1,99],[2,99])
    assert early['equal_selected']=='review' and early['review']['text']=='2' and early['equal_cost_ns']==46
    late_review=trial(34,[1,99],[7,99])
    assert late_review['equal_selected']=='draft' and late_review['review']['stop']=='deadline' and late_review['equal_cost_ns']==36
    cap_review=trial(70,[1,99],[3,4,5])
    assert cap_review['equal_selected']=='draft' and cap_review['review']['stop']=='cap' and cap_review['equal_cost_ns']==56
    both_cap=trial(70,[2,4,8],[1,3,5]); assert both_cap['equal_selected'] is None and both_cap['equal_cost_ns']==66
    capped_late=trial(40,[2,4,8],[1,99]); assert capped_late['equal_selected'] is None and capped_late['review']['stop']=='deadline'
    reparable_cap=trial(50,[4,5,6],[99]);assert reparable_cap['draft']['stop']=='cap' and reparable_cap['equal_selected']=='review'
    assert run.percentile90(list(range(16)))==14 and run.percentile90([27])==27
    example=run.panel(run.ROOT/'data/development.jsonl',8)
    for arms in [['qwen','loopres'],['qwen','loopres','matched']]:
        seq=run.schedule(example,arms)
        assert len(seq)==16*len(arms) and len({(r['id'],a) for r,a,_ in seq})==len(seq)
        assert all(len({r['id'] for r,a,s in seq[i:i+len(arms)]})==1 for i in range(0,len(seq),len(arms)))
    with tempfile.TemporaryDirectory() as testdir:
        d=Path(testdir);p=d/'observations.jsonl';run.append(p,{'valid':1})
        with p.open('ab') as f:f.write(b'{"partial')
        with patch.object(run,'RUNS',d):assert run.journal(p)==[{'valid':1}]
        assert len(list(d.glob('*.fragment')))==1
    print('Verified full first attempt, deadline miss, exact-boundary reconsideration, partial review, on-time cap, inclusive p90, arm scheduling and interrupted-ledger recovery.')

if __name__=='__main__':main()

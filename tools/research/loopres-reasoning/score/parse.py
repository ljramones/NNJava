"""Arm-blind grammar for final answers; input never includes the correct label."""
import re

END_CHAT=re.compile(r'(?:<\|im_end\|>|<\|endoftext\|>|</s>)\s*$')
PREFIX=re.compile(r'^(?:(?:the\s+)?(?:final\s+)?(?:answer|state|district)\s*(?::|is\s+)|final\s*:)\s*',re.I)
def unwrap(s):
    # Allow common formatting around a final label or answer marker.
    s=s.strip().replace('**','').replace('__','').replace('`','').strip()
    s=s.strip(' .!').strip()
    for left,right in [(r'\(',r'\)'),(r'\[',r'\]'),('$','$'),(r'\boxed{','}'),(r'\text{','}'),(r'\mathrm{','}'),('"','"'),("'","'"),('“','”')]:
        if s.startswith(left) and s.endswith(right):s=s[len(left):-len(right)].strip()
    return s.strip(' .!').strip()
def token(text,opts):
    s=unwrap(text)
    s=unwrap(PREFIX.sub('',s,count=1));s=unwrap(s)
    return next((v for v in opts if s.casefold()==v.casefold()),None)
def parse(text,stop,opts,thinking_prefilled=False):
    if stop!='eog':return {'choice':None,'reason':stop}
    text=text.strip()
    while END_CHAT.search(text):text=END_CHAT.sub('',text).strip()
    if '</think>' in text:
        text=text.rsplit('</think>',1)[1].strip()
    elif thinking_prefilled or '<think>' in text:
        return dict(choice=None,reason='unfinished_reasoning')
    if not text:return dict(choice=None,reason='empty_final')
    ls=[s.strip() for s in text.splitlines() if s.strip()]
    if any('<think>' in s for s in ls):
        return dict(choice=None,reason='unfinished_reasoning')
    last=token(ls[-1],opts)
    if last is None:return dict(choice=None,reason='missing_or_ambiguous_final')
    for earlier in ls[:-1]:
        if PREFIX.match(unwrap(earlier)):
            x=token(earlier,opts)
            if x is None or x!=last:return dict(choice=None,reason='conflicting_final_answers')
    return dict(choice=last,reason='parsed')

def selftest():
    o=['Ash','Bay','Oak','Reed']
    for s in ['Answer: Ash.','**Answer:** Ash','Ash',r'\boxed{\text{Ash}}','<think>Bay or Oak</think>\nAnswer: Ash<|im_end|>',
              'As the record shows, only one state remains.\nThe final answer is Ash.']:
        assert parse(s,'eog',o)['choice']=='Ash',s
    for s in ['Answer: Ash or Bay.','<think>Answer: Ash','Answer: Bay\nAnswer: Ash','</think>', 'Ash\nMaybe Bay?',
              '<think>Answer: Ash</think>\nAnswer: Unknown','Answer: Ash and Oak.']:
        assert parse(s,'eog',o)['choice'] is None,s
    assert parse('Answer: Ash','cap',o)['choice'] is None
    assert parse('Answer: Ash','deadline',o)['choice'] is None
    assert parse('Answer: Ash','eog',o,True)['choice'] is None
    assert parse('some reasoning</think>Answer: Ash','eog',o,True)['choice']=='Ash'
if __name__=='__main__':selftest();print('Parser checks passed.')

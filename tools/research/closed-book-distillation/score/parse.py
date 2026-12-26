"""Arm-blind assertion extraction. Neither gold values nor arm IDs enter the parser."""
import re
import unicodedata

COLORS = ('red','blue','green','black')
UNCERTAIN = re.compile(r"\b(?:no|not|never|unclear|unsure|unknown|incorrect|wrong|maybe|perhaps|probably|possibly|either|or|unless|unavailable|cannot|unable|maybe|might|could|would guess)\b|n['’]t\b",re.I)
WORD = re.compile(r"\b[\w'-]+\b")
SMALL = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = dict(twenty=20,thirty=30,forty=40,fifty=50,sixty=60,seventy=70,eighty=80,ninety=90)
NUMBERS = {x:i for i,x in enumerate(SMALL)}
NUMBERS.update(TENS)
SMALL_SKIP = set('the a an answer is was word first last correct next comes alphabetically alphabet before after it in appears should be yes given position for would go my response result total equals number of words are there therefore and so'.split())

def normalize(text):
    return unicodedata.normalize('NFKC',text).casefold().strip()

def parse_field(text, choices):
    text=normalize(text)
    occurrences=[]
    for val in choices:
        term=normalize(val)
        matches=list(re.finditer(r'(?<![\w])'+re.escape(term)+r'(?![\w])',text))
        if matches:
            occurrences.append((term,matches[0].start()))
    if len(occurrences)!=1:
        return None,None
    val,pos=occurrences[0]
    # Other clauses can provide independent fields. Ambiguity within this clause invalidates the field.
    start=max(text.rfind(sep,0,pos) for sep in ('.','!','?',';',',','\n'))+1
    end=re.search(r'[.!?;,\n]',text[pos:])
    end=pos+end.start() if end else len(text)
    clause=text[start:end]
    if UNCERTAIN.search(clause) or text[end:end+1]=='?':
        return None,None
    return val,pos

def numeric_assertion(text):
    text=normalize(text).replace('−','-')
    suffix=re.split(r'(?:=|\b(?:equals|answer is|answer:|total is|result is|makes)\s*)',text)[-1]
    if UNCERTAIN.search(suffix):
        return None
    lex=re.findall(r'[+-]?\d+(?:\.\d+)?|[a-z]+',suffix)
    found=[]
    k=0
    while k<len(lex):
        t=lex[k]
        sign=-1 if t in ('minus','negative') else 1
        if sign<0:
            k+=1
            if k==len(lex):break
            t=lex[k]
        if re.fullmatch(r'[+-]?\d+(?:\.0+)?',t):
            found.append(str(sign*int(float(t))))
        elif t in NUMBERS:
            n=NUMBERS[t]
            if t in TENS and k+1<len(lex) and lex[k+1] in SMALL[1:10]:
                k+=1;n+=NUMBERS[lex[k]]
            found.append(str(sign*n))
        elif re.fullmatch(r'[+-]?\d+\.\d+',t):
            return None
        k+=1
    return found[0] if len(set(found))==1 else None

def lexical_assertion(text):
    t=normalize(text)
    first=re.split(r'[\n.!?;]',t,maxsplit=1)[0]
    if not first or UNCERTAIN.search(first):
        return None
    for pattern in (r'(?:the (?:first |second |third |middle |last |correct )?word|the answer|first|second|third|middle|last)\s*(?:is|:|would be)\s*[\x22\x27“‘]*([a-z]+)\b',
                    r'^[\x22\x27“‘]*([a-z]+)[\x22\x27”’]*\s+(?:(?:comes|appears|goes|is)\s+(?:first|last|before|after)|(?:is|would be)\s+the (?:first|last))\b'):
        m=re.search(pattern,first)
        if m:return m.group(1)
    words=[w for w in re.findall(r'[a-z]+',first) if w not in SMALL_SKIP]
    return words[0] if len(set(words))==1 else None

def parse(text,spec):
    if not isinstance(text,str): raise ValueError('generated must be a string')
    if spec.get('category')=='word-order':
        v=lexical_assertion(text);return [v],[None]
    if spec.get('category'):
        v=numeric_assertion(text);return [v],[None]
    pairs=[parse_field(text,f['choices']) for f in spec['fields']]
    return [p[0] for p in pairs],[p[1] for p in pairs]

def selftest():
    s={'fields':[{'choices':['birch','elm']},{'choices':COLORS}]}
    for t,want in [('Go to BIRCH, with the red seal.',['birch','red']),('Elm, then green.',['elm','green']),('Not birch. Green. Fresh forms only.',[None,'green']),('Use birch and elm. Paint it red. Other list: blue.',[None,None]),('Is it Elm? green.',[None,'green']),('The birchwood has a greenish hue.',[None,None]),('Choose black as the marking for elm.',['elm','black']),('Maybe elm and red.',[None,None]),('',[None,None])]:
        assert parse(t,s)[0]==want,(t,parse(t,s))
    for t,w in [('4 + 5 = 9.','9'),('The answer is twenty-one.','21'),('maybe three',None),('6 or 7',None),('-2','-2'),('seven.','7'),('2.2',None),('nine nine','9')]:
        assert numeric_assertion(t)==w,(t,numeric_assertion(t))
    for t,w in [('“Ember”.','ember'),('The first word is cedar.','cedar'),('Elm comes first.','elm'),('elm or oak',None),('I am unsure.',None)]:
        assert lexical_assertion(t)==w,(t,lexical_assertion(t))
    print('22 blind-parser tests passed')
if __name__=='__main__':
    selftest()

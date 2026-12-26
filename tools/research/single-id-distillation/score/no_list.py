"""Review unlabeled no-list completions for additional names and objects outside the local vocabulary."""
import hashlib
import json
import re

def blind_text(text):
    return re.sub(r'\b(?:R[0-9A-F]{9}|X[0-9A-F]{7})\b','<ID>',text,flags=re.I)

def card(text,vocab):
    redacted=blind_text(text)
    obj=dict(text=redacted,known_workers=sorted(vocab[0]),known_objects=sorted(vocab[1]))
    code=hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:20]
    return dict(card=code,**obj)
def simple(c):
    """Recognize exactly one assignment; any leftover text requires a blind semantic read."""
    t=c['text'].strip().casefold()
    w='('+ '|'.join(re.escape(x) for x in c['known_workers']) +')'
    o='('+ '|'.join(re.escape(x) for x in c['known_objects']) +')'
    for p in [rf'{w}\s+(?:takes?|collects?|gets?|carries|is taking|is assigned(?: to take)?)\s+(?:the |an? )?{o}[.!]?',
              rf'{w}\s*[,;:/\-–—]\s*(?:the |an? )?{o}[.!]?',
              rf'(?:worker|name|person)\s*:\s*{w}[,.\s]*(?:item|object)\s*:\s*(?:the |an? )?{o}[.!]?']:
        m=re.fullmatch(p,t)
        if m:return list(m.groups())
    return None

def test():
    v=[['nora','mira'],['prism','filter']]
    assert simple(card('Mira takes the prism.',v))==['mira','prism']
    assert simple(card('Mira takes the prism and the lens.',v)) is None
    assert simple(card('Mira takes the prism. Bob takes the plant.',v)) is None
    assert simple(card('Both might take the prism.',v)) is None
    assert card('R688AD468A',v)['text']=='<ID>'
if __name__=='__main__':test()

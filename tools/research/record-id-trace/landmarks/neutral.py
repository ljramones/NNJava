"""Test whether the final B/A head's clapper/cradle logit contribution distinguishes untaught ID strings.
This calculation is descriptive. The controls retain their own lexical features and no assignment labels.
"""
from pathlib import Path
import math,struct,hashlib,csv,json
from analyze import OUT,read,write,sub,norm,cosine,dot
ROOT=OUT.parent
def adapter(path):
    with path.open('rb') as f:
        magic,width,vocab,rank,steps=struct.unpack('>5i',f.read(20));assert (magic,width,vocab,rank,steps)==(0x53323741,4096,128256,8,96)
        A=[struct.unpack('>4096f',f.read(4096*4)) for j in range(rank)]; start=f.tell();records=[]
        for tok in (1206,1589):
            f.seek(start+tok*rank*4);records.append(struct.unpack('>8f',f.read(8*4)))
        w=sub(*records)
    return [sum(b*a for b,a in zip(w,components))/math.sqrt(width) for components in zip(*A)]
def main():
    path=Path('/private/tmp/nnjava-step31/runs/bell-fit/preference-BA/adapter.bin')
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='752e12c2a1a184856a1c762073937edfbd17d6b8dfa886737698b9da40e67393'
    axis=adapter(path);meta=read(OUT/'tokenization.jsonl')
    rows=[];effects=[]
    for wording in sorted(set(x['wording'] for x in meta if x['pair']=='bell')):
        pulls={};hs={}
        for x in [x for x in meta if x['pair']=='bell' and x['wording']==wording and x['control']!='repeat']:
            hidden=struct.unpack('<4096e',(OUT/'states'/x['id']/'fork-norm.f16').read_bytes())
            pull=dot(hidden,axis);idx=x['side'],x['control'];pulls[idx]=pull;hs[idx]=hidden
            rows.append(dict(wording=wording,side=x['side'],control=x['control'],id=x['case_id'],id_tokens=x['id_end_inclusive']+1-x['id_begin'],adapter_BA96_cl_minus_cr=pull))
        rawD=sub(hs['a','record'],hs['b','record'])
        gn=[sub(hs['a',c],hs['b',c]) for c in ('neutral1','neutral2')]
        ng=tuple((a+b)/2 for a,b in zip(*gn))
        adj=sub(rawD,ng);rawLR=dot(axis,rawD);neutralLR=dot(axis,ng)
        effects.append(dict(wording=wording,observed_differential=rawLR,mean_neutral_length_contrast=neutralLR,
            neutral1_contrast=dot(axis,gn[0]),neutral2_contrast=dot(axis,gn[1]),
            exploratory_centered_differential=rawLR-neutralLR,raw_effect_L2=norm(rawD),neutral_mean_L2=norm(ng),centered_effect_L2=norm(adj),
            cos_observed_neutral=cosine(rawD,ng),matched_length_a_vs_neutrals=pulls['a','record']-(pulls['a','neutral1']+pulls['a','neutral2'])/2,
            matched_length_b_vs_neutrals=pulls['b','record']-(pulls['b','neutral1']+pulls['b','neutral2'])/2))
    write(OUT/'neutral-head-contributions.csv',rows);write(OUT/'neutral-head-effects.csv',effects)
if __name__=='__main__':main()

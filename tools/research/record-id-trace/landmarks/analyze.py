"""Offline geometry of frozen activations. Only the historical Bell pair was taught in Step 31."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median
import csv,hashlib,json,math,struct
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
LAYERS=('0','1','2','4','8','16','24','31','32','norm')
MARKS=('id_last','delimiter','prompt_end','fork')
def read(p):return [json.loads(l) for l in p.read_text().splitlines()]
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def dot(x,y):return sum(a*b for a,b in zip(x,y))
def norm(x):return math.sqrt(dot(x,x))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def div(a,b):return a/b if b else None
def cosine(x,y):return div(dot(x,y),norm(x)*norm(y))
def geo(a,b):
    d=norm(sub(a,b));return dict(l2=d,relative=div(d,(norm(a)+norm(b))/2),a_norm=norm(a),b_norm=norm(b))
def table(rows,cols):
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join('---' for _ in cols)+' |']+
        ['| '+' | '.join(map(str,r))+' |' for r in rows])
def form(x,n=4):return 'undefined' if x is None else f'{x:.{n}f}'
def bounds(x):return f'{min(x):.4f}–{max(x):.4f}'
def main():
    inputs=read(OUT/'tokenization.jsonl')
    hashes={x['id']:x['hidden_sha256'] for x in read(OUT/'fork-hashes.jsonl')}
    for row in inputs:
        h=struct.unpack('<4096e',(OUT/'states'/row['id']/'fork-norm.f16').read_bytes())
        assert hashlib.sha256(struct.pack('<4096f',*h)).hexdigest()==hashes[row['id']]
    (OUT/'readback-parity.json').write_text(json.dumps({'normalized_fork_rows_matching_production_head_input':len(inputs)},indent=2)+'\n')
    qualified={(x['pair'],x['wording'],x['side'],x['control']):x for x in inputs}
    cases=sorted({(x['pair'],x['wording']) for x in inputs if x['control']=='record'})
    wh=[w for p,w in cases if p=='bell'];state=[];align=[];controls=[];consistency=[];locators=[]
    idx={}
    for row in inputs:
        for k in ('id_begin','id_end_inclusive','delimiter','prompt_end','fork'):
            tids=row['input_ids']+row['forced_prefix_ids']
            locators.append(dict(id=row['id'],pair=row['pair'],wording=row['wording'],side=row['side'],control=row['control'],case_id=row['case_id'],landmark=k,position=row[k],token=tids[row[k]],id_tokens=' '.join(map(str,tids[row['id_begin']:row['id_end_inclusive']+1]))))
    write(OUT/'landmark-tokens.csv',locators)
    for landmark in MARKS:
        for layer in LAYERS:
            # Load one plane (64 x 4096) at a time.
            vec={}
            for k,row in qualified.items():
                file=OUT/'states'/row['id']/f'{landmark}-{layer}.f16'
                raw=file.read_bytes();idx[str(file.relative_to(OUT))]=hashlib.sha256(raw).hexdigest()
                v=struct.unpack('<4096e',raw);assert all(map(math.isfinite,v));vec[k]=v
            d={}
            for p,w in cases:
                a=vec[p,w,'a','record'];b=vec[p,w,'b','record']
                d[p,w]=sub(a,b)
                s=geo(a,b);pos='id_end_inclusive' if landmark=='id_last' else landmark
                state.append(dict(pair=p,wording=w,landmark=landmark,stage=layer,
                                  pos_A=qualified[p,w,'a','record'][pos],pos_B=qualified[p,w,'b','record'][pos],**s))
                if p!='bell':continue
                for side in ('a','b'):
                    orig=vec[p,w,side,'record'];repeat=vec[p,w,side,'repeat']
                    assert orig==repeat,(p,w,side,landmark,layer)
                    consistency.append(dict(wording=w,side=side,landmark=landmark,stage=layer,relative=geo(orig,repeat)['relative']))
                    for cname in ('neutral1','neutral2'):
                        nv=vec[p,w,side,cname]
                        controls.append(dict(wording=w,comparison=f'{side}-vs-{side}-{cname}',control_type='matched-length ID substitution',
                            landmark=landmark,stage=layer,**geo(orig,nv),cos_to_AB=cosine(d[p,w],sub(orig,nv))))
                for cname in ('neutral1','neutral2'):
                    an,bn=vec[p,w,'a',cname],vec[p,w,'b',cname]
                    controls.append(dict(wording=w,comparison='A-vs-B-'+cname,control_type='matched difference in length across two neutral IDs',
                        landmark=landmark,stage=layer,**geo(an,bn),cos_to_AB=cosine(d[p,w],sub(an,bn))))
            for p in sorted(set(pair for pair,_ in cases)):
                for u,v in combinations((w for pair,w in cases if pair==p),2):
                    a=vec[p,u,'a','record']; av=vec[p,v,'a','record']
                    b=vec[p,u,'b','record']; bv=vec[p,v,'b','record']
                    shiftA,shiftB=geo(a,av),geo(b,bv)
                    meand=(norm(d[p,u])+norm(d[p,v]))/2
                    align.append(dict(pair=p,wording1=u,wording2=v,landmark=landmark,stage=layer,
                                  cos_direction=cosine(d[p,u],d[p,v]),shift_A_rel=shiftA['relative'],
                                  shift_B_rel=shiftB['relative'],shift_A_l2=shiftA['l2'],shift_B_l2=shiftB['l2'],
                                  wording_shift_over_mean_id_l2=div((shiftA['l2']+shiftB['l2'])/2,meand)))
    (OUT/'raw-vector-hashes.json').write_text(json.dumps(idx,sort_keys=True,indent=2)+'\n')
    write(OUT/'stage-displacements.csv',state);write(OUT/'cross-wording.csv',align)
    write(OUT/'neutral-controls.csv',controls);write(OUT/'same-id-repeats.csv',consistency)
    view=[];historical=[]; bell={'relative':{},'alignment':{}}
    for mark in ['delimiter','prompt_end','fork']:
        for level in LAYERS:
            ss=[x for x in state if x['landmark']==mark and x['stage']==level and x['pair']=='bell']; aa=[x for x in align if x['landmark']==mark and x['stage']==level and x['pair']=='bell' and x['cos_direction']!=None]
            bb=[x for x in aa if 'teaching' in (x['wording1'],x['wording2'])]
            sh=[x['wording_shift_over_mean_id_l2'] for x in aa if x['wording_shift_over_mean_id_l2'] is not None]
            cc=[x['relative'] for x in controls if x['stage']==level and x['landmark']==mark and x['control_type'].startswith('matched-length')]
            rels=[x['relative'] for x in ss];coses=[x['cos_direction'] for x in bb]
            bell['relative'][mark+'-'+level]=rels;bell['alignment'][mark+'-'+level]=coses
            view.append([mark,level,bounds(rels),bounds(coses) if bb else 'undefined',form(median(cc)) if cc else 'undefined',form(median(sh)) if sh else 'undefined'])
    for pair in ('p1','p2','p3','p4'):
        ss=[x for x in state if x['pair']==pair and x['landmark']=='fork' and x['stage']=='norm'];aa=next(x for x in align if x['pair']==pair and x['landmark']=='fork' and x['stage']=='norm')
        historical.append([pair,bounds([x['relative'] for x in ss]),form(aa['cos_direction']),form(aa['wording_shift_over_mean_id_l2'])])
    (OUT/'stage-summary.md').write_text(
        'Measured frozen activations on Step 31 Bell rows. Relative L2 = ||A−B|| / mean(||A||,||B||). Alignment is cosine of A−B effects on teaching and each of five held wordings. Wording ratio is median across all 15 wording pairs of mean same-ID wording shift divided by mean within-wording ID shift. Matched-length controls compare an actual ID to each of two untaught strings at the same absolute positions. These two identities per length do not isolate a pure positional effect.\n\n'+
        table(view,['Landmark','Layer index (completed blocks)','A/B relative L2, six wordings','Teaching-to-other cosine, five contrasts','Median same-length neutral relative L2','Typical wording shift / ID shift'])+
        '\n\nStep 29 frozen-state controls, different prior teaching objective. Two previously studied wordings per pair.\n\n'+table(historical,['Historical pair','Fork-normalized relative L2 range','Between-wording ID cosine','Wording shift / ID shift'])+'\n\n'+
        str(len(consistency))+' same-ID stage/landmark/suffix traces compared bit for bit. Landmarks refer to relative token roles; actual Bell IDs differ by one token (all later absolute offsets differ by one).\n')
    old=read(OUT/'patch.jsonl');assert len(old)==24,'Complete the 24 native patch measurements before reducing';patchrows=[]
    for ref,sham,swap,full in zip(old[::4],old[1::4],old[2::4],old[3::4]):
        def gap(x,k):return x[k][0]-x[k][1]
        patchrows.append(dict(recipient=ref['input'],donor=swap['donor'],landmark=swap['landmark'],stage=swap['stage'],reference_top=ref['top_piece'],swap_top=swap['top_piece'],full_top=full['top_piece'],
           reference_first_gap=gap(ref,'first_logp'),swap_first_gap=gap(swap,'first_logp'),full_first_gap=gap(full,'first_logp'),
           first_gap_change=gap(swap,'first_logp')-gap(ref,'first_logp'),full_swap_first_gap_change=gap(full,'first_logp')-gap(ref,'first_logp'),
           complete_gap_change=gap(swap,'full_logp')-gap(ref,'full_logp'),full_swap_complete_gap_change=gap(full,'full_logp')-gap(ref,'full_logp'),
           reference_p_clapper=math.exp(ref['full_logp'][0]),swap_p_clapper=math.exp(swap['full_logp'][0]),
           reference_p_cradle=math.exp(ref['full_logp'][1]),swap_p_cradle=math.exp(swap['full_logp'][1]),
           sham_logp_bit_identical=(ref['full_logp']==sham['full_logp'] and ref['first_logp']==sham['first_logp'])))
    write(OUT/'patch-effects.csv',patchrows)
    print((OUT/'stage-summary.md').read_text())
    print((OUT/'patch-effects.csv').read_text())
if __name__=='__main__':main()

"""Reproduce Bell fork and sequence margins, measure input/adapter/output geometry. Python stdlib only."""
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import argparse

HERE=Path(__file__).resolve().parent
KEYS=('id','arm','order','step')
CL,CR=1206,1589

def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
def identity(row,keys=KEYS):
    return tuple(row[k] for k in keys)
def indexed(rows,keys=KEYS):
    data={identity(row,keys):row for row in rows}
    assert len(data)==len(rows)
    return data
def sheet(path,rows):
    assert rows
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');out.writeheader();out.writerows(rows)
def dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b,strict=True))
def norm(a):
    return math.sqrt(dot(a,a))
def diff(a,b):
    return [v-w for v,w in zip(a,b,strict=True)]
def cosine(a,b):
    n=norm(a)*norm(b)
    return dot(a,b)/n if n else None
def lerp(a,b):
    return [(x+y)/2 for x,y in zip(a,b,strict=True)]
def decode_hidden(path):
    return struct.unpack('<4096f',path.read_bytes())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def orthonormal(rows):
    basis=[]
    for r in rows:
        u=list(r)
        for b in basis:
            c=dot(u,b)
            u=[a-c*b_i for a,b_i in zip(u,b)]
        mag=norm(u)
        assert mag>1e-7
        basis.append([x/mag for x in u])
    return basis
def rank_subspace(basis,hidden):
    return sum(dot(b,hidden)**2 for b in basis) / dot(hidden,hidden)
def delta_record(a,b,keys):
    values={}
    for key in keys:
        x,y=a[key],b[key]
        values[key+'_mean']=(x+y)/2
        values[key+'_id_delta']=x-y
    return values
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=HERE/'out')
    ap.add_argument('--extracts',type=Path,default=HERE/'extracts')
    args=ap.parse_args(); out=args.out
    refs=json.loads((args.extracts/'references.json').read_text())
    led=lines(out/'forks.jsonl'); forks=indexed(led)
    branches=indexed(lines(out/'branches.jsonl'),(*KEYS,'object','index'))
    historic=indexed(refs['margins'])
    hashes={r['id']:r for r in refs['hashes']}
    responses={tuple(r[:4]):r[4] for r in refs['first_three_ids']}
    assert set(historic)==set(forks) and len(forks)==108 and len(branches)==648
    assert all(id.startswith('bell-') for id in hashes) and len(hashes)==12
    geometries={}
    orthogonal={}
    for info in json.loads((args.extracts/'rows.json').read_text()):
        path=args.extracts/info['name']
        assert sha(path)==info['sha256'] and path.stat().st_size==131136
        with path.open('rb') as stream:
            geometry=([struct.unpack('>4096f',stream.read(4*4096)) for _ in range(8)],
                      struct.unpack('>8f',stream.read(32)),struct.unpack('>8f',stream.read(32)))
        key=(info['arm'],info['order'],info['step'])
        geometries[key]=geometry
        orthogonal[key]=orthonormal(geometry[0])
    scalars=[]; by_key={}; inputs={}
    max_scalar_error=0.0; max_piece_error=0.0; max_independent_reconstruction_error=0.0
    max_native_projection_error=0.0; max_native_application_error=0.0
    for key,r in forks.items():
        id,arm,order,step=key
        idA='-a-' in id
        assert r['hidden_sha256']==hashes[id]['first_hidden_sha256'] and r['base_sha256']==hashes[id]['first_base_sha256']
        path=out/(id+'.f32')
        assert sha(path)==r['hidden_sha256']
        h=inputs.setdefault(id,decode_hidden(path))
        a,bcl,bcr=geometries[(arm,order,step)]
        assert list(bcl)==r['cl_row'] and list(bcr)==r['cr_row']
        z64=[dot(row,h)/64 for row in a]
        cl_cr_vec=diff(bcl,bcr)
        zerr=max(abs(x) for x in diff(z64,r['z']))
        max_native_projection_error=max(max_native_projection_error,zerr)
        independent=r['base_cl']-r['base_cr']+dot(cl_cr_vec,z64)
        first=r['measured_cl']-r['measured_cr']
        max_independent_reconstruction_error=max(max_independent_reconstruction_error,abs(independent-first))
        max_native_application_error=max(max_native_application_error,abs((r['base_cl']-r['base_cr'])+dot(cl_cr_vec,r['z'])-first))
        assert abs(independent-r['independent_difference'])<2e-10
        seq={}
        for obj in ('clapper','cradle'):
            oldobj='correct' if (idA==(obj=='clapper')) else 'alternative'
            native=[branches[(*key,obj,i)] for i in range(3)]
            assert native[0]['hidden_sha256']==r['hidden_sha256'] and native[0]['base_sha256']==r['base_sha256']
            assert [n['token'] for n in native]==([1206,3183,13] if obj=='clapper' else [1589,72455,13])
            for n,v in zip(native,historic[key][oldobj+'_token_logp']):
                max_piece_error=max(max_piece_error,abs(n['logp']-v))
                assert n['logp']==n['adapted']-n['adapted_logZ'] and n['base_logp']==n['base']-n['base_logZ']
            assert native[0]['adapted']==r['measured_cl' if obj=='clapper' else 'measured_cr']
            seq[obj]=math.fsum(n['logp'] for n in native)
            seq['base_'+obj]=math.fsum(n['base_logp'] for n in native)
            max_scalar_error=max(max_scalar_error,abs(seq[obj]-historic[key]['full_'+oldobj]))
        correct='cl' if idA else 'cr'
        signed_top=r['measured_'+correct]-r[correct+'_best_other_logit']
        f=dict(id=id,arm=arm,order=order,step=step,record='A' if idA else 'B',wording=id.split('-',2)[2],
               supplied_opening_is_generated=responses[key]==[96447,5097,279],
               top_token=r['top_token'],top_text=r['top_text'],cl_rank=r['cl_rank'],cr_rank=r['cr_rank'],
               p_first_cl=math.exp(r['measured_cl']-r['logZ']),p_first_cr=math.exp(r['measured_cr']-r['logZ']),
               frozen_cl_cr=r['base_cl']-r['base_cr'],adapter_cl_cr=dot(cl_cr_vec,r['z']),first_cl_cr=first,
               correct_piece_minus_best_other=signed_top,top_rival_to_correct=r[correct+'_best_other'],
               required_logit_gain=max(0.0,-signed_top),full_p_cl=math.exp(seq['clapper']),full_p_cr=math.exp(seq['cradle']),
               full_cl_cr=seq['clapper']-seq['cradle'],
               base_full_cl_cr=seq['base_clapper']-seq['base_cradle'],
               adapter_full_cl_cr=(seq['clapper']-seq['cradle'])-(seq['base_clapper']-seq['base_cradle']),
               later_pieces_cl_cr=(seq['clapper']-seq['cradle'])-first)
        scalars.append(f);by_key[key]=f
    assert max_scalar_error<4e-13 and max_piece_error==0 and max_independent_reconstruction_error<5e-4
    table=[]
    for key,a in by_key.items():
        id,arm,order,step=key;k=(arm,order,step)
        if a['record']!='A':continue
        bid=id.replace('-a-','-b-',1);b=by_key[(bid,*k)]
        af,bf=forks[key],forks[(bid,*k)]
        dh=diff(inputs[id],inputs[bid]);dz=diff(af['z'],bf['z'])
        dr=diff(af['cl_row'],af['cr_row'])
        ds=dot(dz,dr)
        zbar=lerp(af['z'],bf['z'])
        ratio=rank_subspace(orthogonal[k],dh)
        material=delta_record(a,b,('frozen_cl_cr','adapter_cl_cr','first_cl_cr','base_full_cl_cr','adapter_full_cl_cr','full_cl_cr'))
        assert abs(material['adapter_cl_cr_id_delta']-ds)<1e-9
        relative=[norm(dh)/norm(lerp(inputs[id],inputs[bid])),norm(dz)/norm(zbar)]
        table.append(dict(wording=a['wording'],arm=arm,order=order,step=step,
             h_delta_norm=norm(dh),h_mean_norm=norm(lerp(inputs[id],inputs[bid])),
             z_delta_norm=norm(dz),z_mean_norm=norm(zbar),relative_h_delta=relative[0],relative_z_delta=relative[1],
             h_delta_energy_in_A_rowspan=ratio,A_rowspan_energy_vs_isotropic=ratio/(8/4096),
             row_diff_norm=norm(dr),output_cos_with_z_delta=cosine(dr,dz),output_cos_with_z_mean=cosine(dr,zbar),
             **material,needed_for_A=a['required_logit_gain'],needed_for_B=b['required_logit_gain'],
             top_A=a['top_text'],top_B=b['top_text']))
    assert len(table)==54
    sheet(out/'contributions.csv',scalars);sheet(out/'id-effect.csv',table)
    trajectory=refs['trajectory']
    orders={}
    for order in ('AB','BA'):
        selected=[t for t in trajectory if t['arm']=='preference-'+order]
        assert len(selected)==97
        orders[order]={part:[t['step'] for t in selected if all(t[r][part]>0 for r in ('a','b'))]
                       for part in ('first_margin','margin')}
    cofirst=sorted(set(orders['AB']['first_margin']) & set(orders['BA']['first_margin']))
    cofull=sorted(set(orders['AB']['margin']) & set(orders['BA']['margin']))
    result=dict(sha256_checked_input_forks=len(hashes),heads=len(geometries),scored_forks=len(forks),
                path_token_logprob_matches=648,max_piece_error=max_piece_error,max_complete_score_error=max_scalar_error,
                max_64bit_z_minus_fp32_z=max_native_projection_error,
                max_64bit_recomputed_logit_gap_error=max_independent_reconstruction_error,
                max_native_z_row_difference_reconstruction_error=max_native_application_error,
                common_correct_first_steps=cofirst,common_correct_complete_steps=cofull,
                n_correct_first_steps={k:len(o['first_margin']) for k,o in orders.items()},
                n_correct_complete_steps={k:len(o['margin']) for k,o in orders.items()})
    (out/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()

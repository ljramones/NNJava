"""Independent standard-library verification of the Step 27 GGUF, restart and optimization ledgers."""
import argparse
import array
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(v) for v in path.read_text().splitlines() if v]


def floats(data, order='little'):
    values = array.array('f')
    values.frombytes(data)
    if sys.byteorder != order:
        values.byteswap()
    return values


def softmax(logits):
    peak = max(logits)
    shifted = [math.exp(v-peak) for v in logits]
    total = math.fsum(shifted)
    return [v/total for v in shifted]


def kl(p, q):
    return math.fsum(x*math.log(x/y) for x,y in zip(p,q) if x>0)


def gguf_output_offset(f):
    def u32(): return struct.unpack('<I', f.read(4))[0]
    def u64(): return struct.unpack('<Q', f.read(8))[0]
    def string(): return f.read(u64()).decode()
    def skip_string(): f.seek(u64(),1)
    fixed = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    assert f.read(4)==b'GGUF' and u32()==3
    tensors=u64(); metadata=u64(); alignment=32
    for _ in range(metadata):
        name=string(); kind=u32()
        if name=='general.alignment':
            assert kind==4
            alignment=u32()
        elif kind in fixed:
            f.seek(fixed[kind],1)
        elif kind==8:
            skip_string()
        else:
            assert kind==9
            element=u32(); n=u64()
            if element==8:
                for _ in range(n):skip_string()
            else:f.seek(fixed[element]*n,1)
    head=None
    for _ in range(tensors):
        name=string(); dims=tuple(u64() for _ in range(u32()))
        kind=u32(); byte_offset=u64()
        if name=='output.weight':
            assert dims==(4096,128256) and kind==14
            head=byte_offset
    assert head is not None
    return head+(f.tell()+alignment-1)//alignment*alignment


def q6_row(f, offset, vocab_id):
    f.seek(offset+210*16*vocab_id)
    out=[]
    for _ in range(16):
        block=f.read(210)
        d=struct.unpack_from('<e', block, 208)[0]
        scales=struct.unpack_from('16b', block,192)
        for i in range(256):
            half,u=divmod(i,128)
            packed=block[64*half+u%64]
            low=packed&15 if u<64 else packed>>4
            high=block[128+32*half+u%32]>>(2*(u//32))&3
            out.append(d*scales[i//16]*((low|(high<<4))-32))
    return out


def raw_audit(r, gguf):
    sraw=(r/'audit-base.f32').read_bytes()
    traw=(r/'audit-source.f32').read_bytes()
    hraw=(r/'audit-hidden.f32').read_bytes()
    s=floats(sraw);t=floats(traw);h=floats(hraw)
    p,q=softmax(s),softmax(t)
    middle=[(a+b)*.5 for a,b in zip(p,q)]
    jsd=.5*(kl(p,middle)+kl(q,middle))
    forward=kl(q,p)
    obs=records(r/'positions.jsonl')[0]
    assert len(h)==4096 and len(s)==len(t)==128256
    assert obs['base_logits_sha256']==obs['student_logits_sha256']==digest(sraw)
    assert obs['source_logits_sha256']==digest(traw)
    assert abs(jsd-obs['jsd'])<1.e-10 and abs(forward-obs['kl'])<1.e-9
    info=dict(kl=forward,jsd=jsd,kl_difference=forward-obs['kl'],jsd_difference=jsd-obs['jsd'],
              base_sha256=digest(sraw),source_sha256=digest(traw),hidden_sha256=digest(hraw))
    if gguf:
        rows=sorted({0,1,64,1037,8191,30001,65535,92017,128009,128255,obs['student_top'],obs['source_top']})
        with gguf.open('rb') as f:
            offset=gguf_output_offset(f)
            comparisons=[]
            for v in rows:
                w=q6_row(f,offset,v)
                y=math.fsum(a*b for a,b in zip(h,w))
                comparisons.append(dict(row=v,raw_logit=s[v],independent_double_dot=y,
                                        absolute_error=abs(y-s[v])))
                assert abs(y-s[v])<0.0005, (v,s[v],y)
        info['head_dot_checks']=comparisons
    return info


def verify_phase(path, expected_initial, known_hashes):
    config=read(path/'command.json')['options']
    mode=config['mode'];arm=config['arm'] if mode=='train' else mode
    train=mode=='train'
    tau=config['threshold']
    model=read(path/'model.json')
    if train:
        state=(model['initial_a_sha256'],model['initial_b_sha256'])
        zeros=digest(bytes(128256*8*4))
        assert state[1]==zeros and (expected_initial is None or state==expected_initial)
    else:state=None
    if train and (path/'adapter.bin').is_file():
        raw=(path/'adapter.bin').read_bytes()
        magic,width,vocab,rank,updates=struct.unpack('>5i',raw[:20])
        assert (magic,width,vocab,rank)==(0x53323741,4096,128256,8) and len(raw)==20+4*(width+vocab)*rank
        assert updates==read(path/'complete.json')['updates']
        assert digest(raw)==read(path/'complete.json')['adapter_sha256']
    jobs={}
    for line in (path/'jobs.tsv').read_text().splitlines():
        row,fmt,student,teacher=line.split('\t',3)
        assert row not in jobs
        # Hash the actual full prompt text sent to the qualified tokenizer.
        jobs[row]=(digest(student.encode()),digest(teacher.encode()))
        assert bool(student)==(mode!='source') and bool(teacher)==(mode!='student')
    grouped=defaultdict(list)
    for p in records(path/'positions.jsonl'):grouped[(p['id'],p['epoch'])].append(p)
    answers=records(path/'answers.jsonl');matches=0;submissions=0
    totals=defaultdict(float);firsts=[];updates=0
    for j,a in enumerate(answers):
        key=a['id'],a['epoch'];obs=grouped.pop(key)
        assert [v['token'] for v in obs]==a['emitted_ids']
        assert len(obs)==a['positions']
        assert [v['loss_position'] for v in obs]==list(range(len(obs)))
        assert a['teacher_selections']==sum(v['teacher'] for v in obs)
        srckey,teacherkey=jobs[a['id']]
        restarts=0;prefix=[]; prev=None
        for p in obs:
            assert p['arm']==a['arm']==arm
            if p['pos']==0:
                if prev:
                    assert (prev['eog'] or prev['pos']+1==config['cap']) and train
                    restarts+=1
                prefix=[]
            assert p['pos']==len(prefix) and p['rollout']==restarts
            if train:
                assert 0<=p['jsd']<=math.log(2)+1e-10 and p['kl']>=0
                choose=(arm=='adaptive' and p['jsd']>=tau or arm=='first' and p['pos']==0)
                assert choose==p['teacher']
                assert p['kl'] is not None and p['update_before']==j
            else:
                assert p['kl'] is None and p['jsd'] is None and p['teacher']==(mode=='source')
            assert p['token']==(p['source_top'] if p['teacher'] else p['student_top'])
            for context,raw in ((srckey,p['base_logits_sha256']),(teacherkey,p['source_logits_sha256'])):
                if raw is None:continue
                k=context,tuple(prefix)
                if k in known_hashes:
                    assert known_hashes[k]==raw,(key,k,known_hashes[k],raw)
                    matches+=1
                known_hashes[k]=raw
            if p['eog']:assert p['token'] in {128001,128008,128009}
            if p['pos']==0 and train:firsts.append(p['jsd'])
            prefix.append(p['token'])
            prev=p
        assert restarts+1==a['rollouts']
        assert a['source_prefills']==a['rollouts']*(mode!='student')
        assert a['student_prefills']==a['rollouts']*(mode!='source')
        advances=len(obs)-a['rollouts']
        assert a['source_decode_calls']==advances*(mode!='student')
        assert a['student_decode_calls']==advances*(mode!='source')
        for k,v in a.items():
            if k.endswith('_ns') or k in ('student_prefills','source_prefills','student_decode_calls','source_decode_calls','teacher_selections','rollouts','loss_positions'):totals[k]+=v
        submissions+=1
        if train:
            assert a['update_before']==j and a['update_after']==j+1
            quota=config['short_quota'] if a['format']=='short' else config['long_quota']
            assert a['loss_positions']==len(obs)==quota
            assert abs(a['kl_sum']-math.fsum(p['kl'] for p in obs))<1e-8
            updates+=1
    assert not grouped and len(answers)==len(jobs)*config['epochs']
    complete=read(path/'complete.json')
    assert complete['exit']==0 and complete['updates']==updates
    assert dict(totals.items()).items()<=complete['totals'].items()
    return dict(answers=submissions,positions=sum(x['positions'] for x in answers),updates=updates,teacher_selections=int(totals['teacher_selections']),repeated_base_hash_comparisons=matches),state


def verify_adapter_first_token(dev):
    raw=(dev/'adapter.bin').read_bytes()
    magic,width,n,rank,updates=struct.unpack('>5i',raw[:20])
    assert (magic,width,n,rank)==(0x53323741,4096,128256,8)
    a=floats(raw[20:20+4*width*rank],'big')
    b=floats(raw[20+4*width*rank:],'big')
    h=floats((dev/'audit-hidden.f32').read_bytes())
    base=floats((dev/'audit-base.f32').read_bytes())
    # Round every FP32 multiply and add separately in the same canonical order as Java.
    single=struct.Struct('<f')
    def f32(x):return single.unpack(single.pack(x))[0]
    z=[]
    for k in range(rank):
        total=0.0
        for i in range(width):
            total=f32(total+f32(h[i]*a[k*width+i]))
        z.append(f32(total/math.sqrt(width)))
    scores=array.array('f',base)
    for v in range(n):
        d=0.0
        for k in range(rank):
            d=f32(d+f32(z[k]*b[v*rank+k]))
        scores[v]=f32(base[v]+d)
    winner=max(range(n),key=scores.__getitem__)
    first=records(dev/'inprocess-positions.jsonl')[0]
    if sys.byteorder!='little':scores.byteswap()
    hsh=digest(scores.tobytes())
    assert hsh==first['student_logits_sha256'] and winner==first['student_top']
    return dict(weights_sha256=digest(raw),updates=updates,first_reloaded_logits_sha256=hsh,independent_argmax=winner,original_hidden_to_full_adapted_logits_bit_exact=True)


def same_restart(runs):
    dev=runs/'dev-train'
    if not (dev/'inprocess-answers.jsonl').exists():return []
    expected=records(dev/'inprocess-answers.jsonl')[0]
    steps=records(dev/'inprocess-positions.jsonl')
    parent_pid=read(dev/'model.json')['pid']
    actual=[]
    for d in (runs/'dev-reload',runs/'dev-verify'):
        if not (d/'complete.json').exists():continue
        trained=records(d/'answers.jsonl')[0];cold=records(d/'positions.jsonl')
        assert trained['emitted_ids']==expected['emitted_ids'] and trained['generated']==expected['generated']
        assert [v['student_logits_sha256'] for v in steps]==[v['student_logits_sha256'] for v in cold]
        assert read(d/'model.json')['pid']!=parent_pid
        actual.append(dict(phase=d.name,positions=len(cold),adapter_sha256=read(d/'command.json')['input_adapter_sha256']))
    return actual


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gguf',type=Path)
    arg=p.parse_args()
    known={};result={};first=None
    for d in sorted(arg.runs.iterdir()):
        if not (d/'complete.json').exists():continue
        result[d.name],init=verify_phase(d,first,known)
        if init is not None:first=init
    dev=arg.runs/'dev-train'
    summary=dict(phases=result,cold_canary_comparisons=same_restart(arg.runs),unique_parent_prefixes=len(known))
    if (dev/'adapter.bin').exists() and (dev/'inprocess-positions.jsonl').exists():
        summary['checkpoint_to_full_postfit_logits']=verify_adapter_first_token(dev)
    if (dev/'audit-source.f32').exists():
        summary['cold_hidden_to_head']=raw_audit(dev,arg.gguf)
    arg.out.write_text(json.dumps(summary,indent=2)+'\n')
    print(f"Verified {len(result)} phases, {sum(v['positions'] for v in result.values())} positions.")
if __name__=='__main__':main()

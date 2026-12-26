"""Independent consistency checks on same-prefix logits, branch choices, work and exit conditions."""
from pathlib import Path
import collections,hashlib,json,math,struct
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def sha_suffix(tokens):return hashlib.sha256(b''.join(struct.pack('>I',x) for x in tokens)).hexdigest()
def coin(arm,case,i):
    seed=26001+int(arm[6:]);h=hashlib.sha256(f'step26|{seed}|{case}|{i}'.encode()).digest()
    return (int.from_bytes(h[:8],'big')>>11)*2**-53
def softmax(x):
    m=max(x);v=[math.exp(a-m) for a in x];s=math.fsum(v);return [a/s for a in v]
def main():
    counts=collections.Counter(); seen={}; bad=[]
    for phase in ('smoke','dev','devswitch','devrandom','keydev','fresh','keyfresh'):
        d=P/'results'/phase
        conf=read(d/'command.json'); answers=lines(d/'answers.jsonl')
        positions=collections.defaultdict(list)
        for r in lines(d/'positions.jsonl'):positions[r['id'],r['arm']].append(r)
        for a in answers:
            id,arm=a['id'],a['arm']; key=id,arm
            ids=a['emitted_ids']; rows=positions.pop(key);n=len(ids); w=a['work']
            assert [x['token'] for x in rows]==ids and 1<=n<=8
            for i,r in enumerate(rows):
                assert r['pos']==i and r['prefix_sha256']==sha_suffix(ids[:i]) and r['after_prefix_sha256']==sha_suffix(ids[:i+1])
                assert r['eog'] == (r['token'] in (128001,128008,128009))
                assert r['stop']==(r['eog'] or i==7) and (i==n-1)==r['stop']
                if arm=='jsd':assert r['teacher']==(r['jsd']>=conf['threshold'])
                if arm=='firstonly':assert r['teacher']==(i==0)
                if arm.startswith('random'):assert r['random_uniform']==coin(arm,id,i) and r['teacher']==(r['random_uniform']<conf['rate'])
                assert r['token']==r['source_top' if r['teacher'] else 'student_top']
                assert r['chosen_prob']==r['source_p' if r['teacher'] else 'student_p']
                both=all(r[k+'_top'] is not None for k in ('student','source'))
                assert (r['jsd'] is not None)==both
                if both:assert 0<=r['jsd']<=math.log(2)+1e-11
                for side in ('student','source'):
                    h=r[side+'_logits_sha256']
                    if h is None:continue
                    typ=arm if side=='source' and arm in ('key','irrelevant') else side
                    prefix_key=(id,typ,r['prefix_sha256'])
                    if prefix_key in seen:
                        counts['shared_prefix_logit_comparisons']+=1
                        if seen[prefix_key]!=h:bad.append([*prefix_key,arm,i,h,seen[prefix_key]])
                    else:seen[prefix_key]=h
                counts['positions_checked']+=1
            assert sum(r['teacher'] for r in rows)==a['teacher_calls_selected']
            assert w['student_decode_calls']==(n-1 if w['student_prefill_tokens'] else 0)
            assert w['source_decode_calls']==(n-1 if w['source_prefill_tokens'] else 0)
            counts['answers_checked']+=1
        assert not positions
    d=P/'results/devswitch';rec=read(d/'audit-vectors.json')
    arr={}
    for role in ('student','source'):
        raw=(d/f'audit-{role}.f32').read_bytes(); assert hashlib.sha256(raw).hexdigest()==rec[role+'_sha256']; assert len(raw)==128256*4
        arr[role]=softmax(struct.unpack('<128256f',raw))
    p=arr['student'];q=arr['source']
    score=math.fsum((x*math.log(2*x/(x+y)) if x else 0)+(y*math.log(2*y/(x+y)) if y else 0) for x,y in zip(p,q))/2
    assert abs(score-rec['jsd_nats'])<1e-10
    counts['same_prefix_hash_differences']=len(bad)
    result=dict(counts,development_recomputed_jsd_nats=score,development_java_jsd_nats=rec['jsd_nats'],differences=bad[:32])
    (P/'model-audit.json').write_text(json.dumps(result,indent=2)+'\n'); print(result)
if __name__=='__main__':main()

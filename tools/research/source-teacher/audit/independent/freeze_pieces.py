"""Extract only token pieces required to verify the rollout text directly from the local GGUF."""
import argparse, base64, hashlib, json, struct
from pathlib import Path
FIXED={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def u32(f):return struct.unpack('<I',f.read(4))[0]
def u64(f):return struct.unpack('<Q',f.read(8))[0]
def string(f):return f.read(u64(f)).decode('utf-8')
def skip_string(f):f.seek(u64(f),1)
def read_vocabulary(path,needed):
    pieces={};types={}
    with path.open('rb') as f:
        assert f.read(4)==b'GGUF' and u32(f)==3
        u64(f); count=u64(f)
        for _ in range(count):
            key=string(f);kind=u32(f)
            if kind==8:skip_string(f)
            elif kind in FIXED:f.seek(FIXED[kind],1)
            elif kind==9:
                element=u32(f);size=u64(f)
                if key=='tokenizer.ggml.tokens':
                    assert element==8 and size==128256
                    for i in range(size):
                        if i in needed:pieces[i]=string(f)
                        else:skip_string(f)
                elif key=='tokenizer.ggml.token_type':
                    assert element==5 and size==128256
                    vals=struct.unpack('<128256i',f.read(size*4));types={i:vals[i] for i in needed}
                elif element==8:
                    for i in range(size):skip_string(f)
                else:f.seek(FIXED[element]*size,1)
            else:raise ValueError((key,kind))
            if pieces and types:break
    assert set(pieces)==set(types)==needed
    common=list(range(33,127))+list(range(161,173))+list(range(174,256))
    mapping={chr(x):x for x in common}
    for i,c in enumerate(x for x in range(256) if x not in common):mapping[chr(256+i)]=c
    return {str(i):dict(hex=(p.encode('utf-8') if types[i]==3 else bytes(mapping[c] for c in p)).hex(),special=types[i]==3) for i,p in sorted(pieces.items())}
def decode(ids,table,render=True,clean=True):
    raw=b''.join(bytes.fromhex(table[str(i)]['hex']) for i in ids if render or not table[str(i)]['special'])
    text=raw.decode('utf-8','replace')
    if clean:
        for before,after in [(' .','.'),(' ?','?'),(' !','!'),(' ,',','),(" ' ","'"),(" 'm","'m"),(" 's","'s"),(" 've","'ve"),(" 're","'re")]:
            text=text.replace(before,after)
    return text
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]
def test(root,phases,table):
    texts={};nanswer=0;nprompt=0
    for phase in phases:
        split='fresh' if phase in ('fresh','keyfresh') else 'dev';d=root/'model/results'/phase
        for r in rows(d/'answers.jsonl'):
            assert decode(r['emitted_ids'],table,False)==r['generated'],(phase,r['id'],r['arm'])
            nanswer+=1
        for line in (d/'jobs.tsv').read_text().splitlines():
            i,arm,a,b=line.split('\t')
            for channel,encoded in [('student',a),(arm if arm in ('irrelevant','key') else 'source',b)]:
                if not encoded:continue
                k=(split,channel)
                if k not in texts:texts[k]={v['id']:v['prompt'] for v in rows(root/'data/text'/f'{split}-{channel}.jsonl')}
                prompt=decode(list(map(int,encoded.split(','))),table,True,False)
                assert texts[k][i]==prompt,(phase,i,channel)
                nprompt+=1
    return dict(answer_text_exact_matches=nanswer,prompt_text_exact_matches=nprompt,distinct_token_pieces=len(table))
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('root',type=Path);c.add_argument('--phases',nargs='+',required=True);c.add_argument('--gguf',type=Path);c.add_argument('--map',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args()
    if a.gguf:
        required=set()
        for phase in a.phases:
            d=a.root/'model/results'/phase
            for r in rows(d/'answers.jsonl'):required.update(r['emitted_ids'])
            for job in (d/'jobs.tsv').read_text().splitlines():
                for raw in job.split('\t')[2:]:
                    if raw:required.update(map(int,raw.split(',')))
        table=read_vocabulary(a.gguf,required)
        doc={'gguf_basename':a.gguf.name,'pieces':table}
        a.map.write_text(json.dumps(doc,sort_keys=True,indent=2)+'\n')
    table=json.loads(a.map.read_text())['pieces'];result=test(a.root,a.phases,table)
    result['piece_map_sha256']=hashlib.sha256(a.map.read_bytes()).hexdigest()
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

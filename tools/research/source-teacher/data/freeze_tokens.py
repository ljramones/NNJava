"""Pin token ledgers with the qualified serving runtime and an exact-length irrelevant control."""
import base64, collections, hashlib, itertools, json, os, subprocess
from pathlib import Path
from make_fixture import ROOT, COLORS, IRRELEVANT, chat, dump
SERVING=Path('/private/tmp/step24-serving')
JAR=SERVING/'nnjava-serving.jar'
MODEL=Path.home()/'.ollama/models/blobs/sha256-667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
CP=os.pathsep.join([str(ROOT/'classes'),str(JAR),*json.loads((SERVING/'cp.json').read_text())])
def rows(p): return [json.loads(line) for line in p.read_text().splitlines()]
def encode(texts):
    request=''.join(base64.b64encode(t.encode()).decode()+'\n' for t in texts)
    p=subprocess.run(['java','-XX:ActiveProcessorCount=2','-cp',CP,'FreezeTokens',str(MODEL)],input=request,capture_output=True,text=True,check=True)
    results=[list(map(int,s.split(','))) for s in p.stdout.splitlines()]
    assert len(results)==len(texts)
    return results
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    classes=ROOT/'classes';classes.mkdir(exist_ok=True)
    subprocess.run(['javac','-d',str(classes),'-cp',CP,str(ROOT/'FreezeTokens.java')],check=True)
    textfiles=sorted((ROOT/'text').glob('*.jsonl'))
    flat=[(p.name,r) for p in textfiles for r in rows(p) if p.stem!='dev-irrelevant']
    encoded=encode([r['prompt'] for _,r in flat])
    byname=collections.defaultdict(list)
    for (name,r),tokens in zip(flat,encoded):
        assert tokens[0]==128000 and tokens.count(128000)==1 and tokens.count(128006)==3 and tokens.count(128007)==3 and tokens.count(128009)==2
        byname[name].append({**{k:v for k,v in r.items() if k!='prompt'},'prompt_ids':tokens})
    dev=rows(ROOT/'evaluator/dev.jsonl');lookup={r['id']:r for r in dev}
    # Include all dev rows. Every document version gets its own matching natural
    # distractor with no color name or reference to any target object/person.
    # Find lengths of candidate reference spans within fixed surrounding punctuation.
    candidates=[' '.join(s) for n in range(2,8) for s in itertools.combinations(IRRELEVANT,n)]
    lengths=encode([chat(dev[0],t) for t in candidates])
    baseline=len(byname['dev-source.jsonl'][0]['prompt_ids'])
    ref0=dev[0]['document']
    blank=chat(dev[0],ref0)
    source_for_first=encode([blank])[0]
    assert len(source_for_first)==baseline
    source_rows=byname['dev-source.jsonl']
    delta_ref=encode(['Reference: '+ref0+'\nQuestion: X'])
    template_ref0=len(delta_ref[0])
    nu=encode(['Reference: '+r['document']+'\nQuestion: X' for r in dev])
    desired={r['id']:baseline+(len(u)-template_ref0) for r,u in zip(dev,nu)}
    irrows=[];texts=[]
    for row in source_rows:
        r=lookup[row['id']]
        candidates_ok=[i for i,v in enumerate(lengths) if len(v)==desired[r['id']]]
        assert candidates_ok,(desired[r['id']],min(map(len,lengths)),max(map(len,lengths)))
        # Same irrelevant text for factual tasks on one document version.
        offset=int(hashlib.sha256(r['case_id'].encode()).hexdigest()[:8],16)
        ctx=candidates[candidates_ok[offset%len(candidates_ok)]]
        assert not any(word in ctx.lower().split() for word in COLORS)
        prompt=chat(r,ctx);texts.append(prompt)
        irrows.append({**{k:v for k,v in r.items() if k in ('id','split','family','pair','side','task','case_id')},'prompt':prompt})
    irrids=encode(texts)
    dump(ROOT/'text/dev-irrelevant.jsonl',irrows)
    for base_row,irr,ids in zip(source_rows,irrows,irrids):
        assert len(base_row['prompt_ids'])==len(ids),(irr['id'],len(ids),len(base_row['prompt_ids']))
        byname['dev-irrelevant.jsonl'].append({**{k:v for k,v in irr.items() if k!='prompt'},'prompt_ids':ids})
    for name,records in byname.items():
        dump(ROOT/'inputs'/name,records)
    metadata={'jar_sha256':sha(JAR),'jar':str(JAR),'checkpoint':MODEL.name,'tokenizer_mode':'Qualified NNJava LlamaTokenizer.encode(text,false,true), explicit BOS and chat special tokens','arms':{k:{'rows':len(rs),'min_tokens':min(len(r['prompt_ids']) for r in rs),'max_tokens':max(len(r['prompt_ids']) for r in rs),'sha256':sha(ROOT/'inputs'/k)} for k,rs in byname.items()},'irrelevant_exact_matches':len(irrids)}
    (ROOT/'tokenization.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))
if __name__=='__main__':main()

"""Run trace/patch under the caller's existing GPU lock. "prepare" does no inference."""
from base64 import b64encode,b64decode
from pathlib import Path
from datetime import datetime,timezone
import sys,os,hashlib,json,subprocess,time,tempfile,struct, math
from compile import ROOT as R, PINS, CP, S31, build
O=R/'out'
def read(path):return [json.loads(s) for s in path.read_text().splitlines()]
def write(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def runj(action,*extra):
    args=[PINS['java'],'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',os.pathsep.join(CP),'Land32',action,PINS['fixed_model'],str(R/'jobs.tsv'),str(O),*map(str,extra)]
    sec=time.monotonic();at=datetime.now(timezone.utc).isoformat()
    result=subprocess.run(args,cwd=R)
    write(O/(action+'-process.json'),dict(seconds=time.monotonic()-sec,start=at,returncode=result.returncode))
    result.check_returncode()
def prepare():
    build();O.mkdir(exist_ok=True)
    words={x['id']:x for x in read(S31/'data/bell/eval.jsonl') if x['template']!='retention'}
    rows=[]
    for r in (S31/'runs/bell-cold/forced-jobs.tsv').read_text().splitlines():
        fld=r.split('\t');v=words[fld[0]];rows.append([fld[0],v['pair'],v['side'],v['template'],v['case_id'],fld[1],fld[2]])
    for v in read(R/'previous.jsonl'):
        rows.append([v[k] for k in ['id','pair','side','template','case_id']]+[b64encode(v[k].encode()).decode() for k in ('prompt','opening')])
    assert len(rows)==28 and len(set(x[0] for x in rows))==28
    (R/'jobs.tsv').write_text(''.join('\t'.join(r)+'\n' for r in rows))
    runj('plan')
def norm(v):return math.sqrt(sum(x*x for x in v))
def vec(p):
    b=p.read_bytes();assert len(b)==8192
    return struct.unpack('<4096e',b)
def magnitude(a,b):
    return norm([x-y for x,y in zip(a,b)])/((norm(a)+norm(b))/2)
def lock():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
def main():
    if sys.argv[1:]==['prepare']:prepare();return
    lock()
    assert (R/'source-pins.json').exists() and (O/'plan-process.json').exists(), 'First prepare'
    if not (O/'fork-hashes.jsonl').exists():runj('trace')
    archived={x['id']:x for x in read(S31/'runs/bell-cold/tokenization.jsonl')}
    fi={x['id']:x for x in read(O/'fork-hashes.jsonl')}
    for id,prev in archived.items():
        x=fi[id];assert (x['hidden_sha256'],x['base_sha256'])==(prev['first_hidden_sha256'],prev['first_base_sha256']),id
        for k in ['hidden_sha256','base_sha256']:assert fi[id+'-repeat'][k]==x[k]
    t=O/'states';levels=(1,2,4,8,16,24,31);l='delimiter'
    # Predeclared teaching-only site selection. A magnitude-based intervention, independent of heads and answers.
    scores={k:magnitude(vec(t/'bell-a-teaching'/f'{l}-{k}.f16'),vec(t/'bell-b-teaching'/f'{l}-{k}.f16')) for k in levels}
    site=max(levels,key=lambda k:(scores[k],-k))
    selection=dict(source='bell teaching, A versus B; largest relative L2 at first shared delimiter across nonfinal candidates; lower stage breaks ties',landmark=l,levels=levels,relative=scores,selected=site)
    write(O/'frozen-site.json',selection)
    if not (O/'patch.jsonl').exists():runj('patch',site,l,S31/'runs/bell-fit/preference-BA/adapter.bin')
    p=read(O/'patch.jsonl')
    assert len(p)==24 and all(x['writes']==(2 if x['arm'] in ('sham','swap') else 0) for x in p)
    native={(x['id'],x['arm'],x['order'],x['step']):x for x in read(S31/'runs/bell-cold/margins.jsonl')}
    def key(x):return tuple(x[k] if isinstance(x[k],str) else tuple(x[k]) for k in ('fork_hidden','fork_logits','first_logp','full_logp'))
    for ref,sham,swap,full in zip(p[::4],p[1::4],p[2::4],p[3::4]):
        assert key(ref)==key(sham),ref['input']
        assert key(full)==key(next(x for x in p if x['arm']=='reference' and x['input']==full['input']))
        for row,hook in [(ref,'full_logp'),(full,'full_logp')]:
            x=native[row['input'],'preference','BA',96]
            g,a=(0,1) if '-a-' in row['input'] else (1,0)
            assert abs(x['full_correct']-row[hook][g])+abs(x['full_alternative']-row[hook][a])<1e-12
    write(O/'validation.json',dict(qualified_fork_hashes=len(archived),same_id_repeats=len(archived),patch_directions=6,sham_exact=6,full_swap_exact=6,head='preference BA96',complete_scores_against_archive=12))
if __name__=='__main__':main()

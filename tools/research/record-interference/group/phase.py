"""Execute one matched fit or independent cold eval process, with native lock and exact runtime."""
import argparse,base64,hashlib,json,os,subprocess,tempfile,time
from datetime import datetime,timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
PIN=json.loads((HERE/"pinned-runtime.json").read_text())
JAVA=PIN["java"]
JARS=list(PIN["jars"])
CP=os.pathsep.join([str(HERE/"classes"),*JARS])
SRC=("Group29.java","Step28.java","Adapter.java","AdapterGradientTest.java")
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def prompt(r,source):
    sysmsg="Follow the requested answer format. Give only the answer."
    return ('<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n'+sysmsg+
        '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nDocument ID: '+r['case_id']+
        '\nReference: '+(source or '(none provided)')+'\nQuestion: '+r['question']+
        '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')
def jobs(records,train):
    assert len(records)==len({r['id'] for r in records})
    if train:
        assert len(records)==2 and records[0]['case_id']!=records[1]['case_id']
        assert all(r.get('source') for r in records)
    else:assert all(not r.get('source') for r in records)
    b64=lambda v:base64.b64encode(v.encode()).decode()
    return ''.join('\t'.join([r['id'],r['format'],b64(prompt(r,None)),b64(prompt(r,r['source'])) if train else '','0'])+'\n' for r in records)
def prepare():
    v=digest(Path(PIN['fixed_model']))
    assert v==PIN['checkpoint_sha256']
    for k,h in PIN['jars'].items():assert digest(Path(k))==h
    classes=HERE/'classes';classes.mkdir(exist_ok=True)
    subprocess.run([str(Path(JAVA).with_name('javac')),'--release','25','-cp',os.pathsep.join(JARS),'-d',str(classes),*[str(HERE/s) for s in SRC]],check=True)
    tests=[]
    for cmd in (['Step28','test'],['AdapterGradientTest'],['Group29','test']):
        outcome=subprocess.check_output([JAVA,'-cp',CP,*cmd],text=True)
        tests.append(outcome.strip())
    p=dict(checkpoint=v,jars=PIN['jars'],sources={s:digest(HERE/s) for s in SRC},classes={p.name:digest(p) for p in sorted(classes.glob('*.class'))},test_results=tests)
    save(HERE/'runtime.json',p);print(tests)
def run(a):
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd),(Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').stat())
    out=a.out.resolve();out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):raise ValueError(f'Nonempty {out}')
    train=a.phase=='train'; records=rows(a.input)
    a.mode=a.mode if train else json.loads((a.fits/'command.json').read_text())['mode']
    (out/'jobs.tsv').write_text(jobs(records,train))
    cmd=[JAVA,'--enable-native-access=ALL-UNNAMED','-Xmx5g','-cp',CP,'Group29',a.phase,PIN['fixed_model'],str(out/'jobs.tsv'),str(out),a.mode,str(a.fits.resolve()) if a.fits else '-']
    save(out/'command.json',dict(phase=a.phase,mode=a.mode,input_sha256=digest(a.input),input=str(a.input),jobs_sha256=digest(out/'jobs.tsv'),started=utc(),argv=cmd,runtime_sha256=digest(HERE/'runtime.json')))
    start=time.monotonic()
    with (out/'java.log').open('x') as log:
        c=subprocess.run(['/usr/bin/time','-l',*cmd],stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,))
    elapsed=time.monotonic()-start
    if c.returncode:
        save(out/'failure.json',dict(rc=c.returncode,elapsed=elapsed));print((out/'java.log').read_text()[-1800:]);raise SystemExit(c.returncode)
    peaks={}
    for line in (out/'java.log').read_text().splitlines():
        for nm in ('maximum resident set size','peak memory footprint'):
            if line.strip().endswith(nm):peaks[nm]=int(line.strip().split()[0])
    assert 'maximum resident set size' in peaks
    info=dict(exit=0,phase=a.phase,mode=a.mode,elapsed_seconds=elapsed,peak_bytes=peaks,utc=utc(),pid=json.loads((out/'process.json').read_text())['pid'],native_work=json.loads((out/'work.json').read_text()))
    if train:
        steps=rows(out/'updates.jsonl');terms=rows(out/'terms.jsonl')
        assert len(steps)==384 and len(terms)==4608
        snapshots={str(p.relative_to(out)):digest(p) for p in sorted(out.glob('*/*.bin'))}
        assert len(snapshots)==12 and len({v for k,v in snapshots.items() if k.endswith('start.bin')})==1
        info.update(total_optimizer_steps=len(steps),total_loss_terms=len(terms),snapshots=snapshots)
    else:
        assert info['pid']!=json.loads((a.fits/'complete.json').read_text())['pid']
        ans=rows(out/'answers.jsonl')
        assert len(ans)==9*len(records)
        info.update(answers=len(ans),probe_work=json.loads((out/'probe-work.json').read_text()),train_checkpoint_hashes=json.loads((a.fits/'complete.json').read_text())['snapshots'])
    save(out/'complete.json',info);print(f'Completed {out.name}, {elapsed:.1f} s',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='phase',required=True)
    sub.add_parser('prepare')
    for phase in ('train','eval'):
        s=sub.add_parser(phase);s.add_argument('--input',required=True,type=Path);s.add_argument('--out',required=True,type=Path);s.add_argument('--mode',choices=['fixed','live'],default='fixed');s.add_argument('--fits',required=phase=='eval',type=Path)
    a=p.parse_args()
    if a.phase=='prepare':prepare()
    else:run(a)

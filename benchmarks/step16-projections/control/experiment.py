import sys,os,time,json,traceback,subprocess,contextlib,signal,tempfile,fcntl,hashlib,csv
from pathlib import Path
from statistics import mean,median
from datetime import datetime,timezone
ROOT=Path('/private/tmp/nnjava-step16')
OUT=ROOT/'results'
OLD=Path('/private/tmp/nnjava-step15-4k')
BUILD=Path('/private/tmp/nnjava-step14-4k/session/build')
REF=Path('/private/tmp/nnjava-step14-4k/session/run/pair-1')
sys.path.insert(0,'/private/tmp/nnjava-step14-4k/repo/benchmarks/step13-context')
from run import Engine,MODEL,FIX,sha
INFO=json.loads((BUILD/'build.json').read_text())
IDS=FIX/'tokens-4096.csv'
KEYS=('q','o','d4','d6')
def log(msg):print(datetime.now(timezone.utc).isoformat(),msg,flush=True)
def record(path,values):
    if not values:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,values[0],lineterminator='\n');w.writeheader();w.writerows(values)
def cfg(s):return 'cfg_'+'_'.join(str(s.get(r,0)) for r in KEYS)
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def run_phase(fd,dest,selections):
    dest.mkdir()
    enable={k:max(s.get(k,0) for s in selections.values()) for k in KEYS}
    routes={'stock':cfg({}),**{k:cfg(s) for k,s in selections.items()}}
    arms=[*routes,'llama']
    trials=[];tokens=[];numeric=[];summary=[]
    cp=':'.join([str(ROOT/'control/classes'),str(ROOT/'square/classes'),str(ROOT/'down/classes'),INFO['cp']])
    for pair in [1,2]:
        pd=dest/f'pair-{pair}';pd.mkdir()
        with contextlib.ExitStack() as stack:
            engines={}
            for engine in (['java','llama'] if pair==1 else ['llama','java']):
                d=pd/engine;d.mkdir()
                cmd=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-cp',cp,'org.dynamisengine.nn.inference.llama31metal.Resident16',MODEL,IDS,d,REF/'nnjava',cfg(enable),pair] if engine=='java' else [BUILD/'native','context',MODEL,IDS,d,4096]
                log(f'{dest.name} {pair}: loading {engine}')
                eng=engines[engine]=Engine(stack,cmd,pd/(engine+'.log'),fd)
                if engine=='java':
                    for name,route in routes.items():
                        eng.send(route);eng.run('capture')
                    h=read(d/'hashes.csv')
                    if len(h)!=len(routes)*129 or any(x['matched']!='true' for x in h):raise RuntimeError('Java numerical gate')
                    for name,route in routes.items():
                        if {int(x['position']) for x in h if x['route']==route}!=set(range(4095,4224)):raise ValueError(name+' coverage')
                else:
                    eng.run('capture')
                    if 'offloaded 33/33 layers to GPU' not in (pd/'llama.log').read_text():raise ValueError('native offload')
                    for i in range(4095,4224):
                        fn=f'logits-{i}.f32';got=sha(d/fn);expected=sha(REF/'llama'/fn)
                        numeric.append(dict(pair=pair,position=i,sha256=got,expected=expected,match=got==expected))
                    record(dest/'native-hashes.csv',numeric)
                    if not all(x['match'] for x in numeric):raise RuntimeError('native numerical gate')
            for b in range(4):
                order=arms[b%len(arms):]+arms[:b%len(arms)]
                if pair==2:order=order[::-1]
                for ordinal,a in enumerate(order):
                    eng=engines['llama' if a=='llama' else 'java']
                    if a!='llama':eng.send(routes[a])
                    eng.run('warm')
                    x=eng.run('bench')
                    trials.append(dict(pair=pair,block=b+1,arm=a,order=ordinal+1,route=routes.get(a,'native'),total_ns=x[0],ms_token=x[0]/128e6,first_ms=x[1]/1e6))
                    tokens.extend(dict(pair=pair,block=b+1,arm=a,offset=i,wall_ns=n) for i,n in enumerate(x[1:]))
                    record(dest/'trials.csv',trials);record(dest/'tokens.csv',tokens)
                log(f'{dest.name} {pair} block {b+1}/4 complete')
    passing={}
    for name,s in selections.items():
        diffs=[];blocks=[]
        for pair in [1,2]:
            for b in range(1,5):
                lookup={r['arm']:r for r in trials if r['pair']==pair and r['block']==b}
                a=lookup[name];stock=lookup['stock'];native=lookup['llama']
                diff=stock['ms_token']-a['ms_token']
                blocks.append(dict(pair=pair,block=b,arm=name,stock_ms=stock['ms_token'],candidate_ms=a['ms_token'],native_ms=native['ms_token'],stock_order=stock['order'],candidate_order=a['order'],saved_ms=diff))
                diffs.append(diff)
        win=sum(x>0 for x in diffs)
        ok=win>=7 and min(mean(diffs[:4]),mean(diffs[4:]))>0
        if ok:passing[name]=s
        summary.append(dict(arm=name,route=cfg(s),wins=win,blocks=8,pair1_ms=mean(diffs[:4]),pair2_ms=mean(diffs[4:]),mean_saved_ms=mean(diffs),median_saved_ms=median(diffs),stock_ms=mean(r['stock_ms'] for r in blocks),candidate_ms=mean(r['candidate_ms'] for r in blocks),native_ms=mean(r['native_ms'] for r in blocks),stock_first_ms=mean(r['saved_ms'] for r in blocks if r['stock_order']<r['candidate_order']),candidate_first_ms=mean(r['saved_ms'] for r in blocks if r['stock_order']>r['candidate_order']),passed=ok))
        record(dest/(name+'-blocks.csv'),blocks)
    record(dest/'summary.csv',summary)
    return passing
def campaign(fd):
    for path,digest in json.loads((OLD/'results/ordinary/provenance.json').read_text()).items():
        if sha(Path(path))!=digest:raise RuntimeError('fixture changed '+path)
    log('Starting isolated screen')
    proc=subprocess.run([sys.executable,'-B',str(ROOT/'screen/run.py')],pass_fds=(fd,),timeout=1800)
    if proc.returncode:raise RuntimeError('screen failed, exit '+str(proc.returncode))
    sel=json.loads((OUT/'screen/selected.json').read_text());assert set(sel)==set(KEYS) and all(sel[k] in ((0,1) if k in ('q','o') else (0,1,2,4)) for k in KEYS)
    selected={k:{k:v} for k,v in sel.items() if v}
    log('Screen selection '+str(sel))
    if selected:
        passed=run_phase(fd,OUT/'individual',selected)
        if len(passed)>1:
            combine={k:v for row in passed.values() for k,v in row.items()}
            log('Qualifying independently successful routes together '+str(combine))
            run_phase(fd,OUT/'combined',{'combined':combine})
    (OUT/'completed.json').write_text(json.dumps(dict(status='complete',screen=sel,finished=datetime.now(timezone.utc).isoformat()),indent=2))
if __name__=='__main__':
    if '--worker' in sys.argv:campaign(int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']))
    else:
        lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
        with lock.open('a+') as l:
            log('Waiting for common GPU lock');fcntl.flock(l,fcntl.LOCK_EX);fd=l.fileno();os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']=str(fd)
            proc=subprocess.Popen([sys.executable,'-B',__file__,'--worker'],start_new_session=True,pass_fds=(fd,))
            try:sys.exit(proc.wait(timeout=3500))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM);raise

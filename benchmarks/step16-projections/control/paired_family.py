from experiment import *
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
                name=next(iter(selections))
                java_pair=['stock',name] if (b+pair)%2==1 else [name,'stock']
                order=(['llama']+java_pair) if (b//2+pair)%2==1 else (java_pair+['llama'])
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

def one_family(fd):
    selected=json.loads((OUT/'completed.json').read_text())['screen']
    if not (selected['d4'] and selected['d6']):
        log('Down family does not have two exact isolated winners');return
    base={'d4':selected['d4'],'d6':selected['d6']}
    done=read(OUT/'individual/summary.csv')
    previous=read(OUT/'combined/summary.csv') if (OUT/'combined/summary.csv').exists() else []
    def known(route):return next((r for r in previous if r['route']==cfg(route)),None)
    matched=known(base)
    if matched:
        decision=matched['passed']=='True'
        log('Exact family already timed in first confirmation '+cfg(base))
    else:
        decision=bool(run_phase(fd,OUT/'down-family',{'down-family':base}))
    square={r['arm']:1 for r in done if r['arm'] in ('q','o') and r['passed']=='True'}
    both={**square,**base}
    if decision and square and not known(both):
        run_phase(fd,OUT/'family-plus-square',{'family-plus-square':both})
    (OUT/'family-complete.json').write_text(json.dumps({'status':'complete','down_family_passed':decision,'original_route_already_measured':bool(matched),'finished':datetime.now(timezone.utc).isoformat()},indent=2))
if __name__=='__main__':
    if '--worker' in sys.argv:one_family(int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']))
    else:
        with (Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock').open('a+') as lock:
            log('Queuing complete down feature under shared GPU lock');fcntl.flock(lock,fcntl.LOCK_EX)
            fd=lock.fileno();os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']=str(fd)
            worker=subprocess.Popen([sys.executable,'-B',__file__,'--worker'],pass_fds=(fd,),start_new_session=True)
            try:sys.exit(worker.wait(timeout=1650))
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid,signal.SIGTERM);raise

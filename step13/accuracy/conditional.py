"""Finite Step 13 controller: score completed interventions, then test batch dependence only if wide residual missed."""
from pathlib import Path
import os,sys,json,time,fcntl,tempfile,subprocess,datetime as dt
HERE=Path(__file__).resolve().parent
r=Path('/private/tmp/step13-20261128');a=r/'accuracy';c=r/'control'
deadline=time.monotonic()+6*3600
def stamp():return dt.datetime.now(dt.timezone.utc).isoformat()
def stages():return {row['stage']:row['exit'] for row in map(json.loads,(c/'stages.jsonl').read_text().splitlines())}
def remaining():
    if time.monotonic()>=deadline:raise TimeoutError('step13 causal/selector/context controller did not finish within six hours')
def stage(name,cmd,fd):
    start=stamp();print(start,name,flush=True);cmd=list(map(str,cmd))
    with (c/(name+'.log')).open('x') as log:
        proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,),timeout=1800)
    with (c/'stages.jsonl').open('a') as log:print(json.dumps(dict(stage=name,argv=cmd,start=start,end=stamp(),exit=proc.returncode)),file=log)
    return proc.returncode
def main():
    while 'operator-replay' not in stages():
        remaining();time.sleep(2)
    lockpath=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    with lockpath.open('a') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:remaining();time.sleep(2)
        fd=lock.fileno();os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD']=str(fd);old='/private/tmp/nnjava-step12-prefill'
        py=[sys.executable,'-B'];failed=[];s=stages()
        if s.get('transplant')==0:
            rc=stage('accuracy-splice-scores',py+[HERE/'score_splice.py','--root',a,'--step12',old,'--intervene',a/'intervene','--out',a/'intervention-scores.csv'],fd)
            if rc:failed.append('transplant-score')
        for key,refs,nn,out,docs in [('wide-original','native-all','nn-all','scores-wide',[]),('wide-fresh','native-fresh','nn-fresh','scores-wide-fresh',['--documents','estuary'])]:
            if s.get(key)==0:
                rc=stage('accuracy-'+key+'-scores',py+[HERE/'score_panel.py','--step12',old,'--native',a/refs,'--nn',r/'residual'/nn,'--out',a/out,*docs],fd)
                if rc:failed.append(key+'-score')
            else:failed.append(key+'-capture')
        if (a/'scores-wide/summary.json').is_file():
            wide=json.loads((a/'scores-wide/summary.json').read_text())
            failed_orig=[x for k in ('native-packed','native-direct') for x in wide[k]['failures'] if (x[0],x[1]) in [('legal',388),('technical',102)]]
            (a/'batch-trigger.json').write_text(json.dumps(dict(original_failures=failed_orig,run=bool(failed_orig),rule='Run when either widened route still misses either of the two original failing positions.'),indent=2)+'\n')
            if failed_orig:
                model=json.loads((c/'native-all.json').read_text())['argv'][1];cp=(a/'bin-chunk/classpath.txt').read_text().strip()
                runs=[('native-chunk',[a/'bin-chunk/chunk',model,a/'native-all',a/'native-chunk']),
                      ('nn-chunk',['java','--enable-native-access=ALL-UNNAMED','-Xmx10g','-cp',cp,'org.dynamisengine.nn.inference.llama31metal.ChunkCapture',model,a/'native-all',a/'nn-chunk'])]
                ok=True
                for key,cmd in runs:
                    if stage(key,cmd,fd)!=0:failed.append(key);ok=False
                if ok and stage('accuracy-batch-scores',py+[HERE/'score_chunk.py',a,old],fd):failed.append('batch-score')
        rc=stage('accuracy-compact-collection',py+[HERE/'collect_results.py',a,r/'docs/docs/evidence/benchmarks-1.15-step13/accuracy'],fd)
        if rc:failed.append('compact-collect')
        print(stamp(),failed,flush=True);return bool(failed)
if __name__=='__main__':sys.exit(main())

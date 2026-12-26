"""Summarize true model work from the per-phase ledgers and the worker dispatch log."""
import hashlib,json
from datetime import datetime
from pathlib import Path
def main(root):
    q=root/'control/queue'
    jobs=sorted([json.loads(p.read_text()) for p in q.glob('*.done.json')],key=lambda x:x['start'])
    for a,b in zip(jobs,jobs[1:]):
        assert datetime.fromisoformat(a['end'])<=datetime.fromisoformat(b['start'])
    phases=[]
    for j in jobs:
        d=root/'runs'/j['name']
        phase=dict(name=j['name'],job_seconds=j['seconds'],exit=j['exit'],started=j['start'])
        if j['exit']!=0:phases.append(phase);continue
        c=json.loads((d/'complete.json').read_text());meta=json.loads((d/'command.json').read_text());t=c['totals']
        mode=meta['options']['mode']
        for key in ('student','source'):
            phase[key+'_distributions']=t[key+'_prefills']+t[key+'_decode_calls']
            phase[key+'_prefix_tokens']=t[key+'_prefill_tokens']
        phase.update(mode=mode,updates=c['updates'],output_positions=t['positions'],loss_terms=t['loss_positions'],teacher_selected=t['teacher_selections'],jvm_seconds=c['elapsed_seconds'],peak_rss_bytes=c['peak_bytes']['maximum resident set size'],peak_footprint_bytes=c['peak_bytes']['peak memory footprint'])
        if c['adapter_sha256']:phase['adapter_sha256']=c['adapter_sha256']
        phases.append(phase)
    return dict(phases=phases,serial_no_overlap=True,total_process_seconds=sum(p.get('jvm_seconds',0) for p in phases),native_successes=sum(p['exit']==0 for p in phases),max_peak_rss_bytes=max(p.get('peak_rss_bytes',0) for p in phases),failed_attempts=[p for p in phases if p['exit']])
if __name__=='__main__':
    import sys
    r=Path(sys.argv[1]).resolve()
    out=main(r)
    Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n')
    print(out['native_successes'],'completed hardware measurements')

"""Count actual model work and elapsed wall time from the completed hardware jobs."""
import collections, datetime, json
from pathlib import Path
root=Path(__file__).resolve().parent.parent
def read(p):return json.loads(p.read_text())
def main():
    jobs=sorted([read(p) for p in (root/'control/queue').glob('*.done.json')],key=lambda j:j['start'])
    duration=lambda a,b:(datetime.datetime.fromisoformat(b)-datetime.datetime.fromisoformat(a)).total_seconds()
    assert all(a['end'] <= b['start'] for a,b in zip(jobs,jobs[1:]))
    phases={}
    for p in (root/'model/results').glob('*/complete.json'):
        info=read(p)
        d=p.parent; counts=collections.Counter()
        for s in (d/'answers.jsonl').read_text().splitlines():
            x=json.loads(s);w=x['work'];counts['answers']+=1;counts['response_positions']+=x['position_count'];counts['response_wall_ns']+=x['elapsed_ns']
            for k,v in w.items():counts[k]+=v
        phases[d.name]={'work':dict(counts),'jvm_including_load_seconds':info['elapsed_seconds'],'jvm_peak_bytes':info['peak_bytes'],'load_and_tokenizer_seconds':read(d/'model.json')['open_and_tokenizer_ns']/1e9}
    result={'jobs':jobs,'all_intervals_disjoint':True,'hardware_process_seconds':sum(duration(j['start'],j['end']) for j in jobs),'wall_first_to_last_seconds':duration(jobs[0]['start'],jobs[-1]['end']),'per_java_phase':phases,'nnjava_model_seconds_with_startup':sum(v['jvm_including_load_seconds'] for v in phases.values()),'peak_process_RSS_bytes':max(v['jvm_peak_bytes']['maximum resident set size'] for v in phases.values()),'note':'RSS and physical footprint from macOS time -l for each Java process; source/selection counts distinguish teacher being computed from its token being selected.'}
    (root/'audit/work.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()

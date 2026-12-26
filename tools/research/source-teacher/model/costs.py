"""Aggregate charged work and measured M4 costs from the per-answer ledgers."""
import collections,csv,json,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def csvwrite(path,records):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def main():
    arms=[];phases=[]
    for phase in ['smoke','dev','keydev','devswitch','devrandom','fresh','keyfresh']:
        b=P/'results'/phase
        c=read(b/'complete.json');groups=collections.defaultdict(list)
        for r in lines(b/'answers.jsonl'):groups[r['arm']].append(r)
        phases.append(dict(phase=phase,wall_seconds=c['elapsed_seconds'],open_and_tokenizer_seconds=read(b/'model.json')['open_and_tokenizer_ns']/1e9,
                           peak_process_rss_bytes=c['peak_bytes']['maximum resident set size'],peak_process_footprint_bytes=c['peak_bytes'].get('peak memory footprint'),rollouts=c['rollouts'],answer_positions=c['positions']))
        for arm,results in groups.items():
            cat=collections.Counter()
            for r in results:cat.update(r['work'])
            elapsed=sum(r['elapsed_ns'] for r in results); toks=sum(r['position_count'] for r in results)
            sc=sum(bool(r['work']['student_prefill_tokens']) for r in results);tc=sum(bool(r['work']['source_prefill_tokens']) for r in results)
            arms.append(dict(phase=phase,arm=arm,requests=len(results),answer_positions=toks,positions_source_selected=sum(r['teacher_calls_selected'] for r in results),
                             student_prefill_calls=sc,teacher_prefill_calls=tc,student_prefill_tokens=cat['student_prefill_tokens'],teacher_prefill_tokens=cat['source_prefill_tokens'],
                             student_decode_forwards=cat['student_decode_calls'],teacher_decode_forwards=cat['source_decode_calls'],
                             student_prefill_seconds=cat['student_prefill_ns']/1e9,teacher_prefill_seconds=cat['source_prefill_ns']/1e9,student_decode_seconds=cat['student_decode_ns']/1e9,teacher_decode_seconds=cat['source_decode_ns']/1e9,
                             total_instrumented_answer_seconds=elapsed/1e9,median_answer_milliseconds=statistics.median(r['elapsed_ns']/1e6 for r in results),
                             mean_ms_per_emitted_position=elapsed/1e6/toks))
    csvwrite(P/'open-phase-costs.csv',phases);csvwrite(P/'open-arm-costs.csv',arms)
    print(json.dumps(dict(phases=len(phases),rollouts=sum(r['requests'] for r in arms),positions=sum(r['answer_positions'] for r in arms),seconds=sum(r['wall_seconds'] for r in phases),peak_rss_bytes=max(r['peak_process_rss_bytes'] for r in phases),peak_footprint_bytes=max(r['peak_process_footprint_bytes'] for r in phases)),indent=2))
if __name__=='__main__':main()

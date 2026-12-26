"""Apply the frozen role screen gate, retaining receipts and comparisons for every rejection."""
import csv, json, statistics
from pathlib import Path
from collections import Counter
here = Path(__file__).resolve().parent
default = here.parent/'results/screen'
groups = {'q-shuffle':'q','o-shuffle':'o',**{f'down{n}-{size}':f'd{n}' for n in (4,6) for size in (1,2,4)}}
def read(path):
    with path.open() as stream:return list(csv.DictReader(stream))
def save(path, rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def score(dest=default):
    forks,paired,summary=[],[],[]
    for fork in (1,2):
        path=dest/f'fork-{fork}'
        assert (path/'complete.txt').is_file(),path
        errors=read(path/'errors.csv');checks=read(path/'checks.csv');rounds=read(path/'rounds.csv')
        group_checks=Counter((x['variant'],x['arm'],int(x['round'])) for x in checks)
        for v,kind in groups.items():
            ncall=32 if kind in ['q','o'] else 16
            target=[r for r in rounds if r['variant']==v and int(r['round'])>=0]
            pairs={}
            for r in target:
                assert int(r['fork'])==fork and int(r['dispatches'])==ncall and int(r['gpu_ns'])>0
                key=int(r['round'])
                assert r['arm'] not in pairs.setdefault(key,{})
                pairs[key][r['arm']]=r
            prec=all(r['matched']=='true' and r['actual_sha256']==r['expected_sha256'] for r in checks if r['variant']==v)
            err='; '.join(r['detail'] for r in errors if r['variant']==v)
            if not err:
                assert len(pairs)==20 and all(set(p)=={'stock','candidate'} for p in pairs.values())
                for rnd in (-1,19):
                    for arm in ['stock','candidate']:
                        assert group_checks[v,arm,rnd]==ncall
                        indices={int(x['layer']) for x in checks if x['variant']==v and x['arm']==arm and int(x['round'])==rnd}
                        assert len(indices)==ncall
                assert prec
            rows=[]
            for rnd,p in sorted(pairs.items()):
                if len(p)!=2:continue
                s,c=p['stock'],p['candidate']
                assert {int(s['order']),int(c['order'])}=={0,1}
                row={'fork':fork,'round':rnd,'variant':v,'stock_first':int(s['order'])==0,
                     'stock_gpu_ms':int(s['gpu_ns'])/1e6,'candidate_gpu_ms':int(c['gpu_ns'])/1e6,
                     'gpu_saved_ms':(int(s['gpu_ns'])-int(c['gpu_ns']))/1e6,
                     'gpu_gain_pct':100*(1-int(c['gpu_ns'])/int(s['gpu_ns'])),
                     'wall_gain_pct':100*(1-int(c['wall_ns'])/int(s['wall_ns']))}
                rows.append(row)
            paired.extend(rows)
            sfirst=[r['gpu_gain_pct'] for r in rows if r['stock_first']]
            cfirst=[r['gpu_gain_pct'] for r in rows if not r['stock_first']]
            pct=statistics.median(r['gpu_gain_pct'] for r in rows) if rows else None
            wins=sum(r['gpu_gain_pct']>0 for r in rows)
            sm=statistics.median(sfirst) if sfirst else None
            cm=statistics.median(cfirst) if cfirst else None
            if not err:assert len(cfirst)==len(sfirst)==10
            passed=not err and prec and len(rows)==20 and pct>=1 and wins>=15 and sm>0 and cm>0
            forks.append(dict(fork=fork,variant=v,pairs=len(rows),passes=passed,exact_checks=prec and not err,
                              median_gpu_saving_pct=pct,median_gpu_saved_ms=statistics.median(r['gpu_saved_ms'] for r in rows) if rows else None,
                              stock_first_saving_pct=sm,candidate_first_saving_pct=cm,gpu_wins=wins,
                              median_stock_gpu_ms=statistics.median(r['stock_gpu_ms'] for r in rows) if rows else None,
                              median_candidate_gpu_ms=statistics.median(r['candidate_gpu_ms'] for r in rows) if rows else None,
                              median_wall_saving_pct=statistics.median(r['wall_gain_pct'] for r in rows) if rows else None,
                              rejection=err))
    selected={k:0 for k in ['q','o','d4','d6']}
    best={}
    for v,kind in groups.items():
        runs=[r for r in forks if r['variant']==v]
        valid=all(r['passes'] for r in runs)
        allrows=[r for r in paired if r['variant']==v]
        pooled=statistics.median([r['gpu_gain_pct'] for r in allrows]) if allrows else None
        check=dict(variant=v,role=kind,passes_both=valid,pooled_median_gpu_saving_pct=pooled,
                   fork1_gpu_win_pairs=runs[0]['gpu_wins'],fork2_gpu_win_pairs=runs[1]['gpu_wins'],
                   fork1_median_pct=runs[0]['median_gpu_saving_pct'],fork2_median_pct=runs[1]['median_gpu_saving_pct'],
                   pooled_median_saved_ms=statistics.median([r['gpu_saved_ms'] for r in allrows]) if allrows else None)
        summary.append(check)
        if valid and (kind not in best or pooled>best[kind]):
            best[kind]=pooled;selected[kind]=1 if kind in ('q','o') else int(v.split('-')[-1])
    save(dest/'fork-summary.csv',forks)
    if paired:save(dest/'pairs.csv',paired)
    save(dest/'summary.csv',summary)
    (dest/'selected.json').write_text(json.dumps(selected,indent=2)+'\n')
    return selected
if __name__=='__main__':print(json.dumps(score()))

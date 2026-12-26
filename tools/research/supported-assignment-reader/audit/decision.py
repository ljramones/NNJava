"""Independently compute strict factual results and the promotion gate from frozen semantic labels."""
from collections import Counter, defaultdict
import json
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def lines(path):return [json.loads(t) for t in path.read_text().splitlines()]
def read(path):return json.loads(path.read_text())
def md_sheet(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    S=ROOT/'score/out';A=ROOT/'audit'
    keyed={x['example_key']:x for x in lines(ROOT/'data/score-only/keys.jsonl')}
    labels={v['card']:v for src in ('automatic.jsonl','manual.jsonl') for v in lines(S/src)}
    items=lines(S/'scored.jsonl')
    result={}
    for r in items:
        k,arm=r['example_key'],r['arm'];x=keyed[k];l=labels[r['blind_card']]
        correct=(r['stop']=='eog' and l['kind']=='single' and l['assignments']==[[x['worker'],x['object']]])
        assert correct==r['correct']
        assert (k,arm) not in result
        result[k,arm]=correct
    assert len(result)==544
    arms=('baseline','candidate');listed=('w0i0','w0i1','w1i0','w1i1')
    docs={};totals={};rescues=[];losses=[]
    for key,x in keyed.items():
        if x['cohort']!='fresh':continue
        delta=int(result[key,'candidate'])-int(result[key,'baseline'])
        if delta>0:rescues.append(key)
        if delta<0:losses.append(key)
        for arm in arms:
            docs.setdefault((x['family'],arm),{})[(x['side'],x['view'])]=result[key,arm]
    docrows=[]
    for family in sorted(set(p for p,a in docs)):
        row={'family':family}
        for arm in arms:
            vals=docs[family,arm]
            assert len(vals)==10
            bad=[(side,v) for v in listed for side in ('a','b') if not vals[side,v]]
            row[arm]=not bad
            row[arm+'_listed_misses']=' '.join(side+'/'+v for side,v in bad)
            row[arm+'_matched_no_list']=vals['a','matched_none'] and vals['b','matched_none']
        docrows.append(row)
    assert len(docrows)==8
    for view in (*listed,'matched_none'):
        group=[k for k,v in keyed.items() if v['cohort']=='fresh' and v['view']==view]
        x={arm:sum(result[k,arm] for k in group) for arm in arms}
        for arm in arms:
            x[arm+'_pairs']=sum(all(d[side,view] for side in ('a','b')) for (family,a),d in docs.items() if a==arm)
        x['rescued']=sum(k in rescues for k in group);x['lost']=sum(k in losses for k in group)
        totals[view]=x
    arch=[k for k,x in keyed.items() if x['archived_correct'] is not None]
    old_correct=[k for k in arch if keyed[k]['archived_correct']]
    stock_relabels=[k for k in arch if bool(keyed[k]['archived_correct'])!=result[k,'baseline']]
    dropped=[k for k in old_correct if not result[k,'candidate']]
    broads=[k for k in arch if keyed[k]['pair']=='p2' and keyed[k]['view']=='w0i0']
    named=[k for k in broads if keyed[k]['side']=='a']
    assert len(arch)==96 and len(broads)==6 and len(named)==3
    historical_repair=all(not result[k,'baseline'] and result[k,'candidate'] for k in named)
    base_docs=sum(r['baseline'] for r in docrows); cand_docs=sum(r['candidate'] for r in docrows)
    current=read(S/'verdict.json')
    assert current['fresh_documents']['baseline']==base_docs and current['fresh_documents']['candidate']==cand_docs
    assert current['primary_history_repaired']==historical_repair
    assert current['archived_vs_candidate']['newly_wrong']==len(dropped)
    assert current['fresh_replies']['newly_correct']==len(rescues) and current['fresh_replies']['newly_wrong']==len(losses)
    gate=not dropped and not losses and cand_docs>base_docs and historical_repair
    assert gate==current['qualifies_for_broader_testing']
    integrity=read(A/'integrity.json')
    assert integrity['historical_identical']==96 and integrity['historical_count']==96
    md_sheet(A/'fresh-document-detail.csv',docrows)
    md_sheet(A/'fresh-cells.csv',[dict(view=k,**v) for k,v in totals.items()])
    verdict=dict(historical_exact=96,named_failure_repairs=sum(result[k,'candidate'] for k in named),named_failure_total=len(named),
        all_tool_library_repairs=sum(result[k,'candidate'] for k in broads),all_tool_library_total=len(broads),
        archive_original_correct=len(old_correct),archive_lost=dropped,archive_relabels=stock_relabels,
        fresh_documents=dict(baseline=base_docs,candidate=cand_docs),fresh_rescues=sorted(rescues),fresh_losses=sorted(losses),broader_testing=gate)
    (A/'decision.json').write_text(json.dumps(verdict,indent=2)+'\n')
if __name__=='__main__':main()

"""Compare independent same-checkpoint one-row and 512-row graph executions at fixed token positions."""
from pathlib import Path
import sys,itertools
from score_panel import table
from trace_scores import TARGET,load_metric
if __name__=='__main__':
    reverse=len(sys.argv)>3 and sys.argv[3]=="--reverse"
    root=Path(sys.argv[1]);sys.path.insert(0,str(Path(sys.argv[2])/'step10'));rr=[]
    for doc,position in TARGET.items():
        paths={'native512':root/'native-all'/doc, 'packed512':root/'nn-all'/doc/'packed',
               'native1':root/'native-chunk'/doc/'ordinary','packed1':root/'nn-chunk'/doc}
        for pos in [63,position]:
            for x,y in itertools.combinations(paths,2):
                if reverse:x,y=y,x
                name='logits-'+str(pos)+'.f32'
                rr.append(dict(document=doc,position=pos,reference=x,candidate=y,**load_metric(paths[x]/name,paths[y]/name)))
    table(root/('chunk-reverse.csv' if reverse else 'chunk-comparisons.csv'),rr)

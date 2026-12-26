"""Archive the fixed two-first-piece predictions independently of any newly generated answer."""
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SRC=Path('/private/tmp/nnjava-step32/head/out/contributions.csv')
def main():
    with SRC.open() as f:
        cells={ (r['arm'],r['wording'],r['record']):float(r['first_cl_cr']) for r in csv.DictReader(f)
               if (r['order'],r['step']) in [('BA','96'),('common','0')]}
    out=[]
    for arm,word,side in sorted(cells):
        key=(arm,word,side)
        v=cells[key]
        other=cells[arm,word,'B' if side=='A' else 'A']
        out.append(dict(head=arm,wording=word,side=side,ordinary_cl_minus_cr=v,expected_gain5_cl_minus_cr=3*v-2*other))
    assert len(out)==36
    with (ROOT/'control/predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n');w.writeheader();w.writerows(out)
if __name__=='__main__':main()

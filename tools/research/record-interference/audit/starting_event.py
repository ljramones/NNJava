"""Validate the public Step 28 event and pin its evidence before interpreting the replay."""
import hashlib,json,subprocess,zipfile
from pathlib import Path
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1]
PREV=Path('/private/tmp/nnjava-step28')
ARCHIVE=Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step28/NNJava-Step28-review.zip'
def sha(b):return hashlib.sha256(b).hexdigest()
def rows(b):return [json.loads(s) for s in b.splitlines()]
def check(source):
    mid=rows(source['runs/mid-fix-two/positions.jsonl'])
    pos=rows(source['runs/fix-two/positions.jsonl'])
    answers=rows(source['runs/fix-two/answers.jsonl'])
    def choice(rs,step):
        chain=sorted([v for v in rs if v['id']=='q00b-two-teach' and v['update_before']==step and v['rollout']==0],key=lambda x:x['pos'])
        assert ''.join(q['piece'] for q in chain[:3])=='Ada takes the'
        t=chain[3]
        return dict(step=step,prefix_ids=[q['token'] for q in chain[:3]],logits_base=t['base_logits_sha256'],logits_adapted=t['student_logits_sha256'],token=t['token'],piece=t['piece'])
    a=choice(mid,48);b=choice(pos,49)
    taught=[v for v in answers if v['update_before']==48]
    assert len(taught)==1 and taught[0]['id']=='q00a-two-teach' and taught[0]['update_after']==49
    assert a['prefix_ids']==b['prefix_ids'] and a['logits_base']==b['logits_base'] and a['piece']==' cr' and b['piece']==' cl'
    return dict(before=a,after=b,taught=taught[0]['id'])
def main():
    required=['runs/mid-fix-two/positions.jsonl','runs/fix-two/positions.jsonl','runs/fix-two/answers.jsonl','runs/fix-two/complete.json','runs/fix-two/jobs.tsv','data/selected/two/teach.jsonl']
    assert sha(ARCHIVE.read_bytes())==ARCHIVE.with_suffix('.zip.sha256').read_text().split()[0]
    with zipfile.ZipFile(ARCHIVE) as z:
        src={n:z.read(n) for n in required}
        assert all(blob==(PREV/name).read_bytes() for name,blob in src.items())
    checkpoint_path=PREV/'runs/fix-two/midpoint.bin'
    mid=sha(checkpoint_path.read_bytes());assert mid==json.loads(src['runs/fix-two/complete.json'])['snapshot_sha256']['midpoint.bin']
    git=subprocess.check_output(['git','-C',str(R/'checkout'),'rev-parse','HEAD'],text=True).strip()
    assert git=='0112155ef64597916083e05811318d1f259a1099'
    out=dict(base=git,step28_review_sha256=sha(ARCHIVE.read_bytes()),compared_files={n:sha(blob) for n,blob in src.items()},midpoint=mid,event=check(src),utc=datetime.now(timezone.utc).isoformat())
    (R/'audit/starting-event.json').write_text(json.dumps(out,indent=2)+'\n')
    print(mid,'update 48 to 49 verified')
if __name__=='__main__':main()

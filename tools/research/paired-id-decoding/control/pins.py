"""Verify read-only inputs against the reviewed Step 32 archive and recheck them after the run."""
from pathlib import Path
import hashlib
import json
import zipfile
ROOT=Path(__file__).resolve().parents[1]
PRE=Path('/private/tmp/nnjava-step31')
PRE32=Path('/private/tmp/nnjava-step32')
Z=Path.home()/'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step32/NNJava-Step32-review.zip'
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    with zipfile.ZipFile(Z) as z:
        manifest={k:h for h,k in [line.split('  ',1) for line in z.read('SHA256SUMS').decode().splitlines()]}
        def verified(k):
            blob=z.read(k)
            assert hashlib.sha256(blob).hexdigest()==manifest[k],k
            return blob
        checkpoint=json.loads(verified('control/inputs/runtime.json'))
        assert json.loads((ROOT/'control/runtime.json').read_text())==checkpoint
        heads=json.loads(verified('control/inputs/adapter-hashes.json'))['pairs']['bell']
        used=['kl-AB/start.bin','kl-BA/adapter.bin','preference-BA/adapter.bin']
        inputs={str(PRE/'runs/bell-fit'/k): heads[k] for k in used}
        inputs.update(checkpoint['jars'])
        inputs[checkpoint['fixed_model']]=checkpoint['checkpoint_sha256']
        for n in ['free','forced']:
            if n=='forced':
                name=PRE/'runs/bell-cold/forced-jobs.tsv'
                inputs[str(name)]=manifest['replay/native/forced-jobs.tsv']
            else:
                name=PRE/'data/bell/eval.jsonl'
                inputs[str(name)]=manifest['control/inputs/bell-questions.jsonl']
        for k in ['head/out/forks.jsonl','head/out/branches.jsonl','replay/native/answers.jsonl','replay/native/positions.jsonl']:
            inputs[str(PRE32/k)]=manifest[k]
    for k,h in inputs.items():
        assert sha(Path(k))==h,k
    receipt=dict(step32_commit='6cd54fd5f809b36dd19637d12501a881a08eba81',step32_zip_sha256=sha(Z),inputs=inputs)
    path=ROOT/'control/pins.json'
    if path.exists():
        assert json.loads(path.read_text())==receipt
    else:
        path.write_text(json.dumps(receipt,indent=2)+'\n')
    print('Verified model, three saved heads, Bell inputs, six runtime JARs and Step 32 reference ledgers.')
if __name__=='__main__':main()

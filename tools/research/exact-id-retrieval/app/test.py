"""CPU-only contract checks with independent store/reader JVMs for ingest, modification and restart."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jdk', type=Path)
    p.add_argument('--receipt', type=Path)
    opts = p.parse_args()
    base = Path(__file__).resolve().parent
    javac = opts.jdk / 'bin/javac' if opts.jdk else 'javac'
    java = opts.jdk / 'bin/java' if opts.jdk else 'java'
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        classes = folder / 'classes'
        classes.mkdir()
        subprocess.run([javac, '--release', '25', '-d', classes, base/'ExactRecords.java', base/'ExactRecordsTest.java'], check=True)
        receipts = []
        for stage in ('ingest', 'update', 'restart'):
            proc = subprocess.run([java, '-cp', classes, 'ExactRecordsTest', stage, folder/'store'],
                                  text=True, capture_output=True, check=True)
            assert proc.stdout.strip() == stage + ' pass'
            receipts.append({'stage':stage,'result':proc.stdout.strip(),'exit':proc.returncode})
        result = dict(suite='CPU exact record lifecycle', separate_jvms=3, cases=receipts)
        if opts.receipt:
            opts.receipt.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result))

if __name__=='__main__':
    main()

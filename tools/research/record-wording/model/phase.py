"""Run the two read-only Step 30 stages on the pinned backend under the shared lock."""
import argparse
import base64
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

MODEL = Path(__file__).resolve().parent
ROOT = MODEL.parent
SOURCES = ('Step28.java', 'Adapter.java', 'Evaluate30.java')
ARMS = ('parent', 'alternating-AB', 'alternating-BA', 'joint-AB', 'joint-BA')
ANCHORS = ('teach', 'original')
CLEAR = ('minimal', 'minimal_rev', 'independent', 'independent_rev')
PAIRS = ('p1', 'p2', 'p3', 'p4')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def utc():
    return datetime.now(timezone.utc).isoformat()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_pins(pin):
    check(digest(pin['fixed_model']) == pin['checkpoint_sha256'], 'Base GGUF digest')
    for path, sha in pin['jars'].items():
        check(digest(path) == sha, 'Dependency digest: ' + path)


def prompt(rec, *, teacher):
    ref = rec['source'] if teacher else '(none provided)'
    check(bool(rec['source']) and '(none provided)' not in rec['source'], 'Missing reference document')
    return ('<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n'
            'Follow the requested answer format. Give only the answer.'
            '<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nDocument ID: ' + rec['case_id'] +
            '\nReference: ' + ref + '\nQuestion: ' + rec['question'] +
            '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')


def prepare():
    pin = load(MODEL / 'pinned-runtime.json')
    verify_pins(pin)
    out = MODEL / 'classes'
    out.mkdir(exist_ok=True)
    java = Path(pin['java'])
    subprocess.run([str(java.with_name('javac')), '--release', '25', '-cp', os.pathsep.join(pin['jars']),
                    '-d', str(out), *(str(MODEL / name) for name in SOURCES)], check=True)
    javaversion = subprocess.check_output([java, '-version'], text=True, stderr=subprocess.STDOUT)
    check(javaversion.strip() == pin['java_version'].strip(), 'Pinned JDK differs')
    test = subprocess.check_output([java, '-cp', os.pathsep.join([str(out), *pin['jars']]), 'Step28', 'test'], text=True)
    fake = dict(case_id='ID', question='Question?', source='The source document.')
    check('Reference: (none provided)\nQuestion: Question?' in prompt(fake, teacher=False), 'student wrapper')
    check('The source document.' not in prompt(fake, teacher=False), 'student source leakage')
    check('Reference: The source document.\nQuestion: Question?' in prompt(fake, teacher=True), 'teacher wrapper')
    meta = dict(utc=utc(), fixed_model=pin['checkpoint_sha256'], jars=pin['jars'], java=javaversion,
                sources={s:digest(MODEL / s) for s in SOURCES},
                classes={p.name:digest(p) for p in sorted(out.glob('*.class'))},
                cpu_test=test.strip(), precision='PACKED', capacity=512, generation_cap=32)
    save(MODEL / 'runtime.json', meta)
    print(test.strip(), flush=True)


def job_rows(records, stage, weights):
    check(len(records) == 48 and len({r['id'] for r in records}) == 48, '48 unique fixture questions required')
    check({r['pair'] for r in records} == set(PAIRS), 'Unexpected document pairs')
    jobs = []
    for pair in PAIRS:
        group = [r for r in records if r['pair'] == pair]
        check(len({r['case_id'] for r in group}) == 2, f'{pair}: two source IDs required')
        check(len({(r['case_id'],r['template']) for r in group}) == 12, f'{pair}: missing ID/template')
        check({r['template'] for r in group} == set(ANCHORS + CLEAR), f'{pair}: unexpected template')
        for arm in (*ARMS, 'teacher') if stage == 'clear' else ARMS:
            source = arm == 'teacher'
            templates = ANCHORS + CLEAR if source else (CLEAR if stage == 'clear' else ANCHORS)
            path = '' if source else weights[pair][arm]['path']
            for r in group:
                if r['template'] in templates:
                    check(all(t not in r['id'] for t in ('\n', '\t')), 'Malformed ID')
                    full = prompt(r, teacher=source)
                    check((r['source'] in full) == source, 'Source separation ' + r['id'])
                    encoded = base64.b64encode(full.encode()).decode()
                    jobs.append((r['id'],r['pair'],arm,path,encoded))
    n = 80 if stage == 'anchors' else 208
    check(len(jobs) == len({(j[0],j[2]) for j in jobs}) == n, 'Incorrect phase manifest')
    return jobs


def verify_results(out, jobs):
    expected = {(j[0],j[2]) for j in jobs}
    answers = rows(out / 'answers.jsonl')
    check(len(answers) == len(expected) and {(a['id'],a['arm']) for a in answers} == expected, 'Answer coverage')
    positions = {}
    for p in rows(out / 'positions.jsonl'):
        k = (p['id'],p['arm'])
        positions.setdefault(k,[]).append(p)
    check(set(positions) == expected, 'Token ledger coverage')
    work = load(out / 'work.json')
    for a in answers:
        seq = positions[a['id'],a['arm']]
        check(len(seq) == len(a['emitted_ids']) and 0 < len(seq) <= 32, 'Decode length')
        check([p['token'] for p in seq] == a['emitted_ids'], 'Token ledger mismatch')
        check([p['pos'] for p in seq] == list(range(len(seq))), 'Token offsets')
        check(all(not p['eog'] for p in seq[:-1]), 'Premature EOG')
        check((a['stop'] == 'eog') == seq[-1]['eog'] and (seq[-1]['eog'] or len(seq)==32), 'Stop reason')
        if a['arm'] in ('parent','teacher'):
            check(all(p['base_sha256'] == p['student_sha256'] for p in seq), 'Frozen baseline changed')
    for teacher, label in [(False,'closed_book'),(True,'source_teacher')]:
        selected = [a for a in answers if (a['arm']=='teacher') == teacher]
        tokens = sum(len(a['emitted_ids']) for a in selected)
        w = work[label]
        check(w['sessions'] == w['prefills'] == len(selected), 'Session count')
        check(w['decodes'] == tokens-len(selected) and w['emitted_tokens'] == tokens,'Decode work')
        check(w['hidden_downloads'] == (0 if teacher else tokens),'Hidden reads')
        check(w['prompt_tokens'] == sum(a['prompt_tokens'] for a in selected),'Input tokens')
    check(work['optimizer_steps'] == 0, 'Unexpected optimizer work')
    return dict(answers=len(answers), terminations=dict(Counter(a['stop'] for a in answers)), native_work=work)


def run(stage, out):
    fd = int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock = Path(tempfile.gettempdir()) / f'dynamisgpu-step5-{os.getuid()}.lock'
    check(os.path.samestat(os.fstat(fd), lock.stat()), 'Wrong benchmark lock')
    pin = load(MODEL / 'pinned-runtime.json')
    runtime = load(MODEL / 'runtime.json')
    verify_pins(pin)
    for name, sha in runtime['classes'].items():
        check(digest(MODEL / 'classes' / name) == sha, 'Compiled class hash: ' + name)
    for name, sha in runtime['sources'].items():
        check(digest(MODEL / name) == sha, 'Compiled input source hash: ' + name)
    weights = load(ROOT/'control/checkpoints.json')['pairs']
    hashes = {}
    for pair in PAIRS:
        for arm in ARMS:
            w = weights[pair][arm]
            actual = hashes.get(w['path'])
            if actual is None:
                actual = digest(w['path'])
                hashes[w['path']] = actual
            check(actual == w['sha256'], 'Weight digest: '+arm+'/'+pair)
    data = ROOT/'data/inputs.jsonl'
    jobs = job_rows(rows(data), stage, weights)
    out.mkdir(exist_ok=True,parents=True)
    check(not any(out.iterdir()), 'Nonempty output: ' + str(out))
    job_file = out/'jobs.tsv'
    job_file.write_text(''.join('\t'.join(j)+'\n' for j in jobs))
    cp = os.pathsep.join([str(MODEL/'classes'), *pin['jars']])
    argv = [pin['java'],'--enable-native-access=ALL-UNNAMED','-Xmx4g','-cp',cp,
            'Evaluate30',pin['fixed_model'],str(job_file),str(out)]
    save(out/'command.json',dict(stage=stage,started=utc(),argv=argv,lock=str(lock),input_sha256=digest(data),
                                checkpoint_manifest_sha256=digest(ROOT/'control/checkpoints.json'),
                                jobs_sha256=digest(job_file),runtime_sha256=digest(MODEL/'runtime.json')))
    begin = time.monotonic()
    with (out/'java.log').open('x') as log:
        job = subprocess.run(['/usr/bin/time','-l',*argv],stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,))
    elapsed = time.monotonic()-begin
    if job.returncode:
        save(out/'failure.json',dict(exit=job.returncode,elapsed_seconds=elapsed))
        raise RuntimeError((out/'java.log').read_text()[-1800:])
    stats = verify_results(out, jobs)
    peaks = {}
    for line in (out/'java.log').read_text().splitlines():
        for name in ['maximum resident set size','peak memory footprint']:
            if line.strip().endswith(name):
                peaks[name] = int(line.strip().split()[0])
    for path, initial in hashes.items():
        check(digest(path) == initial, 'Adapter changed during read-only run: ' + path)
    save(out/'complete.json',dict(**stats,exit=0,elapsed_seconds=elapsed,peak_bytes=peaks,utc=utc(),
                                 pid=load(out/'process.json')['pid'],weights_unchanged=len(hashes),
                                 answers_sha256=digest(out/'answers.jsonl'),token_ledger_sha256=digest(out/'positions.jsonl')))
    print(f'Completed {stage}: {stats["answers"]} responses in {elapsed:.2f} seconds',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    actions=ap.add_subparsers(dest='command', required=True)
    actions.add_parser('prepare')
    p=actions.add_parser('run')
    p.add_argument('stage', choices=['anchors','clear'])
    p.add_argument('--out', type=Path, required=True)
    a=ap.parse_args()
    if a.command == 'prepare':
        prepare()
    else:
        run(a.stage,a.out.resolve())

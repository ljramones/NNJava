"""Verify the Bell-only native replay and enumerate actual free-decoding divergences."""
import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
PACKET = Path.home() / 'Dynamis/Layer1-Foundation/vectrix/target/NNJava-Step31/NNJava-Step31-review.zip'
TRACE = ('answers', 'positions', 'margins', 'tokenization')
ORDER = ('teaching', 'clear1', 'clear1_rev', 'clear2', 'clear2_rev', 'no_list')

def sha(data):
    return hashlib.sha256(data).hexdigest()

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

def parse(buf):
    return [json.loads(line) for line in buf.splitlines() if line]

def compact(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(',', ':'))

def digest(rows, name):
    clean = [{k: v for k, v in row.items() if name != 'answers' or k != 'elapsed_ns'} for row in rows]
    return sha(('\n'.join(map(compact, clean)) + '\n').encode())

def key(r):
    return (r['arm'], r['order'], r['step'], r['id'])

def csv_write(name, rows):
    with (HERE / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def build_ref(packet):
    with zipfile.ZipFile(packet) as z:
        manifest = {name: h for h, name in (l.split('  ', 1) for l in z.read('SHA256SUMS').decode().splitlines())}
        def read(name):
            data = z.read(name)
            assert sha(data) == manifest[name], name
            return data
        records = {name: parse(read('runs/bell-cold/' + name + '.jsonl')) for name in TRACE}
        items = parse(read('score/results-bell/items.jsonl'))
        labels = [dict(arm=r['arm'], order=r['order'], step=r['step'], id=r['id'], case_id=r['case_id'],
                       template=r['template'], side=r['side'], asserted=r['asserted'], gold=r['gold'],
                       correct=r['correct'], strict_correct=r['strict_correct'])
                  for r in items if r['template'] != 'retention']
        all_answers = {key(r):r for r in records['answers']}
        assert all(all_answers[key(r)]['generated'] == r['generated'] and all_answers[key(r)]['emitted_ids'] == r['emitted_ids']
                   for r in items)
        pin = json.loads(read('cold/pinned-runtime.json'))
        evalsrc = parse(read('data/bell/eval.jsonl'))
        questions = {r['id']: dict(template=r['template'], side=r['side'], question=r['question']) for r in evalsrc
                     if r['template'] != 'retention'}
        for t in ORDER:
            assert questions['bell-a-' + t]['question'] == questions['bell-b-' + t]['question']
        rpt = dict(step31_archive_sha256=sha(packet.read_bytes()), step31_commit='57cd6b017894566d975b42dae35f571e2da04cbf',
                   expected={name: dict(rows=len(rows), sha256=digest(rows, name)) for name, rows in records.items()},
                   source_sections={name:manifest[name] for name in manifest if name in
                                    {*('runs/bell-cold/' + t + '.jsonl' for t in TRACE), 'score/results-bell/items.jsonl',
                                     'data/bell/eval.jsonl','cold/pinned-runtime.json'}},
                   physical_work=json.loads(read('runs/bell-cold/work.json')), source_assignment_labels=labels,
                   questions=questions, archived_process=json.loads(read('runs/bell-cold/process.json'))['pid'])
        used = {v for r in records['answers'] for v in r['emitted_ids']}
        for r in records['tokenization']:
            for col in ('prefix_ids','correct_ids','alternative_ids'):
                used.update(r[col])
        with tempfile.TemporaryDirectory(prefix='step32-token-labels-') as tmp:
            path = Path(tmp) / 'token_ids'
            path.write_text('\n'.join(map(str, sorted(used))))
            cp = os.pathsep.join(pin['jars'])
            java = Path(pin['java'])
            subprocess.run([java.with_name('javac'), '--release', '25', '-cp', cp, '-d', tmp, HERE/'TokenLabels.java'], check=True)
            output = subprocess.check_output([java, '-cp', os.pathsep.join([tmp,cp]),'TokenLabels', pin['fixed_model'],path], text=True)
            rpt['token_labels'] = {k: base64.b64decode(v).decode() for k,v in (line.split('\t') for line in output.splitlines())}
        write_json(HERE/'step31-reference.json', rpt)

def difference(a,b):
    for i, (x,y) in enumerate(zip(a,b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))

def actual_text_fields(text, asserted):
    # Retain literal answers outside the two-object vocabulary. Separate quoted text
    # from the strict, blinded Step 31 worker/object verdict.
    if text.startswith('Assigned to: ') and '\nTaking' in text:
        first, second = text.split('\n',1)
        return first.removeprefix('Assigned to: ').strip(), second.split(':',1)[1].strip()
    if text.startswith('I cannot verify'):
        return '', ''
    if text == 'Vera - crapper':
        return 'Vera', 'crapper'
    return tuple(s or '' for s in asserted)

def evaluate(native):
    ref=json.loads((HERE/'step31-reference.json').read_text())
    source={name:parse((native/(name+'.jsonl')).read_bytes()) for name in TRACE}
    metrics={}
    for name, rows in source.items():
        metrics[name] = {'rows':len(rows), 'sha256':digest(rows,name)}
        assert metrics[name] == ref['expected'][name], f'Step 31 {name} differs ({metrics[name]})'
    assert ref['physical_work'] == json.loads((native/'work.json').read_text())
    comp=json.loads((native/'complete.json').read_text())
    assert comp['pid'] != ref['archived_process'] and comp['physical_work']['optimizer_steps'] == 0
    scores={key(r):r for r in ref['source_assignment_labels']}
    tokens={r['id']:r for r in source['tokenization']}
    free={key(r):r for r in source['answers']}
    margins={key(r):r for r in source['margins']}
    token_label=ref['token_labels']
    def token_at(ids, i):
        return ids[i] if i is not None and i < len(ids) else ''
    def label_at(ids, i):
        return token_label.get(str(token_at(ids,i)), '')
    rows=[]
    for k, r in free.items():
        if k not in scores:
            continue
        s=scores[k]; t=tokens[r['id']]
        ids=r['emitted_ids']; pre=t['prefix_ids']; end=128009
        own=list(pre)+t['correct_ids']+[end]
        hits=ids[:len(pre)] == pre
        di=difference(ids,own)
        raw_worker, raw_object=actual_text_fields(r['generated'], s['asserted'])
        d=dict(arm=r['arm'], order=r['order'], step=r['step'], template=s['template'], side=s['side'],
               case_id=s['case_id'], gold_worker=s['gold'][0], gold_object=s['gold'][1], generated=r['generated'],
               worker_as_given=raw_worker, object_as_given=raw_object, scored_worker=s['asserted'][0] or '',
               scored_object=s['asserted'][1] or '', assignment_correct=s['correct'], stop=r['stop'],
               input_tokens=r['prompt_tokens'], emitted_token_ids=' '.join(map(str,ids)),
               natural_Ada_takes_the=hits, measurement_at_supplied_opening=('source-positive-control' if r['arm']=='teacher' else
                    'also reached by free generation' if hits else 'forced-prefix only'),
               first_object_choice_id=token_at(ids,len(pre)) if hits else '', free_first_object_piece=label_at(ids,len(pre)) if hits else '',
               divergence_from_literal_correct_response_zero_based=di, actual_piece_at_literal_divergence=label_at(ids,di),
               expected_piece_at_literal_divergence=label_at(own,di))
        if k in margins:
            m=margins[k]
            d['correct_full_log_probability']=m['full_correct']; d['rival_full_log_probability']=m['full_alternative']
        else:
            d['correct_full_log_probability']='';d['rival_full_log_probability']=''
        rows.append(d)
    rows.sort(key=lambda r: (ORDER.index(r['template']),r['arm'],r['order'],r['step'],r['side']))
    csv_write('cold-answers.csv',rows)
    pairs=[]
    for a, b in zip(rows[::2],rows[1::2]):
        k=tuple(a[f] for f in ('template','arm','order','step'))
        assert k == tuple(b[f] for f in ('template','arm','order','step')) and (a['side'],b['side'])==('a','b')
        ids_a=list(map(int,a['emitted_token_ids'].split())); ids_b=list(map(int,b['emitted_token_ids'].split()))
        first=difference(ids_a,ids_b)
        pairs.append(dict(template=k[0],arm=k[1],order=k[2],step=k[3],source_present=(k[1]=='teacher'),
                          identical_free_responses=(first is None),first_differing_free_token_zero_based=first,
                          a_token=token_at(ids_a,first),a_piece=label_at(ids_a,first),b_token=token_at(ids_b,first),b_piece=label_at(ids_b,first),
                          a_natural_opening=a['natural_Ada_takes_the'],b_natural_opening=b['natural_Ada_takes_the'],
                          a_generated=a['generated'],b_generated=b['generated'],a_stop=a['stop'],b_stop=b['stop'],
                          both_assignments_correct=a['assignment_correct'] and b['assignment_correct']))
    csv_write('first-divergence.csv',pairs)
    subset=lambda arm: [r for r in pairs if r['arm']==arm]
    summary=dict(prior_archive_sha256=ref['step31_archive_sha256'],matching=metrics,comparison='Every decoded text, token ID, stop, prompt length, full vocabulary position hash (base and adapted), fork hashes, token log probability/whole-object score, and work count. Only elapsed_ns is omitted from generation equality.',
                 free_responses=len(free),free_assignment_responses=len(rows),positions=len(source['positions']),free_assignment_pairs=len(pairs),
                 full_vocab_logits_matched=2*len(source['positions']),forced_complete_path_scores=2*len(source['margins']),
                 source_correct_replies=sum(r['assignment_correct'] for r in rows if r['arm']=='teacher'),
                 source_correct_pairs=sum(r['both_assignments_correct'] for r in subset('teacher')),
                 closed_book_correct_pairs=sum(r['both_assignments_correct'] for r in pairs if not r['source_present']),
                 shared_free_response_by_arm={arm:sum(r['identical_free_responses'] for r in subset(arm)) for arm in ('parent','kl','preference','teacher')},
                 natural_opening_by_arm={arm:sum(r['natural_Ada_takes_the'] for r in rows if r['arm']==arm) for arm in ('parent','kl','preference','teacher')},
                 actual_run_seconds=comp['elapsed_seconds'],run_pid=comp['pid'],prior_pid=ref['archived_process'])
    write_json(HERE/'comparison.json',summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['freeze-reference','check'])
    p.add_argument('--packet', type=Path, default=PACKET)
    p.add_argument('--native', type=Path, default=HERE/'native')
    a=p.parse_args()
    if a.action=='freeze-reference':
        build_ref(a.packet)
    else:
        evaluate(a.native)

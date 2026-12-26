"""Count supervision on factual words and offsets within qualifying source trajectories.

Read one explicitly named, completed training phase and only the keys for that phase.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def score(directory, keys, source):
    labels = {r['id']:r for r in rows(keys)}
    source_positions = defaultdict(list)
    for row in rows(source / 'positions.jsonl'):
        source_positions[row['id']].append(row)
    paths = defaultdict(list)
    for row in rows(directory / 'positions.jsonl'):
        paths[(row['id'], row['epoch'], row['rollout'])].append(row)
    counts = defaultdict(lambda: defaultdict(int))
    target_hit = defaultdict(lambda: defaultdict(int))
    for (identifier, epoch, rollout), sequence in paths.items():
        label=labels[identifier]
        ref=source_positions[identifier]
        assert ref
        joined = ''
        slices = []
        for p in sequence:
            start = len(joined)
            joined += p['piece']
            slices.append((start,len(joined)))
        fields=[]
        for f in label['fields']:
            for choice in f['choices']:
                exp = r'(?<![\w-])'+re.escape(choice)+r'(?![\w-])'
                for m in re.finditer(exp, joined, re.IGNORECASE):
                    category=f['role']+('/expected' if choice.casefold()==f['answer'].casefold() else '/alternative')
                    fields.append((m.start(),m.end(),category))
        prefix = True
        for i, (p,(left,right)) in enumerate(zip(sequence,slices)):
            chosen = sorted({cat for a,b,cat in fields if left < b and a < right})
            category = 'end-of-generation' if p['eog'] else '+'.join(chosen) if chosen else 'other'
            c = counts[identifier][category]
            if isinstance(c,int):
                c = {'emitted_positions':0, 'loss_terms':0, 'zero_weight_positions':0}
                counts[identifier][category]=c
            c['emitted_positions']+=1
            c['loss_terms']+=p['loss_weight']
            c['zero_weight_positions']+=int(p['loss_weight']==0)
            if prefix and i<len(ref):
                t=target_hit[identifier][i]
                if isinstance(t,int):
                    t={'source_piece':ref[i]['piece'],'source_eog':ref[i]['eog'],
                       'distributions_on_source_prefix':0,'loss_on_source_prefix':0,'emitted_source_token':0}
                    target_hit[identifier][i]=t
                t['distributions_on_source_prefix']+=1
                t['loss_on_source_prefix']+=p['loss_weight']
                t['emitted_source_token']+=int(p['token']==ref[i]['token'])
                prefix = p['token']==ref[i]['token']
    return dict(phase=directory.name,lexical_categories=counts,source_prefix=target_hit,
                method='Unicode-insensitive word/phrase overlap with independent development field vocabularies on each generated history. Lexical counts do not require a valid statement. Source-prefix counts require identical preceding token IDs; they separate what was predicted from where KL loss was paid.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for f in ('train','keys','source','out'):
        p.add_argument('--'+f,required=True,type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(score(args.train,args.keys,args.source),indent=2)+'\n')

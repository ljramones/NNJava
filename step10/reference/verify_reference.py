"""Verify the Step 10 reference capture against the frozen token and checkpoint identity."""
from array import array
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

POSITIONS = (0, 63, 64, 511, 4095, 4096, 4159, 4160, 4223)
VOCAB = 128256
CHECKPOINT = '667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29'
IDS_SHA = '739dd274ff9db7dd02db5f1133f29488846ac3ec1c967ea1c539279b84abab19'


def require(test, why):
    if not test:
        raise ValueError(why)


def digest(path):
    with path.open('rb') as data:
        result = hashlib.sha256()
        while block := data.read(1024 * 1024):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('tokens', type=Path)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--log', type=Path, required=True)
    args = parser.parse_args()
    src = json.loads(args.source.read_text())
    require(src['checkpoint_sha256'] == CHECKPOINT, 'checkpoint identity mismatch')
    require(digest(args.tokens) == src['tokens.csv_sha256'] == IDS_SHA, 'frozen IDs changed')
    require(digest(args.capture / 'tokens.csv') == IDS_SHA, 'decoded IDs do not match the frozen input')
    log = args.log.read_text()
    require('offloaded 33/33 layers to GPU' in log and 'Apple M4 Max' in log, 'expected full Metal offload')
    require('reference-complete positions=9 vocab=128256 prefill=4096 advancing=128' in log, 'reference incomplete')
    with args.tokens.open() as f:
        tokens = list(csv.DictReader(f))
    require(len(tokens) == 4224 and int(tokens[0]['input_token']) == 128000, 'missing token or BOS')
    require(all(int(r['position']) == i and 0 <= int(r['input_token']) < VOCAB for i,r in enumerate(tokens)),
            'invalid teacher-forced row')
    with (args.capture / 'logits.csv').open() as f:
        outputs = list(csv.DictReader(f))
    require([int(row['position']) for row in outputs] == list(POSITIONS), 'selected positions mismatch')
    digests = {}
    for row in outputs:
        pos = int(row['position'])
        require(row['input_token'] == tokens[pos]['input_token'] and int(row['vocab']) == VOCAB,
                'source token or vocabulary mismatch')
        require(row['file'] == f'logits-{pos}.f32', 'incorrect row name')
        data = (args.capture / row['file']).read_bytes()
        require(len(data) == 4 * VOCAB, 'full logit row missing')
        logits = array('f')
        logits.frombytes(data)
        if sys.byteorder != 'little':
            logits.byteswap()
        require(len(logits) == VOCAB and all(map(math.isfinite, logits)), 'nonfinite or truncated row')
        top = max(range(VOCAB), key=logits.__getitem__)
        require(top == int(row['top1_id']) and math.isclose(logits[top], float(row['top1_logit']), rel_tol=1e-8), 'top logit mismatch')
        digests[row['file']] = hashlib.sha256(data).hexdigest()
    receipt = dict(checkpoint_sha256=CHECKPOINT, tokens_sha256=IDS_SHA, build=src['llama_cpp_revision'],
                   positions=list(POSITIONS), vocab=VOCAB, kv_k='F16', kv_v='F16', full_gpu_layers=33,
                   logits_sha256=digests, reference_log_sha256=digest(args.log), finite_values=len(POSITIONS)*VOCAB)
    (args.capture/'reference-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(f'Validated {len(outputs)} full binary32 rows, {len(outputs)*VOCAB:,} finite logits and {len(tokens):,} inputs.')


if __name__ == '__main__':
    main()

# NNJava Step 36 packet

Start with `handoff/report.md`. The test compares the Step 35 reader with the same reader given one additional system instruction. The source is fetched from the identical exact-ID store. Questions, full returned tokens, output text, natural stops and measured per-call latency are in `runs/initial/answers.jsonl` and `runs/reopened/answers.jsonl`. Each call was observed once, with an empty KV cache. The eight reserved learning pairs were outside this experiment. An unchanged base branch and the separate local research commit retain the experiment history.

The pre-run rendering and CPU tokenization of every case in both arms is in `control/prompt-catalog.jsonl`. Prior Step 35 token sequences, stops and grades are in `data/anchors.jsonl`. Source records, questions, a separate answer key and provenance are in `data`. The appendix in `score` includes the rubric, anonymous scoring cards, frozen classifications and retrospective join to the gold key.

The ZIP contains every scored reply and an SHA-256 manifest. After extracting it, run the following with Python 3.11 or newer to verify the archive and recompute the decision locally.

```
python3 -B handoff/verify.py /path/to/NNJava-Step36-review.zip
```

Offline verification uses the originally frozen human semantic labels. It does not require an M4, the GGUF weights or Java. Native execution uses the pins and harness under `native` and `control`. The separate incremental Git bundle applies to NNJava commit `15c2e4aa4c97d0b5097d1515846c35cea29fccc0`.

# NNJava Step 34 review

Open `handoff/report.md` in the ZIP, or the separate `report.md` alongside the ZIP. The scores for each document and order are in `score/development/comparisons.csv`. The answer text, emitted tokens and stops are in `runs/*-cold/answers.jsonl`. Per-token digests, prompts and head identities allow direct comparisons across arms. `score/development` contains the blinded extractions, any adjudications and the key-joined scores. `fit/analysis` contains the matched work counts, teaching targets and timings. `control` contains the preregistration, freeze, environment pins, exit statuses and hardware gate. The separate incremental Git bundle applies to NNJava base `e4c697aeb1301330cffc52b45db8a3c06b242a16`.

Extract the packet and run the following with Python 3.11 or newer. The verifier re-scores the recorded replies using the frozen blind labels, checks the cold ledgers and training receipts, and independently recomputes the release decision. It uses a temporary directory and can run without a GPU.

```
python3 -B handoff/verify.py /path/to/NNJava-Step34-review.zip
```

The complete source and compiled scoring workers are in the packet. Native model execution on the original machine additionally uses the pinned checkpoint, Java libraries and historical support classes recorded in the harness pins. Post-fit source, ordinary teacher and paired teacher evaluations serve as diagnostic controls. All students consume ordinary single-ID prompts. Locally, `checkpoints/index.json` maps the logical adapter names to hash-addressed files in `checkpoints/objects`. Their digests are also in `audit/checkpoints.json` in the review packet.

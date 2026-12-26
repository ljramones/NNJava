# NNJava Step 27 research packet

The public NNJava package runs the pinned Llama 3.1 8B Instruct Q4_K_M on Metal. This study adds a research-only, FP32 rank-eight adapter to the final vocabulary projection. The JVM reads the last normalized hidden vector before each forward through the unmodified vocabulary head. Only the adapter receives gradients. The controller keeps the document in the frozen teacher context and applies forward KL at every training position. A saved adapter contains only the two trained matrices and a header. Re-evaluation uses a new JVM, new NNJava sessions, the question and the case ID.

## Recompute the development results

Use Python 3.10+ from the extracted review ZIP. The first check verifies all original files. Write verification outputs elsewhere.

```sh
python3 -B audit/verify_packet.py .
python3 -B data/dev/check.py gate runs/dev-parent/answers.jsonl runs/dev-source/answers.jsonl /tmp/step27-development.json
python3 -B data/dev/check.py canary runs/dev-parent/answers.jsonl runs/dev-source/answers.jsonl /tmp/step27-canary.json
python3 -B score/analyze_canary.py . /tmp/step27-two-position-diagnosis.json
```

The adapter ZIP is separate so the review is small. Extract it into a clean copy of the reviewed tree after checking the review manifest. After extracting those weights, run `python3 -B score/full_answer_check.py . /tmp/step27-four-position-diagnosis.json` to reproduce the follow-up and verify both saved adapters. All adapter hashes are in `adapter-hashes.json`. The training ledgers include full-vocabulary hashes, emitted tokens, prefix positions, KL and Jensen–Shannon divergence, and source/student forward counts. The initial feature and distribution captures allow independent numerical verification. The exact GGUF and dependency hashes are in `model/runtime.json` and `audit/origin.json`. The 4.92 GB parent and the installed JDK/GPU binaries are external dependencies. The controller and runner record each command, its inputs and the benchmark lock. Development experiments ran one hardware job at a time.

The reserved test documents, questions, retention items and their checksums remain archived for a future comparison. Reading the already supplied data locally is sufficient to reproduce fixture construction and the development scores. None of the reserved queries was sent to the model in this trial. The scorer and runnable harness live on local NNJava branch `research/step27-distillation` under `tools/research/closed-book-distillation/`. The bundled Git change applies on top of `36f862e66aee639fcea5417ebfe5ab993921e441`.

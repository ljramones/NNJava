# Step 28 research packet

The local NNJava research branch is `research/step28-learning-rule`. The study starts from Step 27 commit `b1cc208937c5c7999cd217d97c8ae835865cda3f`. All measured phases used the same 40-core M4 Max, the pinned Llama 3.1 8B Instruct Q4_K_M checkpoint, the NNJava Metal runtime and a rank-eight FP32 adapter on the vocabulary head. The checkpoint and packaged jar hashes are recorded in `model/pinned-runtime.json` and `model/runtime.json`. The parent, teacher and students use greedy full-vocabulary generation. Only the two adapter factors receive updates.

## Reproduce the review

Use Python 3.10 or newer. Extract the review into a new directory and verify its manifest before writing any other files into it. In that directory run

```sh
python3 -B audit/verify_packet.py .
python3 -B data/grade.py selftest
python3 -B model/audit_runs.py --runs runs --out /tmp/step28-native-check.json
python3 -B audit/costs.py . /tmp/step28-cost-check.json
```

The separate adapter archive stores identical checkpoint bytes once. With both ZIPs available, running the following command in a disposable copy of the extracted review verifies the archive and restores the original filenames for native checkpoint replay.

```sh
python3 -B audit/restore_adapters.py . /path/to/NNJava-Step28-adapters.zip
python3 -B model/finish_audit.py --root . --out /tmp/step28-coverage-check
```

Each completed phase has its actual input tokens or serialized prompts in `jobs.tsv`, decoded text, emitted IDs, per-position logits hashes, loss weights, process command, memory readings and wall time. The `control/queue/` receipts and `audit/costs.json` capture job order, exit status and non-overlap. In `data/selected/`, both the chosen examples and the full eligibility ledger are retained. The blinded factual extraction is reproducible deterministically from the emitted text and the fixed role vocabularies. Generation stop, word choice and complete fact-swapped pairs are separately reported. Restoring the native environment additionally requires the original model, GPU runtime and JDK listed in the runtime manifest.

The protocol, implementation, operating point and candidate rule definitions are under `policy/`. Results from a phase exist only if it actually ran. Raw numerical and text evidence for the qualification is under `runs/`, and all three checkpoint hashes for each fit are in `checkpoints.json`. The original Step 25 independent repair confirmation and Step 27 distillation evaluation are outside this experiment.

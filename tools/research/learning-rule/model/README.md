# Step 28 model harness

The Step 27 rank-eight vocabulary adapter and the packaged Llama 3.1 8B Instruct Q4_K_M kernel path are used unchanged. The two FP32 factors contain 1,058,816 scalars. A full student or teacher evaluation returns 128,256 logits. For the student adapter, the harness reads 4,096 final normalized FP16 components from the GPU scratch before any subsequent context uses that scratch. Base NNJava inference runs on Metal. All adapter updates run in Java on the host, using the full forward KL from teacher to adapted student at temperature one. Adam uses 0.9/0.999 and epsilon 1e-8. All independent starts use Java seed 27001, Gaussian A and zero B.

## Usage

`prepare.py` verifies the GGUF and each jar at the locations given in `pinned-runtime.json`, compiles with the pinned JDK, and runs the full-KL and central-difference checks on the CPU. Input records have distinct `id`, opaque `case_id`, `question`, and `format` fields. Source and training jobs require a `source` passage. Only the source side of the job receives it. The model receives the textual document identifier and source-free question at closed-book evaluation. The `jobs.tsv` ledger contains the exact serialized prompts. The hardware phase driver requires the inherited benchmark lock file descriptor.

```sh
python3 -B model/prepare.py
python3 -B model/phase.py --input NEW.jsonl --out EMPTY_DIRECTORY --mode student
python3 -B model/phase.py --input NEW.jsonl --out EMPTY_DIRECTORY --mode source
python3 -B model/phase.py --input NEW.jsonl --out EMPTY_DIRECTORY --mode train --arm parent --epochs 24 --short-quota 8 --long-quota 16 --cap 32 --lr 0.02
python3 -B model/phase.py --input QUESTIONS.jsonl --out EMPTY_DIRECTORY --mode student --load TRAINED/adapter.bin
python3 -B model/audit_runs.py --runs runs --out /tmp/step28-verification.json
```

## Fixed-work diagnostic

Both `diag-full` and `diag-early` evaluate the same complete teacher-emitted development trajectory, including the end token. Each executes every teacher and student forward and saves the base and source full-vector fingerprints at each shared prefix. Full uses each position's forward KL once. With a response length of n, early cyclically repeats the first ceil(n/2) positions' loss functions until it has exactly n terms. A loss multiplier of two induces two actual gradient accumulations; the mean is divided by n before Adam. Both arms use one update per complete trajectory from the same initialization. The supplied quota must be the independently observed EOG-inclusive teacher response length. A per-record integer `quota` overrides the format quota. The run fails if termination and quota do not coincide. Both controls evaluate all later positions, including those assigned zero loss by early. The student may predict different tokens when the two trained adapters are evaluated on the common trajectory. Token emission always uses the same frozen teacher in this diagnostic.

## Live learning rules

The distinct live training contest emits the adapted student's greedy token at each step and applies the same token to the source context. Parent gives each response position weight one. Later transfers up to floor(n/4) loss terms within a record at fixed n positions and term count. At a disagreement in a rollout, it uses the earliest unused preceding agreement as a donor. The donor receives zero loss and the disagreement receives two terms. Positions with a termination token as either top choice cannot donate or receive weight. The donor list clears on each fresh rollout. This rule uses only the two models' top tokens and known stopping tokens. Every position has an independent recorded `loss_weight`. Clearing contexts and restarting the same prompt after EOG fills fixed loss quotas. Quota equality pins the number of distributions consumed. Prefill work can vary with the number of restarts and is charged in the timing and work ledgers.

All training phases save `start.bin`, `midpoint.bin` and `adapter.bin`. The midpoint follows half the scheduled updates. Independent starts use identical factors, batch order, quantized base model and optimizer settings. If a trial's second stage resumes a first-stage adapter with `--load`, the weights are restored and the Adam moments and update age start at zero. Input snapshot hashes are retained. Intermediate snapshots for evaluation are loaded by a fresh read-only process. The Java `--probe-after` option additionally evaluates the final weights in fresh sessions in the fitting JVM. Counters for those extra evaluations are kept in the separate in-process ledgers.

## Independent checks

The Python checker reconstructs each policy's loss multiplicities, charges both model work ledgers, and checks exact tokens and reuse of full base/source distribution hashes on identical prompt histories. For the matched diagnostic it enforces identical trajectories, start weights, prompt exposure and forward/decode/gradient budgets. A saved adapter is a 20-byte big-endian header, then the FP32 A/B factors, with the stage-local completed-update count. Snapshots contain the factors only and carry full SHA-256 digests in each phase record.

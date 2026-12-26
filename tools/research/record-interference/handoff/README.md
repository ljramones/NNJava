# NNJava Step 29

This study replays the observed update in the Step 28 bell-foundry assignment and compares two ways of teaching a frozen Llama 3.1 8B Q4_K_M model with an output-head adapter. The initial NNJava repository revision was `0112155ef64597916083e05811318d1f259a1099`. The checkpoint, Java runtime and six jar paths and hashes are in `group/pinned-runtime.json`.

## Read or audit the results

Open `handoff/report.md` for the decision, `replay/report.md` for the logit and probability tables, and `data/decision-protocol.md` for the rules frozen before training. Each `runs/*-cold/answers.jsonl` entry supplies the generated text and emitted token IDs. The corresponding `data/results/*/items.jsonl` records the gold, extracted fields, arm, order, checkpoint and first error. The original tagged comparison is separate from the four new document pairs.

The web review ZIP contains the scorer, per-case responses, blinded field extraction, hidden-state probes, tables and hash index. Adapter files are kept locally by digest in `checkpoints/objects/`. Paths and digests are listed in `files.json`. The review includes the individual training terms and cold token ledgers. The separate local-evidence ZIP contains the full fork logits. The Git bundle is incremental against the Step 28 revision.

Run the following from an extracted review to repeat the CPU checks. Supply the original path to the ZIP. The optional second argument adds the raw full-vocabulary logits at the original fork.

```sh
python3 -B audit/review_packet.py /path/to/NNJava-Step29-review.zip
python3 -B audit/review_packet.py /path/to/NNJava-Step29-review.zip --local-evidence /path/to/NNJava-Step29-local-evidence.zip
```

## Repeat on the M4 Max

Use an empty working copy of this study and the pinned model, jars and JDK. Put the paths for those verified binaries into the runtime specifications when moving machines. Keep an archived result separate from a new run. The two scripts below compile the Java replay and the grouping and cold-evaluation harness and check the dependency digests.

```sh
python3 -B replay/prepare.py
python3 -B group/phase.py prepare
(cd data && shasum -a 256 -c SHA256SUMS)
python3 -B data/test_score.py
mkdir -p control/queue
touch control/replay-ready control/group-ready control/fixture-ready control/score-ready
```

Start the hardware worker once from the study directory, using the DynamisGPU `scripts/with-benchmark-lock.py` installed on this laptop. Start `python3 -B control/manage.py` in a second shell in the same directory. The manager releases one native job at a time and records when the fixed-trajectory snapshots have all been frozen. It can schedule ordinary student rollouts only after the fixed-trajectory scores have been written.

```sh
/usr/bin/caffeinate -i python3 /path/to/DynamisGPU/scripts/with-benchmark-lock.py -- python3 -B control/jobs.py
```

After the worker exits, run `python3 -B data/representation.py fixed`, and repeat with `live` if that comparison ran. The geometry is calculated only when its frozen condition is met. `group/verify.py --runs runs --out audit/grouping-audit.json --verify-weights` verifies per-step exposure, teacher trajectories, independent restarts and local adapter bytes. `audit/measurement_tables.py` summarizes measured work and generated-answer outcomes. Factual and retention scoring uses complete independently generated answers.

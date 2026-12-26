# Step 26 research packet

The experiment is based on NNJava commit `470b5f19ee3d45f5c1285a007e9b5049182b4b5b`. It compares one frozen Llama 3.1 8B Instruct Q4_K_M GGUF under distinct information conditions using NNJava’s packaged Metal API. A separate LoopFormer development calibration uses the saved Step 25 research setup. The independent Step 25 confirmation set is outside this packet.

## Check the evidence

From the extracted ZIP, use Python 3.10 or newer. The manifest verifier requires the original extracted contents, so run it before creating new files in that directory.

```sh
python3 -B audit/verify_packet.py .
python3 -B audit/check_jsd.py model/results/devswitch /tmp/step26-jsd-check.json
python3 -B audit/independent/verify_run.py . --phases smoke dev keydev devswitch devrandom fresh keyfresh --out /tmp/step26-independent-check.json
python3 -B data/rubric.py --self-test
```

The packet includes the prompts, tokenizer IDs, separate gold evaluator, frozen threshold and random rate, Java source, position and answer ledgers, phase commands, paired comparisons, source evidence, model and runtime hashes, and a binary sample of both full-vocabulary logit vectors for the numerical audit. All device jobs used the same advisory lock. The standard scoring program is `score/analysis.py`. It reads the committed observations, writes the analyses and reports the decision after scoring both splits. `audit/independent/verify_run.py` provides a separate implementation. Gold labels are joined only after grading generated text. Different output lengths, EOG decisions, and both context evaluations are included in position-level accounting.

The native model replay expects the local runtime listed in `model/runtime.json` and the prior checkout’s cached model; the 4.92 GB GGUF is identified by SHA-256. `model/prepare.py` verifies the dependencies and compiles the Java harness. The exact native jobs and order appear in `control/queue/*.done.json`. Consult `score/protocol.json` for the development-to-confirmation release rule and `model/protocol.md` for the fixed model settings. The fresh key arm is run in its own JVM. No teacher-assisted training run is included.

The prior policy’s fixed vectors and both new family folds are in `repair/`. Its new, frozen predictions and selection decisions can be inspected alongside the arm-blind parsing audit. The review packet includes the minimal Step 25 development records required to replay its boundary calculation. The original M4 model rerun still requires the local checkpoint. No network access, checkpoint download, or re-training is required to verify the teacher pilot scores.

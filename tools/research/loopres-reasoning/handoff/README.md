# NNJava Step 37 review

The decision and measurements are in `handoff/report.md`. The experiment starts at NNJava commit `129232a7cd3ef9ea6ba8ca6c5acbbd7d8022d137`. The M4 controller retained a single benchmark lock across qualification, development and the held-out panel. The released checkpoints, the neutral problem families, the scoring rules, and the development-only deadline rule were frozen before held-out inference.

## Reading the evidence

- Read the commission and protocol in `control/`. The two stage plans record hashes of all frozen inputs and the exact commands that ran.
- `models/` contains pinned source and weight provenance, the inference adapter, and the numerical qualification code. The model weights are downloadable separately.
- `data/` contains clean task prompts, deterministic generation, separately stored answer keys and their independent validation. The generators and validators use no checkpoint.
- `runs/` contains hardware qualification, calibration and the raw generation ledger. Each row of `test.jsonl` is a single arm on one question. It includes original and rendered prompts, token IDs, full draft, attempted review, synchronization times and the answer selected before scoring.
- `score/` contains the frozen arm-blind parser. Outputs score whole counterfactual pairs. Family-specific and total improvements compare the two checkpoints on the same pairs.
- `audit/` provides an independent check on timing, eligibility and scoring. `control/hardware-complete.json` and the stage receipts record lock and completion.
- `handoff/revision.json` in the review ZIP identifies the local research branch, base, commit and separately supplied incremental Git bundle.

From the extracted study directory, run `python3 -B handoff/verify.py /path/to/NNJava-Step37-review.zip` to check every file against the archive manifest and check the stage freezes. Scoring and audit scripts need only the recorded data and the Python standard library. The study branch contains the same frozen inputs and output evidence. The full PyTorch checkpoint files and Python environment live outside Git and the ZIP.

Run `python3 -B handoff/reproduce.py` from the extracted packet with Python 3.11 or newer to regrade the generations, recompute timing, check the routing decision independently, and compare the derived files byte for byte.

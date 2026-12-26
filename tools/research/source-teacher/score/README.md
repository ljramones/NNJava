# Reproducing the teaching and switching analysis

The scripts use the Python standard library. The evaluator's frozen rubric is in `../data/rubric.py`. The relative model and data directories must be extracted alongside this directory.

From the packet root run:

```sh
python3 -B score/selftest.py
python3 -B score/calibrate.py tau
python3 -B score/calibrate.py rate
python3 -B score/analysis.py both
```

Calibration reads only development positions and their completion counts. It verifies any existing freeze against the reconstructed values. The threshold splits the distribution of full-vocabulary Jensen–Shannon divergences on student-emitted prefixes; the teacher-use rate is then measured on the actual mixed trajectory, whose prefixes can differ. The random seeds are fixed independently of the calibration. Every scored token, EOS included, counts once.

Read `{dev,fresh}-analysis.json` for per-arm quality, complete fact-swapped pairs and compute, `*-document-transitions.jsonl` for changes relative to the student and primary random baseline, and `*-examples.json` for generated answers evaluated blind before joining their gold values. The primary contrast uses paired document effects. Random seeds and multiple questions per document are repeated observations. The repeat-size estimates in `decision.json` are planning approximations.

The “teacher” column identifies which distribution chose the emitted token. Every synchronized mixed step evaluated both distributions regardless of the selector. A first-position-only dual-context control was specified separately from the primary decision. `*-first-position.jsonl` relates the initial decision to the separate source-only and student-only complete answers; individual later positions do not carry a gold next-token label.

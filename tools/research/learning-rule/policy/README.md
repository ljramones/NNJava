# Paired repair-policy controller

All policy selection runs externally in Python. NNJava supplies the frozen source distributions, adapter gradients, and closed-book predictions. The two candidate rules and their safety checks appear in `protocol.md`. The trial limits, calibrated horizons and source digests were fixed in `operating-point.json` before any performance assessment of the candidates.

The independent equal-work check may be run on the archived development-only outputs. It verifies every shared prefix and both full-vocabulary hashes, all allocated terms, the identical initial adapter and the forward calls per branch.

```sh
python3 -B policy/test.py
python3 -B policy/qualification_audit.py . /tmp/step28-diagnostic.json --fit-only
```

When the frozen cold qualification predictions are present, omit `--fit-only` to compare paired semantic scores, source-first divergent tokens, first incorrect factual field, and termination.

The GPU controller uses the central host queue. A passed qualification, active shared lock worker and unchanged code digests are prerequisites for `python3 -B policy/controller.py search`. A successor selection must be frozen in its own local commit before `python3 -B policy/controller.py contest`. The release file supplies the actual commit and the selection-file SHA-256. The fixed learner, the successor and fixed search use fresh JVMs. All final test inferences start only after all three contenders' training and support choices are frozen. Read-only test costs are reported separately. Selection of the parent closes the search. An absent `selection.json` or `fresh-results.json` means the corresponding stage has no result.

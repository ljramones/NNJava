# Step 30 scoring and offline review

The measurement records every generated token, including the natural EOG or the 32-token cap. `criteria.md` states the preregistered outcomes. The strict parser `grade.py` is reproduced byte for byte from Step 29; `SHA256SUMS` pins its bytes with the blinding method, tests and criteria before hardware evaluation.

From the experiment root run:

```sh
(cd score && shasum -a 256 -c SHA256SUMS)
python3 -B score/test_blind.py
python3 -B score/analyze.py
python3 -B score/order_effect.py
python3 -B score/readout.py
```

`blind.py` removes metadata from each distinct answer and replaces any echoed opaque case ID before semantic annotation. It sorts the two candidate vocabularies alphabetically. A content hash assigns the anonymous review key. Separate blinded reading of each unique reply identifies explicit positive assignments; the parser computes the original Step 29 factual outcome in parallel. `annotations-freeze.json` checks that the adjudicated semantic labels, input cards and strict extraction agree with their recorded pre-join hashes. `analyze.py` rebuilds the raw measurement matrix. It checks that replacing an echoed ID did not change strict extraction in any case. `readout.py` reproduces the human-readable tables.

`results/items.jsonl` contains both metrics, actual generations, expected answers, stop reasons and roles of failed assertions. `results/pairs.jsonl` gives the two siblings together. `results/transitions.jsonl` identifies exact documents gained and lost versus original wording, candidate ordering, and the parent. `results/cells.csv` includes the counts for all six templates, the parent, four saved training schedules, and the separate source teacher. `results/decision.json` lists every pair with matched advantages and primary robustness.


`results/order-effects.jsonl` pairs each individual response across the verified list reversal. It distinguishes the same named choice surviving either option order, a changed choice in the same position, and an unresolved comparison.

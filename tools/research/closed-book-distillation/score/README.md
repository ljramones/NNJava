# Step 27 evaluation

Run from the experiment root. Parser and statistical decision hashes are in score/freeze.json. No checkpoints are needed for post-hoc scoring. The Python standard library is sufficient. A full release uses four neutral cold-reload answer files of 416 items each. First complete and hash all blind assertions, then use the authorized identity key. Qualify work matching using the separate training records. When a development gate closes, these commands should remain unexecuted and no reserved predictions should exist.

```sh
python3 -B score/selftest.py
python3 -B score/neutral.py blind data/sealed blind/predictions score/results
python3 -B score/neutral.py reveal data/sealed score/results control/unblinding.json data/sealed/retention-questions.jsonl --qualification audit/training-budgets.json
```

The arm-extraction function in parse.py receives only a response string and gold-independent field vocabularies. No arm, reference answer or case identity enters parsing. Compare blind-assertions-frozen.json and the later unblinding-receipt.json for provenance. Comparisons and uncertainty are in comparisons.json. Pair transitions list every gained, lost and unchanged pair for every comparison. Item-scores.jsonl preserves the generated text, parsed fields and character offsets. Outcome assignment credits both fields independently and separately records requested order. All focal scores include capped responses. Intervals quantify sampling of the synthetic documents, conditional on the one training seed and fixed model.

If the training audit has not returned a verified equality verdict, omit --qualification and the result explicitly records that limitation. A forced stopping condition in development ends the experiment before any of the four evaluation releases.

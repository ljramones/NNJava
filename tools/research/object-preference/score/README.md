# Closed-book behavioral and forced-prefix scoring

Each native cold package has 18 questions for each of nine saved head states (one common parent plus midpoint and final for the four arm/orders), and 12 matched source controls. Generation begins from an empty KV session. The separate forced diagnostic is read only. It measures the full probability of each object's own sequence plus the period under an observed/declared worker prefix, as well as each first-piece score. A margin is never substituted for a generated answer. See the frozen input and analysis manifests and the behavioral protocol before interpreting any outcomes.

After a fully completed cold cohort, use the score directory's scripts:

```sh
python3 -B score/test_scoring.py
python3 -B score/analyze.py prepare --bell-only
# Review the shuffled, redacted cards without opening any arms, templates, or keys.
# Write reviewed card labels to score/results-bell/manual-annotations.jsonl.
python3 -B score/analyze.py freeze-labels --bell-only
python3 -B score/analyze.py score --bell-only
python3 -B score/diagnose.py --bell-only
```

Reproduce a completed analysis by running prepare, score and diagnose with the recorded annotations and freeze. On a fresh-cohort run remove `--bell-only`; its input is all eight initialized document pairs. The no-list validator is additional to the primary extractor. Store blind labels as one object per card with its card hash, status (single/invalid/uncertain), two lower-case field values (or two nulls) and a reason. A template-independent card can recur across many records. Retain ambiguous and missing claims in every denominator.

`items.jsonl` holds the unmodified text, token IDs, extracted fields, stop reason and correctness for every response at each checkpoint. `document-results.jsonl` contains the actual generated pair in every wording and its strict pass flag; `changes.jsonl` gives rescues and regressions for the two siblings versus same-order KL. `curves.json` groups checkpoints; `parent-retention.json` and `common-budget.json` report additional controls. `forced-values.jsonl` retains both full-object log probabilities, both first-piece values and their differences. `forced-vs-kl.jsonl` checks if a better margin came solely from relative foil suppression. `failure-stage.json` uses the conjunction across the four primary wordings when assessing transfer, with each component preserved in the raw ledger.

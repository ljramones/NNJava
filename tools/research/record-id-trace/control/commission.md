# NNJava Step 32 — Where does the record ID affect the generated object?

Run a read-only diagnostic on Larry’s M4 Max from NNJava `research/step31-object-preference` at `57cd6b01`. Use the pinned Llama checkpoint, Bell records, tokenizer, and existing adapters. The decision is whether the next intervention belongs in the transformer, the rank-eight output head, or neither on present evidence. Keep the parent and the reserved panels, including the eight unused Step 31 pairs. No training, checkpoint search, prompt tuning, or change to the production decoder is part of this commission.

## Reproduce the decision

Use the parent, the same-order KL control, and the preference head at updates 48 and 96 in both orders. Start from the historical teaching, clear, reversed-list, and no-list prompts. Verify cold generated token IDs and the two complete-object scores against the Step 31 packet before interpreting new traces. The source-present teacher supplies a behavioral positive control. The closed-book comparisons change only the case ID.

The key fork is the first object piece after “Ada takes the”. In the B/A midpoint candidate the complete strings ranked correctly for both IDs, but the clapper ID favored ` cr` over ` cl` and generated cradle. At the final B/A checkpoint, the between-ID difference in clapper-versus-cradle whole-string log odds was larger than at midpoint, while the common preference moved toward cradle. Explain these two observations separately.

## Follow the ID through the frozen model

1. Tokenize the entire prompt and identify the ID span, the first common delimiter after the ID, the last prompt token, and the final token of the shared answer prefix immediately before the object. Record token IDs and absolute positions for both cases. Check whether ID token lengths match. If positions differ, report the confound and use length-matched neutral IDs as a positional control. An unseen neutral ID has no taught assignment.
2. At the matched suffix landmarks, capture residual states from the embedding/input, several early, middle, and late layers, and the final normalized vector where available. Record within-wording A-minus-B displacement and its cross-wording alignment at the same landmark. Compare with a same-ID repeat and with the normal change caused by wording at fixed ID. At the ID span itself, token identity is visible by construction. The meaningful question is how much survives at later common tokens and in which direction. Because only the output head was trained, each frozen-base trace can be reused across heads at identical prefixes.
3. At the object fork, decompose the actual first-piece logit difference into the frozen vocabulary head and the saved adapter contribution. Trace the ID difference through the adapter’s 4,096-element input, its eight projected values, and the difference of the two output rows. Reconstruct the native measured logit difference and record numerical error. Show each ID separately, then report the average clapper-versus-cradle preference and the A-minus-B difference. Compare those effects with the margin needed to change the top vocabulary token. Repeat the complete-string calculation through the period; use each continuation’s own later states.
4. Keep freely generated assignments as the behavioral check. Log the first actual divergence on teaching, clear, and no-list wording. When the model chooses a different opening, label the supplied “Ada takes the” trace as a forced-prefix measurement. Report the actual generated worker, object, and stop separately.

## Test a localized explanation before recommending a change

If the readouts identify a plausible site and the research runtime supports it, swap the corresponding A and B activations at one intermediate layer and one aligned token in both directions. Recompute the affected suffix and KV state in a clean session. Include a same-ID sham, an unpatched reference, and a full input-ID swap. Select the site on the teaching wording, freeze it, and repeat on an existing clear and no-list wording. Report changes in both the first decision and the complete object probabilities. A state swap changes many features, so describe only the effect of the tested intervention. If localized patching would require a new runtime implementation, return the observational decomposition and its limits; the readout itself is useful.

Use the Bell result for diagnosis. If compatible saved traces or heads from Step 29 are readily available, check whether the frozen-state pattern recurs on those previously studied pairs. Label their different training objective and keep their results separate from Bell.

## Return decision

If ID information reaches the object position but barely influences the eight projected values or the output-row difference, identify exactly which mapping attenuates it. If the frozen states lose a consistent ID difference earlier, identify the last reproducible site and what evidence supports testing an intervention there. If the ID difference reaches the logits but a common object preference dominates, report the magnitudes and the affected wordings. If the traces cannot discriminate among explanations, close the diagnostic as inconclusive. Recommend at most one subsequent experiment with a prediction that could fail; retain the pause on successor search.

Return the local commit, model and adapter hashes, a concise stage-by-stage trace, contribution and cold-answer tables, replay checks, hardware time and a compact review ZIP. Use the usual M4 benchmark lock.

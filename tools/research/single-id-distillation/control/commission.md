# NNJava Step 34 · Can a student learn to answer from one record ID?

Run one bounded experiment on Larry’s M4 Max from NNJava `research/step33-paired-decode` at `e4c697ae`. Use the pinned checkpoint, tokenizer, rank-eight FP32 output head, greedy decoder and existing GPU lock. The question is whether a contrast between two records **during teaching** helps the student recall each assignment from one ID after restart. Keep the production parent. A successful run earns an independent confirmation.

## 1. Fix the experiment before training

Reproduce the two Step 33 primary Bell wins and the reversed-list failure with the saved head. Use Bell for this replay only. Use all four already-open Step 29/30 document pairs for development. Verify they are disjoint from the eight Step 31 reserved pairs. Record fixture and code hashes, exact training wording, evidence, seeds, schedules, parser, primary evaluation prompts and pass rules before fitting. Keep the earlier RSI transfer panels sealed throughout.

## 2. Give both students the same opportunity to learn

For each document, start from the base model and independently teach its two ID-to-assignment mappings. Fit one teacher head using the frozen Step 31 B/A preference recipe for 96 updates. Freeze it. The saved Bell adapter belongs to Bell alone. On both sides, use the source-backed teaching answers verified against the assignments, including every answer token and natural stop. If the source teacher gives an incorrect teaching assignment, record a source failure, count that document as a failure for both arms, and continue.

For each teaching position, cache the frozen head’s full-vocabulary logits for the target ID and its sibling, both conditioned on the **same target answer prefix**, with the source removed. From those same logits build two soft targets at temperature one.

| Student | Distribution used for the paired-teacher portion of training |
|---|---|
| Ordinary control | Softmax of the target ID’s logits |
| Fivefold candidate | Softmax of three times the target logits minus twice the sibling logits |

Give both students the same objective, half source-teacher KL and half KL to the arm’s soft target, averaged per supervised position. Use identical fresh student initial weights, distinct from the fitted teacher. Reuse the historical optimizer and 96-update budget. Match examples, complete answer prefixes, position counts and updates exactly. Run both student teaching orders. Neither student receives the sibling in its own forward pass. Log teaching, target construction and student costs separately. After the students are frozen, score that teacher in free generation at gains one and five on the same evaluation prompts. Keep every assigned document in the comparison.

## 3. Score what survives a restart

At 0, 48 and 96 updates, reload the saved student in a fresh process. Give each reply an empty KV cache, one ID, the question, and an empty answer. Use ordinary single-session greedy generation with the historical 32-token cap. Check the token input and forward counts to confirm no source, sibling session, answer opening or cached teacher output enters the student’s inference path.

Use the frozen blind assignment scorer. A pair passes a wording when both IDs freely give their own correct worker and object and stop naturally. A document passes the primary test when the pair passes an independently worded listed question in **both** list orders and an independently worded **no-list** question. Freeze these templates before fitting and exclude them from teaching. Report teaching-wording scores separately. Publish raw replies, caps, pair gains and losses, and regressions on the same fixed unrelated controls in both arms. Use final-checkpoint results for decisions. Midpoint measurements describe learning speed.

## 4. Decide once

On the four development documents, open the eight reserved pairs only if the fivefold student passes at least one more complete document than the ordinary student in each teaching order. If it falls short, stop. Use the paired teacher, student and source-backed scores to show where the first failure occurred. Do not tune the gain, wording, checkpoint or thresholds on these outcomes.

If development passes, teach each of the eight fresh pairs independently under the frozen procedure and evaluate all eight in one preregistered batch. Advance to independent confirmation only if the candidate solves at least four of eight documents, gains at least two net documents over the ordinary student in each order, and introduces no new unrelated-control failures versus that control. These are pilot decision thresholds. One independently fitted adapter per document tests whether the teaching method transfers. Retaining multiple documents in one adapter is a later experiment.

Return the local commit, hashes, work counts, raw blinded scores, gains and losses by document and order, cold predictions, and a compact review ZIP. Report the earliest failed gate or the confirmation decision. Run the eligible phases consecutively under the local benchmark lock.

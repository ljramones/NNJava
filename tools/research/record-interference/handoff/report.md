# Step 29 · Does teaching one record undo another?

**Keep the parent and leave the successor search paused.** The exact replay establishes that training on one record can spoil the other record’s next token. Teaching both within every update recovered some pairs on the original question, but **neither schedule solved a single fresh pair on the unseen wording after restart**. This held in both training orders and at all three measured checkpoints. The representation test points to a specific follow-up: the frozen model retained a detectable ID signal across both question wordings, while the trained adapter gave the two IDs almost the same change in object preference.

## The same update lowered both correct-object probabilities

The original A/B replay reproduced all 1,152 training positions, including the full-vocabulary hashes for the base model, source teacher and adapted student. The initial, midpoint and final adapter bytes matched Step 28. We reconstructed Adam’s moments before forking at update 48. A is the clapper record and B is the cradle record. Both probes supplied exactly “Ada takes the”. Positive margins favor the first piece of “clapper”. At these states no other vocabulary token ranked above both candidates.

| From the same A/B midpoint | A margin | B margin | A log P(correct full object) | B log P(correct full object) |
|---|---:|---:|---:|---:|
| Untouched, update 48 | −0.07038 | −0.04894 | −2.3734 | −0.6693 |
| One update on A | +0.00285 | +0.02413 | −2.6174 | −0.7057 |
| One update on B | −0.20866 | −0.18673 | −2.6382 | −0.6045 |

Teaching A flipped both IDs from ` cr` to ` cl`. A gained 0.0372 in log probability on the first piece but lost 0.2813 on the second piece, `apper`. Thus the update spoiled B’s first token **and lowered the probability of A’s complete correct object**. Teaching B instead raised B’s complete correct-object probability and lowered A’s.

Reversing the teaching order changed which first token was ahead at step 48. Over all 192 regular updates the two IDs’ margins moved in the same direction 191 times. **166/192** helped the taught record’s first-piece margin and hurt its sibling’s. On complete-object probability the taught-helped/sibling-hurt counts were **44/96** in A/B and **65/96** in B/A. At none of the 97 checkpoints in either order did the two IDs simultaneously favor their own correct first pieces after the forced opening.

There were 45 updates where the correct complete-object probabilities fell for both IDs. Reapplying each identical gradient to its original parameters with Adam’s history and step count cleared left **3/45** where both fell. This implicates the optimizer state in those particular updates. A reset also changes the size of the update, and these 45 steps were selected after observing the decline.

## What survived a cold restart

A success required the same saved adapter to generate both correct worker/object assignments for a document pair, with an empty KV cache, the supplied ID and no source text. The unseen questions still supplied both candidate workers and both objects. The source-conditioned teacher generated all ten intended assignments. The four new documents covered an observatory, a marionette bench, a bookbindery and a map archive.

| Final schedule | New pairs correct on teaching wording | New pairs correct on unseen wording | Individual unseen answers correct |
|---|---:|---:|---:|
| Alternating A/B | 0/4 | 0/4 | 3/8 |
| Alternating B/A | 1/4 | 0/4 | 1/8 |
| Joint A/B | 0/4 | 0/4 | 1/8 |
| Joint B/A | 3/4 | 0/4 | 1/8 |

The bookbindery shows the failure clearly. With joint B/A training, the two IDs elicited **“Cora takes the needle.”** and **“Cora takes the brush.”** on the teaching question. Asked the same facts with the unseen wording, the adapter answered **“Cora takes the needle.”** for both. Other documents exposed a second failure: some paraphrases elicited assignments for *both* candidate workers. The frozen scorer required a unique asserted answer. In joint B/A the first failing field on the eight unseen answers was the worker in five cases and the object in two. One answer was fully correct.

The held-out template asks “Which of [two names] is assigned to which of [two items]?” That can invite a two-person mapping. In 17 of the 32 final held-out completions across the four arms, the answer named both candidate workers and both candidate objects. Zero of the corresponding 32 teaching-wording completions did so. For example, observatory record B in alternating A/B produced “Nora takes the filter. Mira takes the prism.” Mira/prism was the correct assignment, but the added Nora/filter assertion disqualified the response under the frozen rule. The bookbindery example above shows a genuine ID-binding failure even with a single, well-formed answer. The primary 0/4 measures the ability to produce both **unambiguous sole assignments** on this wording.

All four final schedules gave the correct worker on every fresh teaching question. On the six unrelated probes each retained the same five successes as the parent across all four pair-specific adapters. Of 450 cold generations, 443 ended naturally and seven reached the cap. All were scored. The two extra teaching pairs that joint solved under B/A disappeared under A/B. Neither the fresh nor bell-only criterion for spending another round on student-generated trajectories was met. The prior 16-pair transfer panel remains sealed.

## Where the ID signal went

Using only the frozen 4,096-dimensional state at the natural start of an answer, the distance-based test correctly matched both opaque IDs between training and unseen wording on **4/4 new document pairs**. The four within-document ID-contrast cosines were **0.239, 0.866, 0.209 and 0.255**. A two-sided exact label-swap test gives **p = 0.125** with four independent documents. The test establishes that this geometry distinguished the two IDs in these cases. It does not establish closed-book recall of their assigned objects.

A separate descriptive check examined the learned head at the forced common answer prefix where the two source teachers first diverged. On **all 16** final fresh document/schedule/order combinations, the head moved **both IDs toward the same object token** on the unseen wording. Its median absolute common shift was **0.2892 logits**, and the median absolute difference between its two corrections was **0.00365 logits**. The direction of the ID difference favored the intended mapping in 15/16 combinations. A separate JVM reproduced all 180 measured adapter contributions exactly using the original Java implementation. These figures describe the adapter’s addition to the frozen logits, at a supplied prefix; the generated-answer table gives the result users would see.

**Recommended next experiment.** Keep the checkpoint, head, optimizer budget and strict whole-pair score fixed. Compare repeated exposure to one teaching wording with the same factual-token budget split across two independently phrased teaching questions. Freeze a third wording before fitting that explicitly requests the *one* assigned person and their *one* object, without identifying the worker. Use it both on the existing adapters as a read-only control and on the newly fitted adapters after restart. Let each answer begin naturally. Retain the original wording and frozen scoring rule for comparison. Preserve the neighbor with the other correct object. Measure both the worker error rate and the difference in the two IDs’ object margins. The experiment would separate dependence on the teaching phrasing from the head’s tendency to shift both objects together. A win on a development wording alone would still leave transfer open.

## Work and audit trail

Eleven hardware jobs ran serially under one benchmark lock on the M4 Max, from 21:59:02 to 22:09:19 UTC on 2026-11-30. All returned zero. The ordinary replay, midpoint branches and optimizer checks took 141.1 seconds of native-process wall time. The replay used 196 main/fork optimizer steps plus 45 same-gradient counterfactuals. It made 94 student and 98 teacher prefills, and 653 decode calls on each side. The matched experiment performed **1,920 Adam steps and 23,040 loss-bearing positions** across 20 fits. Per arm there were 96 steps with 576 positions per sibling. Frozen-feature reuse reduced the fitting phase to ten native prefills and 62 decodes on each model side. A separate JVM per document evaluated the saved checkpoints, opening a fresh session for each of the 450 cold answers.

| Replayed Step 28 adapter | SHA-256 |
|---|---|
| Initial | `2dd5cf1297966e9a92bc195042e59b6d98776250718dea61476e8f8290f20778` |
| After 48 | `ec8372a33d48de251a4d0ca2145b93574ff77ed4289d468b19f8b4ffbbb7fe2a` |
| After 96 | `51990b5183288a8ecde49833ffc40aa637ad1abd70d9b945b44207e576bafd10` |

The web packet includes the input fixtures, decision protocol, scorer, all individual answers, term ledgers and reproducibility scripts. The adapter weights stay in local content-addressed storage. Read the companion files for the full fork with both raw logits and both word probabilities, per-document learning curves and costs, and instructions for an offline recheck. [Fork tables](../replay/report.md) · [Cold curves and costs](checkpoint-tables.md) · [Method](method.md) · [Audit instructions](README.md)

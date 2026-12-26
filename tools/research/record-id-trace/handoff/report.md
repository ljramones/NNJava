# Step 32 · Where the record ID affects the answer

**Keep the parent. The Bell ID reaches the object decision and the trained head uses it in the right direction. A preference shared by the two records still decides which word comes out.** The size and even the direction of that shared preference depend on the question. Replacing one early activation failed to switch any of six top-token decisions. These findings support a read-only test of the output scores before another training run.

My earlier description that the ID distinction weakened from midpoint to finish was incorrect for the measured B/A contrast. At update 48 the difference between the two IDs’ complete *clapper.* versus *cradle.* log odds was **+0.105**. At 96 it was **+0.301**. Over those same updates the mean across IDs moved from **−0.012 to −0.328**, favoring cradle on both records at the final checkpoint. At the earlier checkpoint the clapper ID gave the complete *clapper.* and *cradle.* continuations probabilities of 31.9% and 30.6%, respectively. Their first pieces received approximately 45.2% and 54.8%. Greedy generation followed the first-piece decision. Across all 97 recorded states there was no common update at which both training orders ranked both first pieces correctly. This read-only experiment made zero optimizer updates.

## Following the ID

Bell A specifies clapper and Bell B specifies cradle. The closed-book prompts differ only in the ID. In the teaching prompt, A's five ID pieces occupy positions 24–28 and B's six occupy 24–29, counting from zero. The first common newline is at 29/30, the final prompt token at 75/76, and the final token of “Ada takes the” at 78/79. The split into five versus six pieces shifts every later absolute position. Two unseen strings matching each original ID’s token count served as controls. They have no learned assignment.

| Measurement | Observation | Interpretation |
|---|---|---|
| Newline following the ID | Identical input embeddings for the shared newline. After block 2 the relative A/B state difference was 35.13%. | The transformer had already incorporated earlier prompt tokens. The six wordings share the prefix through the newline. |
| End of question and chat delimiter | Final normalized states differed by 2.85–7.40% across the six wordings. | The frozen model still distinguished the prompts after the question. |
| Immediately before the object, given “Ada takes the” | Final normalized states differed by 1.49–6.16%. Teaching-to-other-wording cosines of the ID differences were 0.158–0.400. At a fixed ID, rewording typically moved the state 17.8 times farther than changing the ID. | A repeatable ID effect reaches the fork. Its direction also depends on wording. |
| 4,096 features to eight values, B/A final, teaching | The ID difference was 1.49% of the mean input-vector norm and 9.13% of the mean projected-vector norm. The cosine between the projected difference and the two competing output rows’ difference was +0.946. | Both mappings transmit a distinction on this input. Different spaces have different scales. |
| Eight values to first-token scores, same head | Frozen vocabulary projection contributed −0.029 logits to the A-minus-B difference. The adapter added +0.187, leaving **+0.158** in total. The across-ID mean was **−0.368**. | A favored cradle by 0.289 logits and B favored cradle by 0.447. Both generated it. |

All 480 corresponding vectors in the same-ID repeat checks were bit-identical. The adapted head’s A-minus-B first-token contribution exceeded all four combinations of length-matched neutral IDs on every wording. For teaching, the trained contrast was +0.187 logits and the four neutral contrasts ranged from −0.054 to +0.100. Four neutral IDs help estimate the size of an arbitrary change of ID. They leave lexical identity and absolute position partly confounded.

A separate check used four already-studied Step 29 pairs, whose adapters had trained under a different objective. At the supplied object opening the frozen base showed ID differences of 0.94–3.69%, with teaching-to-paraphrase directional cosines of 0.125–0.540. Same-ID wording changes were typically 16–23 times larger. These measurements establish recurrence of the **state** pattern. They do not measure assignment learning on the eight reserved Step 31 pairs. [Stage table](../landmarks/out/stage-summary.md) · [Neutral comparison](../head/out/neutral-summary.csv) · [Historical vector check](../historical/prior-state-check.json)

## What the head can change

The table gives first-piece logits for the final B/A preference head, with the complete historical prompt and the same supplied opening. Positive scores favor the clapper piece. The ID contrast is A minus B and the mean is across both records. The final column gives the increase the correct piece would need to tie the highest competing token on A/B. Zero means the correct piece already leads.

| Wording | Across-ID mean | ID contrast | Needed on A / B |
|---|---:|---:|---:|
| Teaching | −0.368 | +0.158 | 0.289 / 0 |
| Clear 1 | −0.213 | +0.105 | 0.160 / 0 |
| Clear 1, reversed lists | −0.648 | +0.058 | 0.619 / 0 |
| Clear 2 | −0.112 | +0.009 | 0.107 / 0 |
| Clear 2, reversed lists | +0.429 | +0.029 | 0 / 0.415 |
| No list | +3.354 | +0.441 | 3.454 / 6.737 |

A constant adjustment to the clapper token cannot fix even the two wordings where this head naturally generated “Ada takes the”. To make both first pieces top choices on teaching, a shift to clapper alone would have to lie between +0.289 and +0.447. On clear 1 it would have to lie between +0.160 and +0.265. These intervals do not overlap. With the choices removed, the unrelated word fragment ` bell` led on both supplied openings. The correct first piece ranked 39th on A and 905th on B. The full-vocabulary result matters because either of the two objects could beat its sibling and still lose to another word.

All nine saved heads were evaluated on both IDs in each wording. The decomposition reproduced the native first-piece logit gap within 0.00000258 logits. Each complete string was scored through its period on **its own** later continuation states. All 648 component log probabilities and 216 complete scores exactly matched Step 31. [Per-ID contributions](../head/out/contributions.csv) · [Means and ID differences](../head/out/id-effect.csv) · [Full-vocabulary shift bounds](../analysis/shared-offset.csv)

## A localized test inside the transformer

Among seven nonfinal stages, the largest teaching-only relative difference on the first shared newline occurred after block 2. We froze that site and swapped just the 4,096-value FP16 row between IDs in each direction. The harness used an existing encoder upload in a research-only graph. Each branch used a fresh session and recomputed the affected suffix and KV state. All six same-ID shams and all six complete input swaps exactly reproduced their respective reference controls.

**None of six local swaps changed the leading token** on teaching, clear 1, or no-list after the supplied opening. All six first-piece changes and all six complete-string changes pointed opposite to the corresponding complete input swap. For example, putting B’s newline state into A on teaching moved the first-piece clapper advantage by +0.032 logits. Replacing the whole input ID moved it by −0.158. The complete *clapper.* probability moved from 32.77% to 33.23% with the local swap. For the reverse patch the first-piece change was −0.009 logits, versus +0.158 for the whole ID. The experiment localizes this result to one row at one block. ID information at earlier tokens and other sites remained available. [All patch effects](../landmarks/out/patch-effects.csv)

## What a user would hear

The cold Metal replay reproduced all **174 generated responses** and all **1,228 emitted token positions**, including the stop decisions and 2,456 full-vocabulary hashes. The source-present model gave the correct assignment on **12/12 replies**. Closed-book, the parent, controls and preference heads solved **0/54 paired conditions**. These conditions repeat one underlying Bell pair.

The final B/A head gave identical text for both IDs on all five listed wordings. Teaching and clear 1 produced “Ada takes the cradle.” Reversing the first clear list produced “Vera takes the cradle.” With no list, both replies declined and reached the 32-token cap. Their first difference was in the echoed ID. For four of the six wordings the supplied opening did not occur in those final B/A responses. The forced-prefix results describe a decision the model can reach when prompted at that position. The generated replies record what happened when the user asked the question. [All cold answers](../replay/cold-answers.csv) · [First actual divergences](../replay/first-divergence.csv)

## One proposed next experiment

Run one **read-only paired decoding test** on the saved final B/A head. At each naturally generated prefix, evaluate the two Bell IDs with that identical prefix. Hold their mean vocabulary logits fixed and multiply the difference between IDs by five. Use the ordinary greedy decoder on each adjusted vector. This is a diagnostic requiring access to both IDs. It would not be a single-user inference policy.

The gain of five gives a concrete prediction from Step 32. Given the measured opening, A's clapper-versus-cradle gap would go from −0.289 to approximately **+0.028** on teaching and from −0.160 to **+0.049** on clear 1. B should retain the cradle preference in both. Those predictions concern the two pieces. The meaningful test is harder: from an empty answer, **A should freely produce the clapper assignment and B should retain the cradle assignment on both wordings**. Report reversed lists and no-list separately, with cap and worker errors intact. Freeze this single gain and these criteria in advance. If only the forced-prefix choice changes, close this route. No training or successor test is warranted from Step 32 alone.

## Hardware and provenance

The three stages ran serially under the shared M4 benchmark lock. Cold replay took 120.32 s, head decomposition 28.30 s, and the frozen-state/patch stage 85.77 s, totaling **234.38 s of locked stage wall time**. The final stage included 46.83 s for observational capture and 38.90 s for the patch subprocess. These timings include loading and diagnostic readbacks.

The base is NNJava `57cd6b017894566d975b42dae35f571e2da04cbf`, pinned Llama 3.1 8B Instruct Q4_K_M SHA-256 `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`. Nine distinct head snapshots were verified. All eight unused document pairs remain unopened, the parent is retained, and the successor search remains paused. [Runtime and model hashes](../control/inputs/runtime.json) · [Adapter hashes](../control/inputs/adapter-hashes.json) · [Recorded hardware stages](../control/stages.jsonl)

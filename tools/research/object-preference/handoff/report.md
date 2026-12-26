# Step 31 · Did a whole-object loss teach the head which object belongs to each ID?

**Keep the parent. The new loss sometimes separated the two records during training, but it failed the prespecified test at 96 updates.** At the final checkpoint, in *both* teaching orders, it preferred “cradle.” after “Ada takes the” even for the record that required “clapper.” The eight-document comparison was conditional on succeeding on this known pair. It did not open. Fresh-document transfer, sequential retention and recursive improvement remain untested.

## What changed in probability space

These are absolute probabilities of generating the specified complete object **and the period**, conditional on the same source-free teaching question and the natural opening “Ada takes the”. Other vocabulary continuations retain probability mass. A complete answer requires the model to produce its own opening and end the answer as well.

| Saved head | P(clapper.) on clapper ID | P(cradle.) on clapper ID | P(clapper.) on cradle ID | P(cradle.) on cradle ID |
|---|---:|---:|---:|---:|
| Untouched parent, 0 steps | 27.47% | 58.24% | 28.74% | 60.22% |
| KL control, A/B | 37.71% | 30.60% | 35.93% | 34.11% |
| Whole-object preference, A/B | 22.75% | 61.50% | 18.52% | 62.99% |
| KL control, B/A | 39.30% | 25.52% | 37.26% | 29.61% |
| Whole-object preference, B/A | 32.77% | 39.12% | 28.25% | 45.56% |

Compared with the same-order KL learner, the candidate increased the probability of the *correct* word on the cradle ID in both orders. On the clapper ID it lowered the probability of the correct word and raised that of the rival. The failure was a shift toward the same object across both records. The complete correct-minus-alternative log margins for A/B were −0.9944 and +1.2239; for B/A they were −0.1770 and +0.4782. The first-piece margins, separately, were −0.8116 and +0.9310 in A/B, and −0.2887 and +0.4469 in B/A.

There was a measurable ID signal. The difference between the two IDs' clapper-versus-cradle log odds rose from 0.157 with KL to 0.230 with the preference term in A/B, and from 0.202 to 0.301 in B/A. The shared shift toward cradle remained large enough to put the same object first on both records.

## Was there any point at which the head could do it?

Yes, when given the opening. Across the 97 recorded states including initialization, both correct strings had positive margins at 16 states in A/B and 24 in B/A. They occurred at the *same step in both orders* at 47, 49, 53 and 69. KL achieved it at zero states in either order. At the saved midpoint (48), only B/A succeeded on both margins. The final checkpoint was chosen before training. The four retrospectively identified steps are correlated observations of the same development pair. They provide evidence of a transient distinction and cannot establish that early stopping generalizes or that another checkpoint generates both correct answers.

## What the saved heads actually answered after restart

The midpoint B/A candidate is the most informative checkpoint. Given the correct opening, its clapper ID favored “clapper.” over “cradle.” by +0.0406 log units, and its cradle ID favored “cradle.” by +0.0648. Yet its first-piece margin for the clapper ID was −0.1916. Left to generate, it answered **“Ada takes the cradle.” for both IDs**. The complete clapper continuation could be more probable than the complete cradle continuation while its first piece was still less probable; greedy decoding committed to the other first piece.

At the final checkpoint both candidate orders also freely produced **“Ada takes the cradle.” on both teaching IDs**. Neither learner solved both assignments on either of the clear questions in either candidate order, or when all candidate names were removed. That held at both saved checkpoints. The first failure at step 96 was already present with the correct worker and teaching opening supplied. In contrast, with the source document the frozen teacher answered **12/12** individual assignment queries correctly, including both no-list questions. On unrelated questions both learners scored 6/6 at midpoint and final; the untouched parent scored 5/6. These six repeated probes are a narrow retention check. No second pair was taught to the same adapter.

The cold evaluation used a fresh JVM, with a new KV session for each response. It recorded 162 closed-book and 12 source-teacher generations, plus separately labeled forced-continuation probes. All 108 cross-process comparisons of the recorded teaching-wording scores and margins reproduced exactly. The eight fresh document pairs were prepared and hashed in advance. They received zero updates and zero evaluation questions, so their outcome is **untested**, not zero out of eight.

**Recommended next experiment.** Trace how changing only the opaque ID changes the hidden state at the ID, at the end of the question, and just before the first object token. Repeat across teaching, unseen and no-list wording. Measure where the two records remain distinguishable and where that difference affects the next-token logits. That read-only test could identify a place to use the ID earlier in generation. This fixed-budget result closes the output-head loss trial. Subsequent choices of step or loss weight on Bell would require independent qualification.

## Fixed experiment and measured work

The controller designed the rule. Both learners used the pinned Llama 3.1 8B Instruct Q4_K_M, the same rank-eight FP32 head, identical starting weights, full-vocabulary teacher distributions, Adam at 0.02 and 96 updates. Both evaluated and differentiated the identical prefix states of both candidate continuations on both IDs. Every shared state contributed one backward pass. Source-teacher KL also applied at prefixes along the alternative path. The alternative was not a correct training label.

For each ID let S be mean teacher-to-student KL on common opening/stop positions, F be mean KL on the unique object-branch states, and m be log P(correct complete continuation) − log P(alternative). Baseline loss per ID was 0.50 S + 0.50 F. Candidate loss was 0.50 S + 0.25 F + 0.25 softplus(−m). The update averaged the two per-ID losses. Both recordings used the complete prompt to tokenize the continuation. The correctness check covered the literal closing period on both paths. The resulting training opening for both bell records was the one the source teacher generated.

The production finite-difference check covered 60 parameters across the two objectives, including the signs on the alternative path. The maximum absolute error was 9.82×10⁻⁷ against a tolerance of 8×10⁻⁵. A separate 40-coordinate continuation-tree check gave 3.33×10⁻¹¹ on FP64 logits. Per arm the native fit took 96 Adam steps, with 1,344 trained head forward evaluations, 1,344 backward evaluations and 54 additional read-only head evaluations. Across all four arms that was 384 optimizer steps and 5,376 differentiated positions. Capture called six student and six teacher prefills and 30 one-token decodes on each side. Fit-process wall time was 36.46 s, including loading the model and saving snapshots. Including each arm's equal share of capture, control and candidate cost 4.238 and 4.222 s in A/B, and 4.222 and 4.212 s in B/A. Both differences fell below the frozen 10% common-time trigger.

The first preflight detected that the score program was still being finalized and exited before any model execution. Its initial manifest and the discrepancy are recorded in the audit. The completed scorer and unchanged prompts, objective, budget and advancement criteria were sealed before the actual model runs. All hardware phases ran serially under the same M4 benchmark lock.

The compact packet includes the exact losses, fixture and model digests, per-step evaluation and differentiation counts, blinded semantic labels, raw per-token and per-pair outputs, midpoint and final scores, and code for an offline check. Every checkpoint digest is indexed separately. [All paired cold answers](pair-answers.csv) · [Measured costs](costs.csv)

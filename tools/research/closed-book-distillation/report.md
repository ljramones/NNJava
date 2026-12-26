# NNJava Step 27 · What the adapter recalled after restart

**The original complete-answer gate failed. The 32 reserved document pairs remain unused for fitting or evaluation.** The full three-arm comparison produced no result. The independent development diagnostic below establishes how the training horizon affected one deliberately repeated example.

## What survived a restart

The untouched student generated “Silver.” on the closed-book medallion question. The same model given the invented record generated “Copper.”. The original training arm saw the document only in its frozen teacher. The adapter learned from the teacher distribution at both allowed positions and was reloaded into a fresh JVM with an empty KV cache.

| Development condition | Updates | Loss-bearing positions | Closed-book answer after cold restart | Stop |
|---|---:|---:|---|---|
| Untouched parent | 0 | 0 | Silver. | End of generation |
| Original two-position budget | 24 | 48 | Copper is not the answer, so the next option is copper's opposite, so the next option is not copper, | 24-token cap |
| Diagnostic four-position budget | 24 | 96 | Copper. | eog |

NNJava tokenized the complete source answer into four positions: `C`, `opper`, `.`, and the end-of-generation marker. The two-position training rollout followed the first two source tokens in 21/24 updates. The other three emitted “Silver” and a period. Zero positions supervised what should follow the word “Copper” under the correct prefix. The first differing cold token was “ is”, exactly at the first position excluded from supervision. The entire contradictory response reproduced after restart, with all 24 full-vocabulary logit hashes identical to the in-process run.

The follow-up used the observed length of the complete teacher response. The input, initialization, ordinary student rollout, optimizer, learning rate and 24 updates were held fixed. Its saved and reloaded responses matched at all 4 positions. The student recalled the complete target and stopped after the period. During the four-position fit, 21 training continuations emitted both the period and the termination marker on the correct prefix. Doubling the quota also doubled the total number of loss-bearing positions. This comparison does not isolate which part of the gain, if any, is attributable to supervision at later positions independently of that extra work.

## The development material could reveal a late error

On four separate development document pairs, the source teacher completed 8/8 swapped question pairs, including 4/4 two-field pairs. The parent completed 0/8. There were two questions where it asserted the correct first factual field, then missed the second one. In one it named the correct worker, Olga, but chose Fela as the object to collect. The teacher supplied Nari. Three more source rescues had only a correct introductory phrase in the student output. The frozen scoring rule distinguishes a correct factual opening from correct boilerplate.

The two material checks and the repeated-example selection rule were frozen before inference. Both source and parent said “Silver.” on the first repeated-example candidate. On the next prelisted case, the parent said “Silver.” and the source said “Copper.”, so that case qualified for the repeated-example control. Both outcomes are retained.

## Hardware, numerics and cost

The run used the 40-core M4 Max and NNJava research baseline `36f862e66aee639fcea5417ebfe5ab993921e441`, with the same Llama 3.1 8B Instruct Q4_K_M GGUF as Step 26. Eight Step 26 development questions were replayed in both information conditions. All 32 output-token IDs and their full-vocabulary logit hashes matched the earlier records. The JVM read the final normalized 4,096-element FP16 hidden state. NNJava Metal executed the frozen model. The rank-eight FP32 output-head adapter used both trainable factors (1,058,816 scalar parameters), the full 128,256-way forward KL at temperature one, and Adam with learning rate 0.02. This run used only student-supplied rollout tokens during fitting. Both teacher and student evaluated every training position. No adapter update involved the reserved evaluation.

| Phase | Loss positions | Teacher-selected training tokens | Teacher/student training distributions | JVM wall incl. startup, s | Peak RSS, GiB |
|---|---:|---:|---:|---:|---:|
| Two-position fit and in-process check | 48 | 0 | 48/48 | 33.5 | 6.46 |
| Two-position cold reload | 0 | — | — | 15.4 | 6.14 |
| Four-position fit and in-process check | 96 | 0 | 96/96 | 41.7 | 6.52 |
| Four-position cold reload | 0 | — | — | 13.6 | 6.21 |

Each phase used the same system-wide advisory benchmark lock. The original run released it when the exit condition was reached. The development-only follow-up reacquired it. Hardware jobs did not overlap. The two training JVMs each included an in-process read-only check after saving the adapter. Fine-grained forward, transfer and optimizer timings, RSS and peak footprint are in the phase ledgers. Independent audits checked all 27 derivatives in a small adapter by finite differences, reconstructed the full 128,256-way first-token distribution of the original trained adapter, and reproduced 12 vocabulary-head rows directly from the quantized GGUF and captured hidden state (maximum absolute difference below 0.000001).

| Saved development adapter | SHA-256 |
|---|---|
| dev-train | `784258e48b076c3d2933de636f3bb92cfc1b3da4aa7813e0527184dcbab257e5` |
| diagnostic-full-dev-train | `16d2103c79e7c8fa54e88aa99d148f53d8e816eab0ce5253415958f348970ca4` |

## Decision for the document trial

Preserve the original gate decision. The four-position check used the same development example that exposed the issue. It provides a diagnosis on one repeated question. Generalization to paraphrases, unrelated retention and relative performance of ordinary, first-token and adaptive distillation remain unmeasured. The 64 reserved case IDs, 256 original source-removed questions, 128 new sentence/two-field questions, and 32 unrelated items were frozen. No model evaluated them. In 16 of the 32 new two-field counterfactual pairs, the correct first field stays fixed and the later field changes.

Before the three-arm comparison, qualify a fresh one-fact and a fresh two-fact development case using budgets that cover meaningful late positions and the natural end of each response. Record how many actual training trajectories see the decisive field and termination under each rollout rule, and keep document exposure, updates and loss positions matched. Retain blind scoring after cold restart. The independent Step 25 repair confirmation remained sealed.

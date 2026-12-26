# Step 37 · Does LoopRes earn an NNJava prototype?

**Defer the NNJava LoopRes prototype.**

Each score counts a problem only when the model correctly answered both versions after a decisive fact or event changed. The held-out panel contained 24 pairs per family. The prototype rule required six net additional equal-time pairs, no decline in either family, and a higher overall one-answer pair score.

| Budget | Family | Qwen pairs | LoopRes pairs | LoopRes alone | Qwen alone | Net | 95% paired interval for net |
|---|---|---|---|---|---|---|---|
| One answer | Both families | 24/48 | 7/48 | 0 | 17 | -17 | -21 to -12 |
| One answer | Two-hop fact swaps | 24/24 | 7/24 | 0 | 17 | -17 | -21 to -13 |
| One answer | Transition rules | 0/24 | 0/24 | 0 | 0 | +0 | 0 to 0 |
| Equal time | Both families | 16/48 | 4/48 | 2 | 14 | -12 | -19 to -5 |
| Equal time | Two-hop fact swaps | 12/24 | 4/24 | 2 | 10 | -8 | -14 to -2 |
| Equal time | Transition rules | 4/24 | 0/24 | 0 | 4 | -4 | -8 to -1 |

Intervals use 20,000 bootstraps of whole pairs, stratified by family. The panel tests these two constructed tasks and decoding policy. The count of six is the engineering investment threshold. [Paired contrasts](../score/out/contrasts.csv) · [Every pair](../score/out/pairs.csv)

## What each answer cost

The common deadline was 143.164 seconds per question. Every arm used the same 1,024-token cap per call. Caps and missing or ambiguous replies counted as failures. The equal-time policy allowed one clean reconsideration, selecting it only after natural completion within the deadline.

At the initial 512-token development cap, LoopRes 1.7B capped 15/16 replies, Qwen3-1.7B capped 13/16 replies. The final development p90 completion times were LoopRes 1.7B 143.164 s, Qwen3-1.7B 41.758 s.

| Budget | Checkpoint | Right answers / 96 | Charged time (s) | Seconds / solved pair | Median policy time (s) | Charged tokens | No on-time completion | Reviews selected / tried |
|---|---|---|---|---|---|---|---|---|
| One answer | LoopRes 1.7B | 27/96 | 12022.4 | 1717.5 | 137.40 | 89702 | — | — |
| One answer | Qwen3-1.7B | 50/96 | 2974.7 | 123.9 | 37.10 | 78005 | — | — |
| Equal time | LoopRes 1.7B | 22/96 | 13667.9 | 3417.0 | 143.24 | 100763 | 67 | 5/96 |
| Equal time | Qwen3-1.7B | 55/96 | 4946.4 | 309.1 | 48.44 | 121290 | 17 | 79/96 |

Across the 96 ordinary questions, LoopRes used 9047.6 seconds more and solved 17 fewer complete pairs than Qwen.

Charging includes unsuccessful work. Ordinary time includes a late first draft completed for its own endpoint. The equal-time clock includes both prefills and synchronization through the observed deadline boundary. “—” for seconds per solved pair means the denominator was zero.

| Checkpoint | Median first token (ms) | Median ordinary answer (s) | Ordinary output tokens | Ordinary tokens / wall second | Ordinary caps | Ordinary parse failures | Equal-time review caps / interrupted |
|---|---|---|---|---|---|---|---|
| LoopRes 1.7B | 272.7 | 137.40 | 89702 | 7.5 | 67 | 0 | 0 / 91 |
| Qwen3-1.7B | 128.2 | 37.10 | 78005 | 26.2 | 46 | 0 | 17 / 0 |

Warmup and checkpoint load were excluded from answer clocks. The first resident process recorded Qwen3-1.7B 0.92 s load and 2.12 s warmup, LoopRes 1.7B 0.91 s load and 4.05 s warmup.

The combined process RSS high-water mark was 14.99 GiB. Peak sampled Metal allocation was 7.27 GiB in active tensors and 16.11 GiB at the driver. Both models were resident. [Timing ledger](../audit/call-timing.csv) · [Per-question results](../score/out/individual.csv)

## Answer changes

| Budget | Pair | Correct labels A / B | Qwen A / B | LoopRes A / B |
|---|---|---|---|---|
| Equal time | test-F02 | Bay / Blue | Bay / Blue | [no_completed_draft] / [unfinished_reasoning] |
| Equal time | test-F04 | Plum / Drift | Plum / Drift | [no_completed_draft] / [no_completed_draft] |
| Equal time | test-F01 | Coast / Coral | [unfinished_reasoning] / Coral | Coast / Coral |
| Equal time | test-F20 | Palm / Elm | Palm / [unfinished_reasoning] | Palm / Elm |
| One answer | test-F02 | Bay / Blue | Bay / Blue | [cap] / Blue |
| One answer | test-F04 | Plum / Drift | Plum / Drift | [cap] / [cap] |

Examples use the predeclared pair-ID order for gains and losses. All prompts, full drafts, reconsiderations and selected outputs are retained in the review ZIP.

## Hardware, qualification and scope

The run used the 40-core Apple M4 Max, 128 GB unified memory, PyTorch 2.10.0, Transformers 5.2.0, eager MPS and bfloat16. Measured layer execution was 7 entry + 14 × 3 core + 7 exit for LoopRes and 28 layers for Qwen. The release code’s native PyTorch residual read served both CPU and Metal.

| Checkpoint | Full-vector comparisons | Worst relative L2 | Largest absolute logit difference | Top-token agreements | Clear-winner disagreements |
|---|---|---|---|---|---|
| Qwen3-1.7B | 30 | 0.03389 | 0.7500 | 30/30 | 0 |
| LoopRes 1.7B | 30 | 0.02784 | 0.3750 | 30/30 | 0 |

No verified public weights for the authors’ matched single-pass supervised model turned up in the author namespace, model/release searches or local setup. The public Qwen comparator answers the practical checkpoint question. Attribution to looped training requires the matched model. [Weight search](../models/matched-search.json) · [Qualification receipt](../runs/qualification.json)

The raw generation rows cover frozen-model inference, using first answers and at most one reconsideration on short, constructed tasks. The eight previously reserved learning pairs were outside this study. [Frozen protocol](../control/protocol.md) · [Compact review instructions](../handoff/README.md)

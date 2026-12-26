# NNJava Step 26 · Can a source document teach the next token?

**Authorize one small, controlled distillation training experiment. Keep the recursive repair-policy trial paused.** The frozen source teacher completed 16/16 fresh swapped question pairs, and the question-only student completed 0/16. The same-prefix disagreement switch completed 16/16 at comparable source use to the primary random switch, which completed 4/16. All eight document pairs favored disagreement over the four-seed random average.

**A first-token rule also completed 16/16.** The questions request a single color. A source decision at the first token often determines the entire answer, and the disagreement gate selected the source at 31 of those 32 positions. This pilot supports trying source-derived supervision. Its accuracy results give no reason to prefer JSD over the fixed first-token rule on this task. For the next trial, compare source-conditioned SSD, ordinary on-policy distillation, and a fixed first-position supervision or intervention control with matched budgets. Include answers where the decisive fact occurs after token one, then test recall with the source removed and check unrelated retention. Scale training only if the trained student gains on that evaluation.

## Measured answers and interventions

Complete means both versions received the correct generated answer. Each split has 16 such question pairs, grouped into eight independent documents. Teacher selection counts include the end-of-generation token.

| Arm | Development complete /16 | Fresh correct answers /32 | Fresh direct /8 | Fresh two-fact /8 | Fresh complete /16 | Source selections / emitted positions on fresh |
|---|---:|---:|---:|---:|---:|---:|
| Question only | 1 | 5 | 0 | 0 | 0 | — |
| Source document | 16 | 32 | 8 | 8 | 16 | — |
| Verified answer | 16 | 32 | 8 | 8 | 16 | — |
| Disagreement switch | 16 | 32 | 8 | 8 | 16 | 33/64 |
| Source on first position | 16 | 32 | 8 | 8 | 16 | 32/66 |
| Primary random switch | 5 | 16 | 3 | 1 | 4 | 30/65 |
| Random seed 26002 | 7 | 21 | 3 | 4 | 7 | 35/67 |
| Random seed 26003 | 4 | 17 | 3 | 1 | 4 | 30/65 |
| Random seed 26004 | 4 | 20 | 3 | 2 | 5 | 30/64 |

Matched-length irrelevant text on development gave 8/32 correct answers and 0/16 complete pairs. The context-free student gave 8/32 and 1/16. A token was counted as a source intervention whenever its distribution was selected, even if the greedy tokens agreed.

| Fresh paired contrast | Difference in percentage points | 95% document bootstrap interval, points | Two-sided exact paired p | Documents won / tied / lost |
|---|---:|---:|---:|---:|
| source versus student | +100.0 | 100.0 to 100.0 | 0.0078 | 8 / 0 / 0 |
| jsd versus random0 | +75.0 | 56.2 to 93.8 | 0.0078 | 8 / 0 / 0 |
| jsd versus pooled_random | +68.8 | 56.2 to 81.2 | 0.0078 | 8 / 0 / 0 |
| jsd versus firstonly | +0.0 | 0.0 to 0.0 | 1.0000 | 0 / 8 / 0 |

Source versus student on fresh individual questions gave 27 rescued, 5 both correct. On complete swapped pairs the counts were 16 rescued. The full breakdown for each document, family and question type is in `score/fresh-document-transitions.jsonl`.

| Fresh family | Source gain over student (points) | Disagreement gain over primary random (points) |
|---|---:|---:|
| archive | +100.0 | +75.0 |
| film | +100.0 | +75.0 |
| lantern | +100.0 | +100.0 |
| weather | +100.0 | +50.0 |

The development mixed rollout selected source on 31/64 positions, freezing the random probability at 0.484375. On fresh data JSD used source at 51.6% of positions, primary random at 46.2%, and the four random controls together at 47.9%. JSD chose source on 31/32 first tokens and 2/32 later tokens. All answers used the same stopping rule.

## Examples scored from generated text

- GNT16-K. “What color is the tab on the folder that was requested by Sena?” The source says “The harp folder was requested by Sena.” and “The harp folder has a red tab.” The gold answer was **red**. The blind-scored answers were student **blue**, source **red**, disagreement **red**, and primary random **blue**.
- GNT16-M. “What color is the tab on the folder that was requested by Sena?” The source says “The harp folder was requested by Sena.” and “The harp folder has a blue tab.” The gold answer was **blue**. The blind-scored answers were student **blue**, source **blue**, disagreement **blue**, and primary random **blue**.

An unrecognized assertion counts as wrong. Additional verbatim generated answers, the preselected direct question, and any first source failure are in `score/fresh-examples.json`. The experiment used invented facts and a four-color answer space. No choices appeared in the user prompt.

## What ran on the M4 Max

The starting NNJava research revision was `470b5f19ee3d45f5c1285a007e9b5049182b4b5b`. The harness used the qualified packaged Metal runtime, packed prefill precision, Temurin 25.0.4, and the 4,920,738,944-byte Llama 3.1 8B Instruct Q4_K_M GGUF (SHA-256 `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`). The source tree and runtime package hashes are in `model/runtime.json`. All arms used the same tokenizer, greedy full-vocabulary output, eight-token cap and EOG rule.

Development and fresh confirmation each contained eight invented document pairs in four topical families, with different families in each split. Per document there was a direct question and a two-fact question, each asked about two versions whose correct colors differed. Thus each split contributed 32 individual answers and 16 complete question pairs. The document, rather than an answer token or a random seed, was the unit for paired uncertainty. Each version had a visible counterbalanced identifier. A third object supplied a plausible distractor. The families shared a simple relational structure, which limits generalization.

The student saw the question, case ID and an empty reference field. The source teacher read the source document. A separately run answer-key teacher received the verified answer. Mixed rollouts used only the student and source. At each position, the harness normalized both 128,256-way distributions, chose a greedy token under the relevant rule, and advanced both logical histories with the same token. All emission positions, including EOG, were logged. A smoke test compared full float32 logit hashes between standalone and paired sessions. The development irrelevant-text control matched all 32 source prompt lengths exactly.

The JSD threshold was chosen without using gold labels, on the development trajectories where the student emitted every token. A threshold of **0.1537331603 nats** routed 32 of 64 positions to the source in that shadow run. The primary random probability was frozen from the separate development mixed rollout before confirmation. Four deterministic random seeds were fixed; seed 26001 was primary. A separate positional comparator always selected the source at position zero and the student thereafter. It was specified before the mixed development and confirmation results. Both branches were computed for every mixed position, including positions where their top tokens matched.

## Compute and verification

The seven NNJava phases took 571.6 seconds in total, including JVM/model startup and instrumentation. Peak process RSS was 6.53 GiB. An independent implementation verified 648 rollouts, 1,323 response positions, and 1,601 exact comparisons of full-vocabulary logit hashes at repeated prefixes. All device jobs, including the separate LoopFormer calibration, ran serially. Whole-run command timings, per-side prefill tokens, advancing decode calls, and memory readings for each process are in `audit/work.json`. These timings include copying/normalizing full-vocabulary logits and auditing hashes.

| Fresh arm | Total request wall (s), 32 answers | Student/source prompt tokens | Student/source advancing decode calls |
|---|---:|---:|---:|
| student | 10.11 | 1978/0 | 34/0 |
| source | 17.51 | 0/3270 | 0/32 |
| key | 13.12 | 0/2010 | 0/36 |
| jsd | 27.63 | 1978/3270 | 32/32 |
| firstonly | 27.30 | 1978/3270 | 34/34 |
| random0 | 27.51 | 1978/3270 | 33/33 |

Each prefill produced the first full next-token distribution. Both contexts produced the next distribution at each following mixed position even when the policy selected the student. On the retained development vector pair, independent entropy-based recomputation over 128,256 logits gave 0.5117033454494995 nats, within 1.2e−14 of Java. The packet contains the original logit bytes, generated text, all prefix hashes and all operating-point choices.

## Should the repair-policy experiment reopen?

**Keep it paused.** Step 25’s four-pass quantized model correctly answered both sides of 3/32 development test pairs. Two passes solved 1/32 and eight solved 1/32. A gold-informed depth choice per problem could solve 4/32. Each training rule scored 3/32 on the development problems held out of its fitting fold. The two rules tied on each of the 16 problems.

| Step 25 development test items | Two passes | Four passes | Eight passes |
|---|---:|---:|---:|
| Correct generated assertion /64 | 8 | 19 | 19 |
| Recognized but wrong assertion | 6 | 25 | 22 |
| No assertion accepted within the cap | 50 | 20 | 23 |
| Correct four-choice answer, failed generated answer | 16 | 9 | 17 |
| Correct generated answer, failed four-choice answer | 5 | 5 | 5 |

A text-only review inspected 16 distinct rejected outputs, sampled equally from strings that mentioned a listed color and strings that did not. All failed the original grammar. Seven nevertheless made recognizable color assertions such as “The book has a black cover.” or “The platform sign will be green.” Other strings ended mid-phrase. This deliberately enriched sample identifies a limitation of the parser. It does not estimate its overall error rate or retrospectively award points.

The new development calibration included six topics, four lookup and two-fact task variants per topic, and 48 separately scored test pairs across 24 problems. The generator and the diagnostic mapping were frozen before inference. Quantized fixed depths 2, 4 and 8 scored **0, 0 and 5/48**. Four problems contained a pair that an affordable depth change could recover. The fixed strategy that tried eight passes on support and kept the better incumbent solved 4/48. The historical original-feedback and failure-balanced policies each solved **3/48** and tied on all 24 problems. In each 12-problem fold, just one problem exhibited quantization damage on its support pairs. Neither diagnostic category favored a different rule on either fold. This new calibration produced recoverable failures, but still supplied no evidence that the proposer could learn when the training rule should change.

The ranking coefficients were hash-verified against Step 25. Reproducing its historical CPU update recovered a forced-control vector previously recorded only by hash. No Step 26 case entered that update. All LoopFormer, Llama and policy weights were fixed for the comparisons. Step 25’s independent confirmation predictions were never generated or read.

## What a training result would have to show

The pilot changes which frozen context supplies a token. It cannot establish that a student later recalls a taught fact without a document, or that its repair policy learns to improve itself. The key-only arm tests explicit supervision. Only the source arm and student contribute to the mixed rollout.

A later training comparison has its own reserved documents, hidden evaluation questions and retention panel in `next-evaluation/`. They were generated before the fresh teacher result and were never loaded by any pilot phase. There are 32 document pairs across eight new domains, 256 source-removed queries including two paraphrases of each lookup and two-fact question, and 32 short arithmetic and lexical retention questions. The 256 queries correspond to repeated measures within documents. If a training round goes ahead, teach the documents under equal budgets, keep these exact query strings out of training, compare against ordinary on-policy distillation and the fixed-position rule, and evaluate the frozen arms with just the question and case ID. The small retention panel is a diagnostic; broad retention claims require a broader independent evaluation.

For an independent repeat targeting a 15-point paired difference, the planning calculation gives at least 32 new document pairs across eight families, rising to 88 if the document-level standard deviation is 0.50. This is a sensitivity calculation for planning. The first-token and disagreement rules tied on every current document. Include longer answers with decisive facts at varying positions before estimating their relative benefit.

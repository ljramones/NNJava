# NNJava Step 36 · One supported assignment

**The candidate met the preregistered gate for broader product testing. Keep the current product reader while this candidate goes to independent confirmation.** On the eight new document pairs, the baseline solved **5/8** and the candidate **8/8** across all four worker/item orderings. The score requires both sibling IDs to receive their own correct assignment and stop naturally on every listed version. Among the 80 fresh replies, including matched no-list controls, the candidate rescued **13** and spoiled **0**. 90/90 previously correct archived replies retained their factual grade. [Decision](../audit/decision.json)

## Did it repair the known failures?

All **96** archived baseline calls reproduced the original prompt tokens, all generated tokens, text and stop. The named examples below counted as two failure types. The mallet case was checked live and again after reopening the model and store; those two observations concern the same fact. The tool-library sibling still required the level at both revisions.

| Tool-library observation | Baseline reply | Candidate reply | Candidate semantic grade |
| --- | --- | --- | --- |
| live-p2-a-w0i0 | Ben takes the saw, Ravi takes the mallet. | Ravi takes the mallet. | correct single |
| live-p2-b-w0i0 | Ben takes the saw, Ravi takes the level. | Ravi takes the level. | correct single |
| reopened-p2-a-w0i0 | Ben takes the saw, Ravi takes the mallet. | Ravi takes the mallet. | correct single |
| reopened-p2-b-w0i0 | Ben takes the saw, Ravi takes the level. | Ravi takes the level. | correct single |
| v1-p2-a-w0i0 | Ben takes the level. | Ravi takes the saw. | correct single |
| v1-p2-b-w0i0 | Ben takes the saw, Ravi takes the level. | Ravi takes the level. | correct single |

The candidate repaired 3/3 observations of the two named problems and gave the correct sole assignment on 6/6 historical tool-library failures including the sibling. Comparing the new all-wording semantic rubric with the old archived grades relabeled 0/96 baseline observations. Across the 96 additional permutations and matched deletions on previously opened records that had no Step 35 score, the candidate also rescued 7 replies and lost 2. These are distinct from the 96 archive-replay checks. The archive-regression table lists the originally measured cases. [Tool-library replies](../score/out/tool-library.csv) · [Archive regression](../score/out/archive-regression.csv) · [Token replay](../audit/historical-replay.csv)

The two regressions both occurred on the print-room record under a newly constructed no-list question. The stock reader named Leah. The candidate answered “The equipment clerk takes the roller” and “The equipment clerk takes the ruler.” The clerk issued the equipment to Leah. These were the candidate's only two errors across all 272 cases. They make records that name both the issuer and the recipient a priority for the independent confirmation.

For the saw record and its revised mallet assignment, changing the worker order alone repaired the stock response with item order held fixed. Changing only the item order left an incorrect stock answer at both revisions. That isolates an order effect for this record; the fresh panel determines whether the proposed instruction transfers.

## How did it do on new records?

| Fresh question | Correct replies, stock → candidate (of 16) | Pairs, stock → candidate (of 8) | Replies rescued | Previously correct replies lost |
| --- | --- | --- | --- | --- |
| Original worker + item order | 14 → 16 | 7 → 8 | 2 | 0 |
| Item order reversed | 14 → 16 | 7 → 8 | 2 | 0 |
| Worker order reversed | 13 → 16 | 6 → 8 | 3 | 0 |
| Both orders reversed | 13 → 16 | 6 → 8 | 3 | 0 |
| Candidate sentences deleted | 13 → 16 | 6 → 8 | 3 | 0 |

67/80 individual responses passed under the original instruction, and 80/80 under the candidate. These observations represent eight independent document pairs. Wording variants are repeated measures of the same assignment. The candidate preserved every correct fresh individual reply.

The three newly complete documents were the bike shop, community radio and lighting team. On the bike-shop record the stock reader assigned the helmet to Ari, who signed as supervisor. The candidate assigned it to Tess, the courier specified in the source. It also repaired three replies when the choices were deleted. On these eight new pairs the improvement extended to producing the supported fact without a list.

| Document | Stock, all four orders | Candidate, all four orders | Stock missed side/order | Candidate missed side/order |
| --- | --- | --- | --- | --- |
| archive scanning cart | pass | pass | — | — |
| bakery equipment loan | pass | pass | — | — |
| bike shop courier | miss | pass | a/w0i0 b/w0i0 a/w0i1 b/w0i1 | — |
| community radio kit | miss | pass | a/w1i0 b/w1i0 a/w1i1 | — |
| kiln room dispatch | pass | pass | — | — |
| lighting team collection | miss | pass | a/w1i0 a/w1i1 b/w1i1 | — |
| potting bench issue | pass | pass | — | — |
| theatre wardrobe pickup | pass | pass | — | — |

The order codes in the detailed table give worker order first, item order second: zero denotes the original ordering, one the reverse. For each document the worker stays the same and the object changes with the record ID. The original worker position is balanced 4/4 across fresh documents. Correct item positions are distributed 5/6/5 across the 16 IDs. Some sources explicitly name an unassigned worker or item. The matched no-list question deletes just the two sentences listing options. Previously archived no-list questions have different wording and are analyzed separately. Full failures retain all emitted tokens and original text. [Failures in full](../score/out/failures.csv) · [All scored replies](../score/out/scored.csv) · [Crossed-order effects](../score/out/order-effects.csv) · [Pair results by cohort](../score/out/pair-results.csv) · [Per-document results](../audit/fresh-document-detail.csv)

## Latency and response length

| Warmed fresh comparison | Stock median | Candidate median | Median paired change | p10–p90 paired change |
| --- | --- | --- | --- | --- |
| Time to first selected token | 503.86 ms | 678.74 ms | 175.48 ms | 163.9 to 192.45 ms |
| Time to complete answer | 586.75 ms | 764.55 ms | 176.29 ms | 164.24 to 199.19 ms |

| Token count including a natural stop if emitted | Stock median (p10–p90) | Candidate median (p10–p90) |
| --- | --- | --- |
| Input | 117 (99.8–123.3) | 163 (145.8–169.3) |
| Output | 7 (6–8) | 7 (6–8) |

The candidate added exactly 46 input tokens in every comparison. Time to first token increased on all 80 fresh cases; complete-answer time increased on 79. These are 80 within-request pairs in a warmed resident JVM on the M4 Max, with 40 stock-first and 40 candidate-first. The median completion difference was 174.52 ms with stock first and 179.68 ms with candidate first. Timings start before exact-ID lookup and include prompt construction, tokenization, a fresh KV session, packed-model prefill and first-token selection. Completion includes autoregressive decoding through stop or cap and conversion to output text. Network or UI delivery is outside these measurements. Each reader supplies one output per question, with all additional instruction tokens charged. [All paired timings](../audit/latency-pairs.csv) · [Latency and token distributions](../audit/costs.json)

## What ran

The only reader change was to append the following instruction to the Step 35 system message. The complete source record and user question stayed byte-identical within each pair.

> Use the record as the evidence for the assignment. The names and items in the question are possibilities. Identify the worker the record assigns and the item that worker takes. Reply with one sentence in the form “WORKER takes ITEM.”

The M4 Max issued 544 single-session, unconstrained greedy generations across 272 distinct cases. Each had a 32-token cap; actual stop counts were {'eog': 544}. A separate CPU tokenizer prepared the full token sequences before the run. Every actual rendered prompt, token, record ID, source digest and revision was checked against that reference. The frozen scorer evaluated the entire reply on every wording and accepted accurate paraphrases. It used 103 unique blinded semantic cards, with 36 requiring manual classification. The store, weights and packaged backend are pinned to Step 35. The experiment used two sequential JVMs under the shared GPU lock. The eight reserved learning pairs stayed sealed. No adapter was trained or successor evaluated.

[Frozen protocol](../control/protocol.md) · [All frozen prompts and token sequences](../control/prompt-catalog.jsonl) · [Fixture checks](../data/checks.json) · [Grade and decision](../score/out/verdict.json) · [Execution receipts](../runs/stages.jsonl)

# NNJava Step 35 · Exact-ID retrieval through the application path

**Step 35 fell short of full pilot qualification.** Exact-ID routing passed. On the eight new product pairs, lookup solved **23/24** pair-and-wording conditions, including **8/8** with the candidate choices removed. With no source, the same reader solved **0/24**. One condition requires two conflicting sibling IDs to receive their correct worker and object, each in a freely generated answer ending naturally.

## Factual result

| Cohort | Evidence route | Listed | Reversed list | No candidates | All |
| --- | --- | --- | --- | --- | --- |
| open | Direct source | 4/4 | 4/4 | 4/4 | 12/12 |
| open | Lookup by ID | 4/4 | 4/4 | 4/4 | 12/12 |
| open | ID alone | 0/4 | 0/4 | 0/4 | 0/12 |
| fresh | Direct source | 7/8 | 8/8 | 8/8 | 23/24 |
| fresh | Lookup by ID | 7/8 | 8/8 | 8/8 | 23/24 |
| fresh | ID alone | 0/8 | 0/8 | 0/8 | 0/24 |

The fresh lookup reader missed the following replies. The per-record ledger retains all denominators and the corresponding direct arm.

| Request | Expected worker and object | Actual free reply | Stop | Attribution |
| --- | --- | --- | --- | --- |
| p2-a-listed | ravi / saw | Ben takes the level. | eog | reader |
| p2-b-listed | ravi / level | Ben takes the saw, Ravi takes the level. | eog | reader |

The four open pairs check continuity with Step 34. Both the direct prompt token sequence and complete greedy output and stop reproduced the archived Step 34 result for **24/24 requests**. The eight fresh pairs use new opaque identifiers and different product records. The wordings repeat the same eight facts-and-counterfacts; the 24 conditions are correlated. The eight reserved learning pairs stayed sealed. The explicit grading accepts correct assignment wording under the frozen rubric; the full-sequence parity check between routes separately requires exact output tokens. [Per-record answers](../score/out/per-record.csv) · [Paired results](../score/out/per-pair.csv) · [Score by condition](../score/out/summary.csv) · [Historical replay](../audit/historical.csv)

The original tool-library list prompted “Ben takes the level” for the saw record and two assignments for its sibling. After the update, the reader answered “Ben takes the saw, Ravi takes the mallet.” That reply contains the newly stored fact and an invented second assignment. Both direct and lookup generated the same tokens. Reversing the list or omitting it recovered both correct answers, before and after updating. The score keeps this condition in the denominator. Across the original fresh questions, source lookup rescued 39 of 48 individual replies over ID alone and spoiled none. I would retain the exact-ID path as a research baseline and direct the next test toward whether the reader can give a single supported assignment when a question lists other workers and items. New records would provide an independent test.

## Routing and persistence

A caller supplied one ID and a question. The research application used an exact disk lookup keyed by ID, loaded the stored revision and UTF-8 source, and invoked NNJava's packaged Metal reader. Fresh sessions began with empty KV. Another arm received the intended source from a separate in-memory manifest. Both passed through the same prompt builder. We compared every actual prompt token before model evaluation and every greedy output token and stop afterward.

| Phase | Paired known requests | Matched record, prompt tokens, output tokens and stop |
| --- | --- | --- |
| baseline | 72 | 72 |
| live-update | 12 | 12 |
| reopened | 12 | 12 |
| warmup | 8 | 8 |
| warm | 48 | 48 |

There were **152/152** passing known direct/lookup pairs including warmups and repeated timing requests. The unknown ID returned the explicit missing-record result without invoking the reader **3/3** times. The completed disk store contained 24 records; an independent decoder verified every final ID, revision and source byte against the direct manifest. [Routing by request](../audit/routing.csv) · [Missing-ID receipts](../audit/unknown.csv) · [Physical store verification](../audit/final-store.json)

Two preselected records changed under the same IDs. Here are their no-list replies. The unchanged siblings and all three wordings were also checked. Lookup passed **5/6** factual pair conditions after the live update and **5/6** after closing and reopening both store and model.

| Record | ID | Worker | Required object | Original answer | After update | After restart |
| --- | --- | --- | --- | --- | --- | --- |
| tool library pickup | PX35-03FC5692B148 | ravi | saw → mallet | Ravi is responsible and he takes the saw. | Ravi is responsible for picking up the mallet. | Ravi is responsible for picking up the mallet. |
| mobile repair checkout | PX35-45CD018A7B9E | omar | gauge → drill | Omar is responsible and he takes the gauge. | Omar is responsible and he takes the drill. | Omar is responsible and he takes the drill. |

The deliberate sibling-text diagnostic kept the caller's ID fixed. Its intended assignment was **nia / tripod**. We supplied **nia / lantern** and the model generated “Nia is responsible for the lantern.” (stop: eog). The diagnostic was excluded from product scoring. [Diagnostic evidence](../score/out/sibling-control.json) · [Factual decision](../score/out/factual-verdict.json)

## Cost on the M4 Max

| Measurement, 48 pairs | Median | p10 | p90 |
| --- | --- | --- | --- |
| Direct time to first token | 482.480 ms | 476.099 ms | 493.154 ms |
| Lookup time to first token | 483.537 ms | 477.114 ms | 495.026 ms |
| Paired difference, lookup minus direct | 0.488 ms | -3.384 ms | 5.713 ms |
| Lookup operation alone | 141.188 µs | 122.946 µs | 422.696 µs |

The paired median was **0.334 ms** when direct ran first and **0.501 ms** when lookup ran first, 24 pairs each. Eight warmup pairs preceded measurement. These paired differences include the variation of two full model calls. The separate lookup timer measures the synchronous read on its own. The store had already been accessed, so file contents could reside in the macOS filesystem cache.

Time to first token runs from the local request timer through prompt construction, tokenization, opening a fresh session, packed-model prefill and greedy selection of the first token. The reference arm starts with its source supplied. Network delivery, scoring, evidence hashing and prefix preparation for the independent observer are outside those timers. Both timed arms continue to a natural stop or the fixed 32-token limit. [All timing pairs](../audit/latency-pairs.csv) · [Medians and spread](../audit/latency.json)

| JVM lifecycle | Store open, ms | Model open, s |
| --- | --- | --- |
| ingest | 0.388 | 13.640 |
| baseline | 0.409 | 13.703 |
| reopened | 0.576 | 14.031 |
| warm | 0.475 | 13.948 |

The four JVMs executed sequentially under the standard GPU lock. The hardware run took **283.3 seconds**. Model and store opening figures cover the respective operations, not total process startup. This pilot tests process restart with ordinary filesystem persistence and exact IDs. It measures neither power-loss recovery nor a serving system under concurrent load.

## Scope and handoff

This implementation lives on an NNJava research branch based on `77939133`. The lookup is a local, single-writer exact-ID prototype backed by a directory of records. The checkpoint was Llama 3.1 8B Instruct Q4_K_M on an M4 Max with 128 GB unified memory. It used the same model weights and ordinary decoder as Step 34. This establishes the measured scope for source-backed answering. Persistent learning and selecting improved learning rules remain separate research questions. [Frozen protocol](../control/protocol.md) · [Input hashes](../control/freeze.json) · [Audit decision](../audit/decision.json) · [App and store notes](../app/README.md)

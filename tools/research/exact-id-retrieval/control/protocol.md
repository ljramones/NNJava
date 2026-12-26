# Step 35 · Endpoint and timing protocol

Use NNJava commit 7793913333617a287f1303ae037e04a7e005db08 and the Step 34 packed checkpoint, packaged Metal inference runtime, tokenizer, ordinary greedy decoder and 32-token cap. Record actual generation and EOG. Run all native stages sequentially under the shared DynamisGPU benchmark lock on the M4 Max. There is no model fitting. The eight reserved learning pairs are outside this experiment.

## Questions and controls

The two cohorts are the four open Step 34 document pairs and eight newly authored product pairs with different identifiers. Both siblings live in the same store. For every ID, run the same question with candidates, with their order reversed, and without candidates. Use separate one-ID sessions with empty KV. Native inputs for the lookup request are ID and question only. Ingestion is separate. The direct control uses its own manifest of intended records. Check full token sequences against the constructed direct prompt before generation. Score natural-stop free responses under the fixed rubric, retaining the explicit records for any failure. The ID-only baseline uses the same reader and omits the evidence. Step 34's 24 historical full prompt sequences, complete answers and stops serve as an external replay anchor on the open cohort.

Update p2-a and p7-b without changing their IDs. The expected source revision, text and digest must change for those records alone. For both sides of those pairs rerun every question after the live update and after closing and reopening the store and model. Compare against the independent expected record at the corresponding revision. Exercise an absent ID before and after updates and check for zero model calls. Deliberately pair p1-a/no_list with its sibling's text, hold the question and requested ID fixed, and score the reply against both sides as a diagnostic.

## Decisions

Routing passes only if every tested known lookup returns the intended record, revision and source digest; the full prompt IDs, emitted tokens and stop match direct; and the unknown route invokes no model. Check update routing and restart explicitly. A fresh factual condition requires two correct sibling assignments and a natural stop on each. Full task success on the pilot requires 24/24 fresh conditions, including 8/8 no-list, plus the update checks. Report routing, reader performance and historical replay separately. An incorrect assignment shared by direct and lookup remains in the denominator. There is one frozen run; subsequent use of these fixtures is regression testing.

## Costs

In a warmed JVM after the updates, discard eight complete direct/lookup warm-up pairs and measure 48 paired requests, one per fresh ID and wording. Balance and alternate which route runs first. Keep independent correctness checks and reference preparation outside the measured API path wherever possible. Time request entry through selection of the first generated token, including lookup on that arm, prompt construction/tokenization, creation of a fresh session and model prefill. Also record actual lookup alone and each model/store opening separately. Report medians for direct, lookup, and the within-request difference, measured pair count, and variation by order. The latency sample has no preregistered speed threshold.

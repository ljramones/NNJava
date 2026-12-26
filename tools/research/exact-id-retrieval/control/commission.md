# NNJava Step 35 · Can one ID reliably retrieve the evidence needed to answer?

Run a bounded local M4 Max experiment from NNJava `research/step34-single-id-distillation` at `77939133`. Step 34 supplied the correct source directly and solved all 12 held-out conditions on four document pairs. Qualify the missing step in the application path. A caller provides one record ID and a question. NNJava retrieves the current record and answers from it after a restart.

## Build the smallest end-to-end path

Use the existing record lookup and packaged generation API where available. Otherwise add a small disk-backed exact-ID lookup in the research checkout. Store the source text and revision for each ID. Keep both conflicting siblings in the same store. Close and reopen the store and model before cold evaluation. The request contains only the ID and question. Store ingestion receives the source records. The scorer alone receives the assignment keys. Record each requested ID, returned ID, revision, source digest and prompt-token digest so a failure can be traced. Use the frozen model and ordinary greedy decoding.

## Compare three routes

1. **Direct source.** The harness supplies the intended record from an independent fixture manifest. Replay Step 34 on its four open pairs. Check the inherited prompt tokens, emitted answers and natural stops.
2. **Exact lookup.** Obtain the source through the request path. Use the same prompt builder and generation settings as the direct route. Compare the full prompt token sequences before decoding, then the answer tokens and stops.
3. **ID alone.** Run the same frozen model and questions with the source omitted. Score the answers to establish how much supplying the record contributes.

Freeze the protocol, scorer and fixtures before the first scored run. Use the four open pairs for replay and eight newly authored product-test pairs in a separate ID namespace. Include shared worker names, conflicting objects and opaque IDs. Keep the existing eight reserved *learning* pairs sealed. Test a held-out listed question, its list reversal, and an independently worded question with no candidates. Start each answer with an empty KV cache. Count both sides of a pair and a natural stop for a pass. Report each condition and both cohorts separately.

## Exercise changes the application must handle

For two preselected fresh pairs, update one record under its existing ID while keeping its sibling fixed. Ask again after the update and after reopening the store. Verify the new source and unchanged sibling against the independent manifest. For an unknown ID, return an explicit missing-record result without invoking generation. Include a diagnostic request that deliberately supplies the sibling’s text to the reader, with the requested ID unchanged. Report whether the answer follows the supplied text. Exclude this intentional mismatch from the lookup score.

## Decision and cost

Report routing and answering separately. Exact lookup passes if every known request returns the intended ID, revision and source, unknown IDs take the missing-record path, and all prompt tokens, greedy outputs and stops match the direct route, including after updates. Separately report absolute factual success of the direct and lookup routes on all 24 fresh pair-and-wording conditions, including the eight no-list conditions. Claim full task success on this pilot only if every one passes and the update checks pass. If they match and both miss an assignment, classify that as a reader failure. Keep any failures in the denominator.

Interleave warmed direct and lookup requests under the M4 benchmark lock. Report measured lookup time and paired end-to-end time to first token, with sample counts and medians. Record store reopening and model startup separately. Return the branch and commit, per-record scores, latency measurements and a compact replay packet. This pilot can qualify source-backed recall for exact IDs. A future learning trial needs a persistent learner that answers from one ID with the candidates removed and preserves earlier assignments at a matched teaching cost.

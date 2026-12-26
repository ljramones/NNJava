# NNJava Step 36 · Can the reader give one supported assignment when the question lists alternatives?

Run one product-reader experiment on Larry’s M4 Max from local NNJava `research/step35-exact-id-retrieval` at `15c2e4aa`. Use the Step 35 store, frozen checkpoint, tokenizer, packaged reader and greedy generation. Keep exact-ID retrieval as the baseline. This run changes the reader instruction only. Preserve the production parent and the eight reserved learning pairs.

## Start with the two different failures

Replay the tool-library records at both revisions. Verify the original saw record gives “Ben takes the level.” Verify the amended mallet record gives “Ben takes the saw, Ravi takes the mallet.” Check the unchanged level sibling under both revisions. Replay the archived reversed and no-list answers. Compare prompt tokens, output tokens and stops with Step 35. The listed question already requests one assignment and already includes mallet.

## Freeze the comparison before testing

Use two single-call readers. The baseline uses the unchanged Step 35 prompt. The candidate retains that prompt and appends one fixed instruction to the system message:

> Use the record as the evidence for the assignment. The names and items in the question are possibilities. Identify the worker the record assigns and the item that worker takes. Reply with one sentence in the form “WORKER takes ITEM.”

Pass the complete original user question and retrieved source to both arms. Use ordinary unconstrained greedy generation, an empty KV cache, the same 32-token limit and the same natural stop. Retain every generated token. Score the entire reply. Give each reader one attempt with no correction or postprocessing. Keep the worker and item keys outside inference.

For each sibling pair, hold the source and the question stem fixed. Render four listed questions by independently crossing the original and reversed worker order with the original and reversed item order. Add a fifth version by deleting just the candidate-list sentences from the same question. This tests the effect of displaying the choices with the rest of the text fixed. Separately retain the archived independently phrased no-list questions as regression checks. All these questions ask for the one assignment recorded for that ID.

## Replicate on new records

Use the Step 35 records for replay and regression. Author eight new product pairs under fresh IDs and freeze their records, questions, answers and scoring rules before inspecting candidate outputs. Give the siblings the same worker and different objects. Balance the correct worker’s starting position and vary the correct item’s position. Include plausible distractors and some sources that mention an unassigned person or item. The correct assignment must be explicit and unique. Keep the inspected tool-library examples outside the new cohort.

Use blind semantic scoring for every wording. A reply passes when it asserts exactly one assignment, gives the supported worker and object, and stops naturally. Accept a correct paraphrase. Record a single wrong assignment separately from a correct assignment accompanied by an invented second one. Retain refusals and capped replies. For each contrast, report newly correct and newly wrong replies, complete sibling pairs per wording, and how many independent documents pass all four listed orders. Repeated permutations of a document count as one document in that last measure.

## Make the decision

Recommend the candidate for broader product testing only if it repairs both tool-library failure types, preserves every previously correct archived reply’s factual grade, and solves more fresh documents across all four listed orders than baseline, with zero previously correct fresh replies lost, including the matched no-list control. If both readers solve all fresh documents, report the ceiling and keep the existing reader. A historical repair alone cannot decide adoption. A missed gate closes this instruction trial without a prompt sweep.

Interleave arms under the local benchmark lock. Report prompt and output lengths, paired time to first token and paired time to complete answer, with sample counts. Timing includes the extra instruction. Return the branch, commit, frozen prompts, failures in full, document-level decisions and compact replay packet. No training or successor selection is part of this experiment.

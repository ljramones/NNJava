# Step 30 · Can a clearer question recover a learned assignment?

**Close the wording investigation and keep the parent.** Clearer requests let the primary adapter name the right worker on all 32 closed-book replies across the two clear questions and their candidate-order reversals. It still gave the same object for the two different record IDs in **15 of the 16 document-by-wording comparisons**. Only the observatory pair was rescued, and only by appending the one-assignment instruction while keeping the original list order. **Zero of four documents** met the frozen criterion for an adapter-specific recovery across both clear wordings and both orders.

## The model with the document answered the same questions

The source-conditioned teacher gave two explicit assignments in each of its eight original unseen answers and failed the strict pair test on all four documents. With an explicit request for one assignment it solved **all four documents under each clear condition**, 32/32 individual replies. The teacher and students used the same frozen model, prompt wrapper, greedy decoding and output cap. Only the teacher received the source document. This makes the wording a real part of the Step 29 failure. It also shows exactly what remained difficult when the document was removed.

| Question | Parent, complete pairs | Primary joint B/A, complete pairs | Primary, correct worker | Primary, correct object | Primary, same object for both IDs | Source teacher, complete pairs |
|---|---:|---:|---:|---:|---:|---:|
| Teaching anchor | 0/4 | 3/4 | 8/8 | 7/8 | 1/4 | 4/4 |
| Original unseen anchor | 0/4 | 0/4 | 3/8 | 1/8 | 1/4 | 0/4 |
| Original plus explicit one-assignment instruction | 0/4 | 1/4 | 8/8 | 5/8 | 3/4 | 4/4 |
| Same instruction, both lists reversed | 0/4 | 0/4 | 8/8 | 4/8 | 4/4 | 4/4 |
| Independently phrased single assignment | 0/4 | 0/4 | 8/8 | 4/8 | 4/4 | 4/4 |
| Independent wording, both lists reversed | 0/4 | 0/4 | 8/8 | 4/8 | 4/4 | 4/4 |

A complete pair requires two distinct correct assignments, each generated freely for its own ID. The “same object” count uses the original strict extractor and requires one identifiable object for each sibling. On ambiguous answers that extractor can return no unique object, so the low number on the original wording cannot establish successful binding. Joint B/A denotes one saved schedule that differed in how examples and token positions entered each optimizer step. This inference-only study used it because it had solved three teaching pairs. It does not establish a general advantage of ordering B first.

## What happened on each document

The following entries give the object chosen for ID A and ID B by the primary adapter. The worker was correct for both IDs in every cell shown. Candidates and their order were the same between the two siblings within a cell.

| Document | Correct A / B | Minimal addition | Minimal, reversed | Independent | Independent, reversed |
|---|---|---|---|---|---|
| Observatory, Mira | filter / prism | **filter / prism** | prism / prism | prism / prism | prism / prism |
| Marionette bench, Iris | spool / ribbon | ribbon / ribbon | spool / spool | ribbon / ribbon | ribbon / ribbon |
| Bookbindery, Cora | needle / brush | needle / needle | brush / brush | needle / needle | needle / needle |
| Map archive, Evan | atlas / folio | atlas / atlas | atlas / atlas | atlas / atlas | atlas / atlas |

At the observatory, the minimal addition produced “NAME: Mira / ITEM: Filter” for A and “NAME: Mira / ITEM: Prism” for B. Reversing the candidate lists turned both answers into “Mira takes the prism.” On the marionette bench and at the bookbindery, reversing the lists in the minimal question switched *both* siblings to the other object. Since the worker and object lists were reversed together, this comparison measures sensitivity to the combined presentation.

On the minimal question, reversing the lists changed the chosen object in 5/8 primary-adapter replies. On the independent question, reversing the lists changed the object in 0/8. Thus list order explains the fragility of one rescue, while stable same-object answers persisted even without an order effect.

The matched parent solved zero complete pairs in every condition. Each of the three other trained schedules also solved zero pairs on all four clear conditions. Thus the single observatory rescue is a measured, adapter-specific gain in one setting. It failed all three checks on its robustness. Across the clear questions the primary adapter got 32/32 workers and 17/32 objects right. The parent got 17/32 workers right. All 32 clear replies from that adapter asserted a single assignment, compared with 3/8 on the original unseen wording. Across all four trained schedules the siblings were given the same unique object in 63/64 clear document-by-condition comparisons. The worker was shared by the two siblings, so the adapter could succeed there without using the ID to distinguish them.

## Decision and next experiment

The four documents support two conclusions. The old question invited answers that exceeded the required format. Even once the format was clear, the adapter usually failed to use the record ID to select its object. The study used four already-taught documents and one frozen checkpoint. It provides no estimate of transfer to new records.

**For the next training experiment**, compare the existing head with a matched version that explicitly rewards the correct *complete object* over the sibling’s object, separately for each ID. Reuse the same starts, records, teacher information, optimizer steps and factual-position budget. Charge any extra scoring of the two possible object continuations to the compute comparison. Use singular held-out wording, keep candidate-order reversal, and score both freely generated assignments after restart. Whole-object log probabilities at a supplied prefix can diagnose the mechanism. A candidate earns advancement by a consistent increase in correct complete pairs on fresh development documents. The successor search remains paused.

## Reproduction

All 16 trained adapters and the untouched parent matched their Step 29 SHA-256 identities before and after inference. Each question opened a fresh KV session with a 32-token response cap. All 80 historical responses matched their prior 951 emitted tokens, and all 1,902 frozen and adapted full-vocabulary vector hashes matched. The native phase then made 160 closed-book clear responses and 48 source-conditioned controls. All 208 ended naturally. The five cap-limited responses on the historical anchors remained in scoring. A single M4 benchmark lock covered both JVMs; both returned zero. No optimizer steps ran, and the Step 25, 27 and 28 reserved panels stayed sealed.

For actual A/B answer text, expected assignments, asserted relations, strict field scores and stop reasons see the paired-answer CSV. Two blind readings of the 66 distinct, ID-redacted outputs agreed on the actual positive relations for all 66. One incomplete reply was classified as indeterminate after a disagreement over how to describe the absence of an asserted relation. This secondary judgment had no effect on any primary pair score. The compact packet also includes the frozen wording, blind scoring cards, checkpoint identities, original hashes, transition ledgers and standalone verification code. [All 144 paired answers](pair-answers.csv)

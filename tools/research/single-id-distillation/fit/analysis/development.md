# Step 34 teaching signal and student training

This development appendix covers d1, d2, d3, d4. The document-level decision for both fresh phrasings and reversed lists is in the scoring report.

## What the students received

For each record, the frozen source reader generated one complete teaching answer. The source gate required both factual assignments and natural end-of-generation. Each source-backed distribution at a generated position was averaged, probability by probability, with a closed-book distribution from that document’s frozen preference teacher. The ordinary arm used one record ID. The amplified arm combined the teacher logits from both IDs at the same target prefix. Both students saw only their own ID as input, throughout training and evaluation. Each student minimized the arithmetic mean of two full-vocabulary KL losses, one against the source and one against its respective teacher. The mean of those two reference distributions determined its gradient at every answer position, including the stop.

At each first object piece below, the opening agrees with the source’s natural generation and the teacher path. The first pair of probabilities shows the closed-book teacher alone. The second shows the actual student target after averaging with the source. Each probability is for the gold token.

| Record | Verified answer | Source | Ordinary → amplified teacher | Ordinary → amplified student target |
|---|---|---|---|---|
| d1a | Mira takes the filter. | 0.99978 | 0.561 → 0.633 | 0.781 → 0.816 |
| d1b | Mira takes the prism. | 0.99975 | 0.475 → 0.549 | 0.737 → 0.774 |
| d2a | Iris takes the spool. | 0.99997 | 0.475 → 0.544 | 0.738 → 0.772 |
| d2b | Iris takes the ribbon. | 0.99995 | 0.558 → 0.625 | 0.779 → 0.812 |
| d3a | Cora takes the needle. | 0.99997 | 0.471 → 0.675 | 0.735 → 0.837 |
| d3b | Cora takes the brush. | 0.99970 | 0.631 → 0.800 | 0.816 → 0.900 |
| d4a | Evan takes the atlas. | 0.99883 | 0.229 → 0.339 | 0.614 → 0.669 |
| d4b | Evan takes the folio. | 0.99945 | 0.815 → 0.884 | 0.907 → 0.942 |

The amplified target increased gold-token probability in 8/8 measured records at the object choice. The median paired difference was +3.65 percentage points (range +3.33 to +10.19).

In 8/8 records the correct piece already had a strict majority of probability under both student targets. In those records the amplification changed the strength of the training preference while preserving which token ranked first.

Across the entire natural answer path, including punctuation and stop, the product of the effective target probabilities rose in 5/8 records. The per-position ledger shows which other tokens lost probability. These are training-target probabilities conditioned on the verified prefix. Cold predictions below are observed generations.

## Matched work

All four student fits began with identical checkpoint bytes. The teacher and students used different initialization seeds. A/B and B/A are separate 96-update runs that reverse which record is taught first. In each run, each record received its entire verified answer 48 times. A/B and B/A results are therefore paired within order.

| Document | Source correct | Student fits | Positions per student | Source preflight (s) | Training process (s) |
|---|---|---|---|---|---|
| d1 | 2/2 | 4 | 672 | 15.33 | 28.38 |
| d2 | 2/2 | 4 | 720 | 15.26 | 30.05 |
| d3 | 2/2 | 4 | 672 | 14.52 | 27.22 |
| d4 | 2/2 | 4 | 720 | 14.33 | 30.18 |

The mean of the two KL losses on each record’s supervised path decreased from its first to last pre-update measurement in 32/32 arm/order/side combinations. Each KL uses its own arm’s targets. Cold responses determine whether those changes recovered a freely generated assignment.

## Cold generation on the teaching wording

Entries count documents on which both generated paths exactly matched their own source reader, including stop. This diagnostic is stricter about surface text and easier about wording than the primary gate.

| Arm | Order | Checkpoint | Both generated sequences matched |
|---|---|---|---|
| initial | shared | 0 | 0/4 |
| ordinary | AB | 48 | 0/4 |
| ordinary | BA | 48 | 0/4 |
| fivefold | AB | 48 | 0/4 |
| fivefold | BA | 48 | 1/4 |
| ordinary | AB | 96 | 1/4 |
| ordinary | BA | 96 | 0/4 |
| fivefold | AB | 96 | 1/4 |
| fivefold | BA | 96 | 0/4 |
| teacher1 | shared | 96 | 0/4 |
| teacher5 | shared | 96 | 3/4 |

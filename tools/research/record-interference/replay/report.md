# Step 29 replay of the bell-foundry assignment

The original adapter and all 1,152 on-policy training positions reproduced on the M4 Max. Every frozen-base, source-teacher and adapted-student full-vocabulary logit digest matched the archived Step 28 run. Reversing the two records started from the identical adapter and generated new rollouts.

## The 48-update fork

A is the clapper record. B is the cradle record. Both probes supply the same opening, “Ada takes the”. A positive margin favors the token ` cl` over ` cr`. The log probabilities score the complete two-token object at that prefix. The argmax column gives the unrestricted next token.

| Order | State | ID | ` cl` logit | ` cr` logit | Margin | log P(clapper) | log P(cradle) | Argmax | Other pieces above both |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| AB | 48, no update | A | 25.3326 | 25.4030 | -0.0704 | -2.3734 | -0.6589 | ` cr` | none |
| AB | 48, no update | B | 25.2551 | 25.3040 | -0.0489 | -2.4976 | -0.6693 | ` cr` | none |
| AB | 49, teach A | A | 25.4050 | 25.4021 | +0.0029 | -2.6174 | -0.6949 | ` cl` | none |
| AB | 49, teach A | B | 25.3272 | 25.3031 | +0.0241 | -2.7572 | -0.7057 | ` cl` | none |
| AB | 49, teach B | A | 25.3307 | 25.5394 | -0.2087 | -2.6382 | -0.5946 | ` cr` | none |
| AB | 49, teach B | B | 25.2531 | 25.4398 | -0.1867 | -2.7719 | -0.6045 | ` cr` | none |
| BA | 48, no update | A | 25.1729 | 25.0694 | +0.1035 | -0.8714 | -0.7591 | ` cl` | none |
| BA | 48, no update | B | 25.0963 | 24.9726 | +0.1236 | -0.8953 | -0.7700 | ` cl` | none |
| BA | 49, teach A | A | 25.2070 | 24.9269 | +0.2801 | -0.6504 | -0.8458 | ` cl` | none |
| BA | 49, teach A | B | 25.1301 | 24.8310 | +0.2991 | -0.6564 | -0.8568 | ` cl` | none |
| BA | 49, teach B | A | 25.1459 | 25.0562 | +0.0897 | -0.7688 | -0.7417 | ` cl` | none |
| BA | 49, teach B | B | 25.0694 | 24.9596 | +0.1098 | -0.7786 | -0.7523 | ` cl` | none |

The original midpoint and both counterfactuals include Adam’s first moments, second moments and step count. Each scheduled update produced the same result in its fork and the uninterrupted run. The unchanged copy reproduced both records exactly. At the original midpoint, B’s top token was ` cr`; after one A update, B’s top token became ` cl`. Both matched the two archived full-vocabulary outputs. The diagnostic log probabilities exclude punctuation and the end-of-generation token. See the cold-generation ledger for answers produced without the supplied opening.

## How often each update helped

For the margin outcome, improvement means a shift toward the record’s correct object relative to its sibling. For the probability outcome, improvement means a higher probability of the complete correct object under the full vocabulary. Each row represents 96 updates. The two measures can disagree.

| Order | Measure | Taught helped, sibling hurt | Taught hurt, sibling helped | Both helped | Both hurt | Ties |
|---|---|---:|---:|---:|---:|---:|
| AB | Correct first-token margin | 80 | 16 | 0 | 0 | 0 |
| AB | Complete correct-object log probability | 44 | 10 | 10 | 32 | 0 |
| BA | Correct first-token margin | 86 | 9 | 0 | 0 | 1 |
| BA | Complete correct-object log probability | 65 | 10 | 8 | 13 | 0 |

Across all 97 recorded main states in each order, the clapper record’s margin was always *below* the cradle record’s margin. Across both orders, A minus B stayed between −0.0292 and −0.0178 logits. Neither schedule reached a state where both records favored their correct first piece or both favored their correct full object over the alternative. On this bell pair, changing the presentation order altered the drift while leaving the incorrect relative ordering at the first piece intact.

## Optimizer diagnostic

Each update that reduced both margins or both correct-object probabilities was rerun on its exact pre-update parameters and gradient with Adam’s moments and step count reset. This intervention changes update magnitude as well as history. The training loss below uses the same 12 student-generated histories before and after each update.

| Order | Adverse steps checked | Both margins worse, ordinary / reset | Both object probabilities worse, ordinary / reset | Mean local KL improved, ordinary / reset |
|---|---:|---:|---:|---:|
| AB | 32 | 0 / 0 | 32 / 3 | 21 / 31 |
| BA | 13 | 0 / 0 | 13 / 0 | 9 / 11 |

## Work, replay and hashes

Both orders ran 96 updates on their main trajectories and two one-update midpoint counterfactuals each (196 updates total). Each update consumed 12 adapted-student and 12 source-teacher distributions. The cache served 2,352 loss positions per side across training. Read-only diagnostics made 1,470 additional adapted-head evaluations for the object and 1,080 for local training-loss checks. Fresh-moment diagnostic steps are additional work and appear in the table above.

| Frozen NNJava forward | Physical prefills | Prefill input tokens | Physical one-token decodes | Cached prefix requests | Cache hits | Independently recomputed logit hashes checked |
|---|---:|---:|---:|---:|---:|---:|
| student | 94 | 7192 | 653 | 3824 | 3730 | 647 |
| teacher | 98 | 10782 | 653 | 2352 | 2254 | 653 |

A single JVM process ran for 141.1 seconds. Its reported peak memory footprint was 6.85 GiB. Reopening the two student probe prefixes produced the identical hidden values and frozen logits.

| Adapter | SHA-256 |
|---|---|
| start.bin | `2dd5cf1297966e9a92bc195042e59b6d98776250718dea61476e8f8290f20778` |
| midpoint.bin | `ec8372a33d48de251a4d0ca2145b93574ff77ed4289d468b19f8b4ffbbb7fe2a` |
| adapter.bin | `51990b5183288a8ecde49833ffc40aa637ad1abd70d9b945b44207e576bafd10` |

`reference/` contains the input jobs, archived training hashes and corresponding midpoint tokens. `results/training.tsv` logs the new rollouts. `results/margins.tsv` contains logits and both complete-object probabilities at every state. `results/changes.tsv` compares consecutive updates. `results/injury.tsv` retains the selected fresh-moment checks. `results/states.tsv` contains adapter and optimizer-state hashes. Raw 128,256-float logits and local adapter snapshots are optional for the compact packet. Run `python3 -B verify.py .` in this directory to recalculate the results. With the optional binary data present, this also independently checks the raw first-token logits, ranks, normalizer and adapter hashes.

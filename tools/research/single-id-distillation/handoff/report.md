# Step 34 · Does paired teaching survive ordinary single-ID recall?

**Keep the parent, close this fivefold output-head distillation trial and leave recursive self-improvement paused.** The fivefold student and the ordinary student each solved **0/4 development documents** in both A/B and B/A teaching order. The rule for opening the eight reserved documents required at least one net gain in each order. All eight remain sealed. The decision covers four previously studied documents and one frozen recipe.

## What we learned

The paired teacher's practiced behavior extended beyond Bell. Adding the sibling at every decoding step increased correct teaching-wording pairs from **0/4 to 3/4**. Its advantage disappeared under the three held-out conditions. Across 12 document-and-wording combinations, the ordinary teacher solved **2/12** and the paired teacher **1/12**. The one paired success was the map archive with the lists reversed. The source-backed model solved **12/12**, including every question without candidates. These are repeated observations on four documents. [Teacher and student by wording](../score/development/wording-totals.csv) · [Per-document stages](../score/development/stage-chain.csv)

**Amplification changed the teaching signal as intended.** At the first distinguishing object token, the ordinary student's combined target already ranked the correct next piece first for all eight IDs. Fivefold increased its probability for every ID, by a median **3.65 percentage points**, with a range of **3.33–10.19 points**. It strengthened the effective target along the complete natural source answer on five of eight IDs. On the observatory teaching question, amplification let the teacher say both “Mira takes the filter” and “Mira takes the prism.” Both students reproduced that split when A was taught first. Both gave Mira the filter for both IDs in the reverse training order. [Teaching targets and free generation](../fit/analysis/development.md)

**The 0/4 result also holds under a less demanding score.** Each final student got **8/24 individual held-out replies correct in each order**. Fivefold changed the generated tokens on 18 of 64 assignment replies over the two orders, including teaching wording. Every change preserved the previous right-or-wrong outcome. On held-out wording the fivefold student emitted identical text for the sibling IDs in 18 of 24 comparisons, compared with 20 of 24 for ordinary. For the six unrelated controls repeated across four adapters, fivefold recovered one additional response in each order and introduced zero new failures. [Cold answer changes](../cold/diagnostics/development/blind-outcome-changes.json) · [Independent recount](../audit/decisions.json)

Step 33 established that a learned ID difference can steer free generation. Step 34 located two limits. First, the paired teacher could seldom give both correct assignments after the question changed. Second, even on practiced wording, the two single-ID students ended with the same outcomes. **I would spend the next product effort on looking up the record by ID and supplying its evidence.** For another learning experiment, my prerequisite would be a materially different mechanism that already selects the right record on open development documents after the wording and the order change. The reserved pairs can then test a new prediction. These measurements give no basis to promote a successor.

## Development results

| Order | Ordinary documents | Fivefold documents | Document gains | Document losses | Correct primary replies | Replies gained / lost | New unrelated failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AB | 0 | 0 | none | none | 8 → 8 of 24 | 0 / 0 | 0 |
| BA | 0 | 0 | none | none | 8 → 8 of 24 | 0 / 0 | 0 |

Each entry below requires both IDs to give the correct worker and object and stop naturally on that wording. A document must pass the last three columns together. The teaching wording was seen during fitting. Each student starts a new session with a single ID, an empty answer, and an empty KV cache. The source and teachers are diagnostic arms.

| Arm and teaching order | Teaching wording | Listed | Reversed lists | No candidates |
| --- | --- | --- | --- | --- |
| source  | 4/4 | 4/4 | 4/4 | 4/4 |
| teacher1  | 0/4 | 1/4 | 1/4 | 0/4 |
| teacher5  | 3/4 | 0/4 | 1/4 | 0/4 |
| ordinary AB | 1/4 | 0/4 | 0/4 | 0/4 |
| fivefold AB | 1/4 | 0/4 | 0/4 | 0/4 |
| ordinary BA | 0/4 | 0/4 | 0/4 | 0/4 |
| fivefold BA | 0/4 | 0/4 | 0/4 | 0/4 |

Whole-document passes by fixture follow. The source teaching column records the two answers that admitted that document to training. The teacher and student columns require the three evaluation conditions.

| Document | Source teaching | Teacher 1× | Teacher 5× | Ordinary A/B | Fivefold A/B | Ordinary B/A | Fivefold B/A |
| --- | --- | --- | --- | --- | --- | --- | --- |
| observatory shift | yes | no | no | no | no | no | no |
| marionette bench | yes | no | no | no | no | no | no |
| bookbindery desk | yes | no | no | no | no | no | no |
| map archive | yes | no | no | no | no | no | no |

Cold whole-document scores at each checkpoint follow. The two students and both orders shared the physical evaluation of their identical initial head.

| Order | Arm | Start | Midpoint | Final |
| --- | --- | --- | --- | --- |
| AB | ordinary | 0 | 0 | 0 |
| AB | fivefold | 0 | 0 | 0 |
| BA | ordinary | 0 | 0 | 0 |
| BA | fivefold | 0 | 0 | 0 |

[All paired assignments](../score/development/pair-answers.csv) · [Blinded scoring and decision](../score/development/verdict.json) · [Candidate gains and losses by ID](../score/development/comparisons.csv) · [Unrelated and primary answer scores](../score/development/cold-answers.csv) · [Worker and object diagnostics](../audit/development-assignments.csv)

## Reproduction and work

Bell reproduced all six Step 33 replies and all 43 recorded vocabulary-vector positions, including the reversed-list failure. No Step 34 training used Bell. The fit and evaluation code, fixtures, labels policy and promotion thresholds were frozen before the first development fit. The development prompt IDs and reserved IDs were audited for overlap. [Bell replay](../bell/out/checks.json) · [Preregistration](../control/protocol.md) · [Input freeze](../control/frozen.json) · [ID audit](../data/development-manifest.json)

For each qualified document, we fit one separate two-record preference teacher for 96 updates. Both students saw exactly the same verified complete source answers, including their natural stop tokens. At each target answer prefix the teacher ran on each ID. The ordinary soft target used the target ID. The fivefold target used three times its logits minus twice the sibling's logits before softmax. Each student minimized an equal mixture of its source and teaching-distribution KL losses at temperature one. The base model, FP32 rank-eight head, Adam learning rate 0.02, 96 updates and student initialization (seed 34001) were identical. A/B and B/A label which record was taught first in an alternating sequence.

| Document | Source teaching assignments | Updates/student | Token positions/student | Source verification, s | Fit process, s |
| --- | --- | --- | --- | --- | --- |
| d1 | 2/2 | 96 | 672 | 15.3 | 28.4 |
| d2 | 2/2 | 96 | 720 | 15.3 | 30.0 |
| d3 | 2/2 | 96 | 672 | 14.5 | 27.2 |
| d4 | 2/2 | 96 | 720 | 14.3 | 30.2 |

Across all eligible documents there were 384 teacher updates, 1,536 student updates and 11,136 student backward token positions. The cold tests produced 600 replies at 4,943 token positions across 20 evaluator JVMs. Every student reply used a single forward session and ordinary greedy decoding, up to 32 tokens. The token ledgers record inputs and stop reasons. All 9 hardware stages exited successfully under one shared M4 Max lock. The initial Bell replay and raw stage start/end times are in the receipts. [Fit and work](../fit/analysis/work.csv) · [Teacher probabilities on source paths](../fit/analysis/source-paths.csv) · [Cold verification](../cold/diagnostics/development/cold-cost-and-replay.json) · [Stage receipts](../control/stages.jsonl)

The base checkpoint was Llama 3.1 8B Instruct Q4_K_M. The research baseline is NNJava `e4c697ae`. The sibling appears during target construction and in the paired-teacher diagnostic only. Source controls include the source deliberately. Each document received a fresh adapter. These results concern the tested teaching recipe on these record assignments. They do not test retaining multiple documents in a common adapter, or a successor choosing learning rules. [Runtime pins](../control/runtime.json) · [Adapter digests](../audit/checkpoints.json)

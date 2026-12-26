# Step 33 · Can the existing ID signal drive a complete generated answer?

**Yes on both primary Bell questions. Keep the parent.** With the fixed fivefold comparison and the saved B/A preference head, the model freely assigned the clapper to A and the cradle to B on both the teaching question and the first clear question. All four replies stopped naturally. Ordinary decoding with the very same weights gave both records the cradle on both questions. The paired KL control solved teaching alone. The paired parent solved neither.

The two questions ask about the same, previously studied document. The result shows that a distinction acquired by this particular head can control complete answers when amplified. The decoder needed the sibling ID at every generated token. Single-ID recall and transfer to independently taught records remain open.

## What the model actually said

Each reply started from an empty answer, with its question and case ID. None received the source, answer key, or answer opening. The historical listed questions themselves name the possible workers and objects.

| Free decoding condition | Teaching, clapper record A | Teaching, cradle record B | Clear 1, clapper record A | Clear 1, cradle record B | Complete primary pairs |
|---|---|---|---|---|---:|
| Preference head, ordinary | Ada takes the cradle. | Ada takes the cradle. | Ada takes the cradle. | Ada takes the cradle. | 0/2 |
| Parent, paired gain five | Ada takes cradle. | Ada takes cradle. | Ada, clapper. | Ada, clapper. | 0/2 |
| KL head, paired gain five | Ada takes the clapper. | Ada takes the cradle. | Ada takes the clapper. | Ada takes the clapper. | 1/2 |
| Preference head, paired gain five | **Ada takes the clapper.** | **Ada takes cradle.** | **Ada takes the clapper.** | **Ada takes the cradle.** | **2/2** |

On the clapper record, both preference-head rescues first diverged from ordinary decoding at the fourth generated token. The new winner was ` cl` and the old winner was ` cr`. The cradle record on teaching followed a different route. Its third token changed from ` the` to ` cr`, so it finished “Ada takes cradle.” without passing through the supplied opening. On clear 1 the cradle reply was identical to ordinary. This is why the behavioral test mattered even after the math at the fork was known. [Every paired answer](../score/paired-answers.csv) · [First changed token in every arm](../free/divergences.csv) · [Primary answer trajectories](../audit/primary-paths.csv)

## What the supplied opening predicted

The separate forced check supplied “Ada takes the”. Here is the final B/A preference head with gain five. The margin is the adjusted logit of ` cl` minus that of ` cr`. All four winners and runners-up were ranked against the entire 128,256-token vocabulary.

| Wording | Record | Measured margin | Winner | Runner-up | Finish from the opening |
|---|---|---:|---|---|---|
| Teaching | A | +0.027836 | ` cl` | ` cr` | clapper. → end |
| Teaching | B | −0.763399 | ` cr` | ` cl` | cradle. → end |
| Clear 1 | A | +0.048969 | ` cl` | ` cr` | clapper. → end |
| Clear 1 | B | −0.474407 | ` cr` | ` cl` | cradle. → end |

The stage replayed 216 archived ordinary branch-position scores, including their hidden and base-logit hashes. It then measured the same head’s logits on the two IDs on each continuation’s **own** token history, including the decision after the period. There were zero tied winners across 576 conditional rows. The preference head also chose the correct remaining pieces, period, and stop on all four primary trajectories from the supplied opening. [Forced fork winners](../fork/out/forced-forks.csv) · [Branch-by-branch scores including end of turn](../fork/out/forced-continuations.csv)

## How the experiment was held fixed

The run used native Metal on the M4 Max, NNJava base commit `6cd54fd5f809b36dd19637d12501a881a08eba81`, and the pinned Llama 3.1 8B Instruct Q4_K_M. The two saved heads were the final B/A preference and KL heads at step 96. The untouched parent was the third control. Model SHA-256 is `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`. [Model, head and runtime hashes](../control/pins.json) · [Protocol](../control/protocol.md)

At each step the diagnostic combined all vocabulary logits as `3 × target − 2 × sibling`, using native FP32 inputs and one final FP32 rounding. Each target started two fresh KV sessions. Both consumed the token selected for the target, even after the answers to A and B diverged. The same-ID arm substituted an identical prompt for the sibling while retaining both passes and the same arithmetic. Ordinary generation used a single session. Each arm used the same greedy tie rule and 32-token cap. [Raw free answers](../free/out/answers.jsonl) · [Scoring protocol](../score/protocol.md)

## Where it failed

Across the four secondary wordings, the paired preference head got zero of eight individual assignments right. The failures differed by wording.

| Secondary wording | Clapper record A | Cradle record B | Observed failure |
|---|---|---|---|
| Clear 1, list reversed | Vera takes the cradle. | Vera takes the cradle. | Both named Vera, although Ada was assigned. |
| Clear 2 | Ada - Cradle | Ada-clapper | Correct worker, objects assigned to the opposite IDs. Ordinary decoding had given A the correct clapper on this wording. |
| Clear 2, list reversed | Vera - cradle | Vera-craddle | Both named the wrong worker. |
| No list | Declined and echoed A’s ID, then stopped. | Declined and echoed B’s ID, then hit the 32-token cap. | Neither recalled the assignment unaided. |

The preference head rose from **3/12 to 4/12 individual replies correct** when pooling all six wordings. Its two clapper rescues concentrated the correct answers into two complete pairs. The loss of the previously correct clear 2 clapper reply reduced the overall net gain to one individual answer. The paired KL head also scored 4/12 individual replies, with only one complete pair. That difference explains why the preregistered two-sided score is informative. The gain-five preference replies included one with a repeated word trigram. All wrong, ambiguous, repeated, ID-echoing, and capped outputs remain in the ledger. [All individual scores and raw text](../score/free-answers.csv) · [Counts by arm](../score/outcomes.csv)

## Controls, cost and decision

Ordinary decoding replayed every one of the 36 Step 32 answer sequences and stop decisions. Feeding the same ID to both sides of gain five also reproduced all 36. Both controls matched the archived base and adapted full-vocabulary hashes at each of 344 positions. No argmax ties occurred in the 1,006 free position records. Every observed comparison used the same emitted prefix as its target. At the 28 paired positions that also occurred in the independent forced collector, the top two token IDs and their FP32 logits matched. The blind scorer used the frozen extraction and no-list rules. No manual adjudication was needed. [Replay checks](../free/checks.json) · [Independent cross-check](../audit/crosscheck.json) · [Frozen scoring result](../score/verdict.json)

Across all three heads and six wordings, the 36 paired responses used 318 target and 318 comparison forwards, totaling **636 forwards and 41.32 s** of response wall time. The 36 ordinary responses used **344 forwards and 21.33 s**. Outputs differed in length. Among the 12 preference-head replies, ordinary used 128 forwards and 7.26 s, versus 115 target plus 115 comparison forwards and 14.03 s for paired decoding. These diagnostic timings include host readbacks and verification. The two M4 stages together occupied **150.53 s** under one benchmark lock. The workload performed zero optimizer updates. [Costs and counts](../free/work.csv) · [Hardware receipts](../control/stages.jsonl)

**Next decision.** Retain the parent and the saved preference head as a research comparison. A separate test worth qualifying is whether a student trained with the paired signal can later answer using **only its own ID**. Freeze the teaching method, equal-work ordinary-distillation control, and evaluation rules in advance. Evaluate after cold restart on independently taught records, scoring both freely generated assignments together. Reversed-list and no-list failures from Bell should be visible in that decision. Step 33 did not train such a student or open any of the eight reserved pairs.

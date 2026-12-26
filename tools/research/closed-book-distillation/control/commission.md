# NNJava Step 27 · Can the student recall a document after training?

Run one small, local adapter-training comparison on Larry’s M4 Max. Start from NNJava `research/step26-source-teacher` at `36f862e` and the Step 26 review packet. The decision is whether teaching through a source-conditioned copy of the model improves closed-book answers, and whether adaptive token selection earns a larger experiment. Keep the independent Step 25 repair confirmation sealed.

## Why this trial

On Step 26’s eight fresh documents, a frozen source teacher solved 16/16 fact-swapped pairs and the question-only student solved 0/16. Both disagreement switching and always taking the teacher’s first token solved 16/16. Of the adaptive rule’s 33 teacher selections, 31 occurred at the first token and two emitted end-of-generation. A useful test now requires weight updates, a cold restart, and answers where an early token can be correct while a later fact is wrong.

## Teaching and evaluation material

1. Preserve the reserved `next-evaluation/` split. Its 32 document pairs across eight families provide the teaching sources and opaque case IDs. Teach both versions under their distinct IDs. Use independently authored training prompts over those facts. Keep the 256 exact evaluation questions, their keys, and the 32 unrelated retention items out of training, tuning, and stopping decisions.
2. Before fitting, freeze a second evaluation panel over those taught facts. Include meaningful sentences with an early or late factual choice and answers with two independently scorable factual fields. For example, a dispatch instruction can require both a destination and a label. Vary field order and phrasing. Change which field is affected across cases so a correct first field does not predict the second. Score factual content independently of capitalization and incidental prose. Preserve blind evaluation and check for duplicate question strings.
3. On separate development documents first, verify that the source teacher follows the swaps and that some errors persist past a correct opening on the new format. Confirm a small adapter can learn a deliberately repeated development example and survives reload. Freeze the metric, budget, threshold, and best permissible checkpoint rule before the evaluation. If those development checks fail, return the failure evidence before spending the full budget.

## Three matched training arms

Use one frozen source teacher and identical starting student weights and adapter initialization in all arms. Keep the document in the teacher context. Give the student the question and case ID. Advance both with the same emitted response prefix. At every response position use the same forward KL loss from the teacher distribution to the student, including positions the student emitted. The arms differ only in which model supplies the rollout token.

| Arm | Who supplies the next token |
|---|---|
| Ordinary on-policy distillation | The student at every position |
| First-token control | The teacher at position zero, then the student |
| Adaptive distillation | The teacher when same-prefix Jensen–Shannon divergence exceeds the frozen threshold, otherwise the student |

Use the same Llama 3.1 8B Instruct parent and tokenizer as Step 26, with a local training-capable representation and a small identical adapter configuration. If this requires a different precision or runtime, record the exact model and compare its frozen student and source teacher with Step 26 on a development slice. Run jobs serially under the M4 benchmark lock. Fix document exposure, matched update and loss-bearing token budgets, optimizer settings, decoding rule, seed, and hardware-time ceiling on development. Report actual consumption, teacher/student forward work, teacher-selected tokens, wall time, and peak memory. Log interventions at factual fields, ordinary text, and termination. Teacher selections and teacher forward passes are separate counts.

## Readout and decision

Save each adapter, restart with an empty KV cache, and evaluate each frozen student with only the question and case ID. Include the untouched parent under identical conditions. Blind the scorer to the arm. Count a swapped pair only when both versions are correct. Report newly gained and lost pairs, the late factual fields, and unrelated gains and losses. Pair comparisons by document, with uncertainty across the 32 document pairs. The 256 queries include paraphrases of the same facts. Report the original reserved panel and the new late-fact panel separately.

Recommend a larger training run only if a trained student shows a credible net closed-book gain over its parent. Prefer adaptive switching only if it also improves late-fact recall against both controls at matched budgets, or reaches comparable recall at demonstrably lower measured cost. A small or unstable difference calls for independent confirmation before selecting a winner. Flag any loss on the unrelated panel and show the affected items. If all arms stay near baseline, report whether the development learning check succeeded. Return the local commit, adapter and fixture hashes, blind predictions, a reproducible scorer, and a compact review ZIP.

On longer answers, adaptive switching may select the teacher several times while the first-token rule selects it once. If adaptive wins under those conditions, the result supports the combined policy. A claim about *where* to intervene would warrant a follow-up that also matches the number of teacher selections.

The rollout and loss follow [Talaei et al., Speculative Self-Distillation](https://arxiv.org/html/2611.12016v2).

# NNJava Step 26 · Does source evidence supply a useful teaching signal?

**Run on Larry’s 40-core M4 Max.** Use the existing benchmark lock, the local Step 25 research checkout at `470b5f1` and the qualified NNJava Llama 3.1 8B Instruct Q4_K_M checkpoint. Record exact revisions. The deliverable is a decision on whether to spend a training run on speculative self-distillation (SSD). All model weights stay frozen for this pilot. Keep the Step 25 independent confirmation set sealed.

## Why this run

Step 25’s four-pass target, parent and matched continuation each completed 1/32 fresh fact-swapped pairs. A fixed strategy that tried eight passes on the diagnostic items completed 3/32 on the test items, reaching the hindsight ceiling for choosing one tested depth per problem. At fixed eight passes, 20 fresh pairs had exactly one correct answer. All 16 out-of-fold development problems tied between the two trainable feedback rules. The next question is whether extra evidence supplies correct, actionable information during generation. Decision quality, passage recall and persistent learning are distinct outcomes.

## 1. Establish where another repair-policy trial could work

Use development data only for this section. Reuse frozen Step 25 predictions wherever available. Tabulate complete pairs at each depth, the best fixed depth, the best depth per problem with hindsight, and each rule’s held-out development result. Break errors down into wrong assertions, failures to assert within the generation cap, and disagreements between constrained choice and actual generated answers. Review a blinded sample of apparent parsing failures against the frozen rubric. Keep alternative scoring exploratory.

If the existing setup has no learnable rule preference, design a small new development calibration spanning literal lookup and two linked facts at multiple difficulties. Freeze the generator before measuring it and keep every generated case in the tally. To justify another policy round, show that affordable actions can recover pairs on multiple independent problems, and that each of two learning rules wins in a different identifiable failure pattern on a separate development fold. The distinction must be visible in the diagnostics allowed to the proposer. If this fails, record the boundary and proceed to the teacher pilot. Avoid selecting final examples because a particular arm already won on them.

## 2. Compare the same NNJava checkpoint under three information conditions

Use short, genuinely new documents with invented facts and objectively scorable answers. Include a direct lookup, a two-fact question, and an irrelevant but plausible distractor. Build paired document versions that change the correct answer; give them distinct case or version IDs visible in every arm, counterbalanced so IDs cannot predict the answer. This avoids asking a future closed-book model to give incompatible answers to identical input. Divide development and unseen confirmation by document family, keeping paired versions and paraphrases together. A practical pilot is four development families and eight fresh document pairs across at least four additional families. Freeze prompts, gold answers, rubric, maximum answer length and decoding settings before looking at confirmation.

| Arm | What the frozen model sees | What it establishes |
|---|---|---|
| Student | Question and document identifier | Closed-book starting behavior |
| Source teacher | Same question and identifier, plus the source document | Whether the available evidence actually helps |
| Answer-key teacher | Same question and identifier, plus the verified answer | Reference for what explicit correct supervision can achieve |

Use the same tokenizer, output interface and prompt structure. On a development subset, also replace the source with matched-length irrelevant text to check whether context length or formatting explains an apparent improvement. Give only the evaluator access to confirmation labels, except inside the explicitly isolated answer-key arm. Keep those logits out of the source-driven rollouts. Use deterministic scoring or fixed, paired random seeds.

## 3. Test the switching decision

First generate and score complete answers under each arm. Count paired rescues, regressions and unchanged failures relative to the student, both per question and per fact-swapped pair. Record the source statements supporting the gold answer so that a wrong but confident source teacher is visible.

Then compare student and source-teacher next-token distributions on the **same running answer prefix**. Start a mixed rollout with both contexts, choose which distribution emits the token using Jensen–Shannon divergence, and append that one token to both histories. Compare the mixed rollout with student-only, always-source, and a random switch calibrated on development to use the teacher at a comparable rate. Freeze the threshold and random-switch rate on development, report the actual intervention rates on confirmation, and retain all response positions. The source-only score measures the value of the document. The random-switch control measures whether disagreement identifies useful moments to intervene. Log end-to-end M4 time, tokens, peak memory and the work of both forward passes; timing is local pilot evidence.

**Decision.** Advance to a separate training experiment when the source teacher produces a repeatable net gain on fresh complete pairs and divergence-triggered interventions give better answers at comparable teacher use than random switching, or comparable quality with fewer interventions. Report counts and paired uncertainty by document as well as the direction across families. If a small sample leaves the comparison unresolved, report that and state what size of independent repeat would help. A win confined to the answer-key teacher supports an answer-supervised study. A win for the source teacher alone supports document-conditioned answering. None of these frozen-weight comparisons demonstrates internalization or recursive improvement.

## Return to Larry

Provide the three teacher/student scores, all switching controls, the per-document rescue/regression ledger, a few blind-scored examples, on-device costs, and separate decisions on SSD training and repair-policy re-entry. In a later training run, compare SSD and ordinary on-policy distillation on unseen questions about taught facts with the source removed, plus retention on unrelated tasks. Freeze a separate evaluation split for that later decision.

**Method reference.** Talaei et al., *Speculative Self-Distillation enables Efficient Knowledge Internalization*, §3 and Appendix B.1. The published teacher received the gold answer. SSD evaluates both distributions and supervises every response position; here only the rollout switch is being tested. [Paper](https://arxiv.org/pdf/2611.12016)

# NNJava Step 25 · Can a repair policy improve how it learns?

**Commission for local Codex on Larry’s 40-core M4 Max.** Run the experiment end to end in a local research checkout based on NNJava `perf/step24` at `b1a4c5c512ccd947707b00b7e9965d46646bf3ca`. Step 24’s Java Loom-only checkpoint is `6dc4dfe`. Use the existing benchmark lock, local model cache and research harness. Return a compact review packet and a recommendation. A well-supported negative result completes the commission.

**Revision 2 · MemRSI adaptation.** Keep the original cold-start repair contest. Add a test of whether the proposer can improve the way it learns from repair attempts. Use one small trainable policy and at most two revision rounds on the M4. The experiment tests self-repair in NNJava’s setting. Multimodal memory training is a separate research question.

## Why this experiment

Step 24 qualified Java Loom against the authors’ implementation on the same ATen backend and chunk schedule. Its released checkpoint generated correct answers on both sides of 14/56 original counterfactual pairs across all four renderings and on 8/32 new prose pairs. On 27 previously troublesome locker items, changing a cloze to an explicit question moved correct assertions from 2 to 19. Hold question wording fixed within a comparison. Retain a separately scored wording control to expose that effect.

Use **LoopFormer** for the variable-depth experiment. Step 23 already ran its 278M checkpoint at two, four and eight uniform passes. Step 24’s 2.8B **LoomPythia** is a matrix-state architecture with a validated Java reference. The Step 24 evidence establishes no interchangeable two-, four- or eight-pass setting for Loom. Its evaluation fixtures and scoring lessons carry over.

## 1. Establish what is repairable

Recover the Step 23 graded fixture and the authors’ cached LoopFormer checkpoint, revision `2b4fbaaf4e2510353ef7cfe07a07c671b5226739`. Pin tokenizer, token IDs, model and evaluator revisions, runtime, chunk schedule, dtype and candidate tie rule. Reproduce these anchors on the 32 two-hop items before interpreting a change.

| Uniform passes | Four-choice items correct | Complete counterfactual pairs |
|---|---:|---:|
| 2 | 8/32 | 0/16 |
| 4 | 21/32 | 7/16 |
| 8 | 18/32 | 6/16 |

A hindsight choice of one depth per pair solves 8/16. When each item can choose its own depth, the ceiling on the item score is 23/32. Both ceilings use gold labels and serve only as diagnostics. Use the legacy fixture for reproduction and development.

Build one reproducible lower-precision copy from the original weights. Compare original versus quantized weights at each supported depth. Reproduce Step 23 in BF16 and record the stored source dtype. If a higher-precision reference can resolve a close decision, record that separately. If native low-bit inference is unavailable, a quantize/dequantize reference with identical execution precision is sufficient for the quality question. Label timing and memory by the representation actually executed.

Record the expected answer, generated answer, four-choice result, correct-answer margin over its strongest distractor, and answers gained or lost at each transition. Classify failures that were already present with the original weights separately from failures introduced by quantization. Try restoring one eligible weight group at a time from the original checkpoint. The same physical weights serve every loop pass. Select groups on development data, enforce a written size budget, and report which group restored which answers and what regressed. If restoration recovers nothing repeatable, report that result and continue the depth arm if there is room to improve.

## 2. Give the policy two kinds of decision

**A repair changes the target.** The target answers the binding questions. Actions include changing depth, restoring an eligible weight group, and keeping the existing configuration. Keep depth-only and precision-only controls, the untouched target and a fixed four-pass target. If only one repair axis qualifies, use it and record the reduced menu.

**A harness revision changes how the proposer learns.** Give the 278M LoopFormer a small trainable ranking head over frozen representations of a diagnostic and a candidate action. Use the same policy to rank target repairs and learning-rule edits, with an explicit decision-type input. Warm up the head on development episodes with measured repair outcomes. Where needed, generate pilot-only examples of harness-edit outcomes by training cloned learners and measuring the result. Disclose bootstrap data and cost. Freeze the initial parent, feature representation, optimizer state and proposal interface before the experiment. This measures the LoopFormer-plus-head system. Codex implements choices and records them. Attribute proposals to the component that actually selected them.

The original harness assigns the final development score to every action in a trial and weights episodes uniformly. Freeze the following two independent edits. The policy can keep, introduce or revert one change per round.

| Editable training rule | Concrete change |
|---|---|
| Credit each repair action | On a valid two-action development trajectory, replay the final target with one action omitted and credit that action by the difference in complete-pair accuracy. Include answers lost as well as recovered. |
| Balance failure types | Weight represented failure categories equally within an update batch. Freeze categories on development, for example failures already present at original precision versus failures introduced by quantization. |

Show that an edit changes the training signal on a known development example. Mark an edit unavailable when its prerequisites are absent. If neither edit applies, finish the feasible original repair comparisons and report that harness revision was untested.

**Freeze what judges success.** The generated-answer rubric, wording, decoding, evaluator, target repair options, resource ceilings and promotion criterion are fixed. Keep all renderings of a source pair together. Use separate sets for training and diagnosis, promotion validation, fresh comparisons, and an independent sealed repeat. Hold entire families out of development. Score generated answers blind. A pair succeeds when both fact-swapped variants receive correct answers. Four-choice rank and logit margins remain diagnostics.

## 3. Train matched copies and select the successor

1. **Qualify the parent proposer.** Counterbalance option labels and order on development. Use contrasting diagnostic reports with known opposing useful choices to test whether the policy responds to evidence. If choices are explained by a fixed preference, report it. The fixed search and training controls can still run.
2. **Clone the same starting state.** Let the parent rank harness edits from its own development successes and regressions. Save its proposal and the supporting evidence. Train one clone under the current rule and another under the selected edit, starting with identical weights, optimizer state, example pool and matched seeds. The intended difference is how the examples supply feedback. Match update count and examples, impose the same total-work ceiling, and charge proposal, replay and feature costs. Where possible, precompute the same development traces once for both arms and report that cost separately. Freeze a feasible budget using a development-only timing pilot.
3. **Promote only on separate validation.** Default to promotion only if the revised clone beats both its pre-update parent and its matched continuation on complete generated pairs within budget. Retain the old pair on a tie. Run at most two rounds. Track a continuation trained under the original fixed rule from the initial parent for the same cumulative training allowance, even if the evolving arm rejects an edit. If two different rules are promoted in sequence, also train from the initial parent with the final rule fixed from the outset. That tests whether one good static recipe explains the result.
4. **Prove the change survives restart.** Save hashes and diffs for the policy weights and harness separately. In a fresh process with empty KV, empty trial history and the same permitted inputs, verify the ranking head is loaded and reproduces its scores. Include a byte-identical parent reload. If no successor qualifies, return the controls and the reason for rejection.

## 4. Keep the cold-start test and add a common-learner test

**Contest A · Does the successor choose better target repairs?** Compare the original parent, the retained successor, the equally trained fixed-harness continuation, and the development-tuned fixed search order. Give each the same fresh target, diagnostic, menu, trial feedback and work allowance. Reset the target and all working state for each contender. Start with 16 fresh paired repair problems across four families. Allow up to three trials when the menu is larger than three. With a smaller menu, keep the budget below exhaustion or compare first-choice quality and trials to equal quality. Score the chosen target on held-out items unseen during its trials.

**Contest B · Does the successor choose a better learning rule?** When a successor qualifies, present the proposers with the same diagnosis from a separate fresh learner. Each gets one choice from the same rule menu. Apply each choice to an identical copy of that fresh learner under the same starting harness, optimizer, data, seed and update allowance. Include the unchanged rule and the best static rule selected on development. Keep the choice protocol identical across proposers. Judge the resulting learners by the quality of the target repairs they select on unseen problems. Repeat over independent learner/problem instances. Record identical proposals as ties. This comparison gives every proposal the same starting learner, independent of how good its author became at the original task.

For both contests report paired differences by independent problem or learner, uncertainty, family results, gains, regressions, ties, tokens, trials, loop passes, compute and elapsed time. The primary outcome is improvement over an untouched target in the held-out fraction of complete generated-answer pairs. In Contest B, also record the fresh learner’s score before training. Keep generation-floor results explicit and report constrained-choice results separately. Freeze budgets before scoring. Repeat a positive result on the sealed set before advancing a recursive-improvement claim.

| Result | Claim earned |
|---|---|
| A depth or precision change helps the target | A useful target repair |
| Training under the selected rule beats its equal-budget continuation | The rule improved learning on these tasks |
| A restarted successor selects better repairs on unseen targets | The repair policy improved |
| The successor repeatedly chooses rules that produce better fresh learners than the parent, equally trained continuation and development-tuned static rule, at comparable cost | Evidence of bounded recursive improvement in choosing how to learn |

## Return to Larry

Return each comparison’s verdict; checkpoint and harness hashes; data splits, seeds, actions, updates and budgets; paired scores; exact parent/successor diff; chronological proposal and promotion log; failed attempts; and a compact reproducible scoring packet. Give actual costs including setup and quiet M4 timing. Distinguish gains due to additional training, a useful recipe, improved repair decisions, and improved rule selection. Report an inconclusive comparison whenever the evidence cannot separate them.

Use the original text-and-binding tasks for Step 25. Sleep-based cache refinement, production serving changes and a full conversational-memory replication can follow independently.

**Method source.** Liu et al., *MemRSI*, Algorithm 1 and §4.4. This adaptation borrows feedback revision and equal-budget continued learning, and adds a cold-start comparison on common fresh learners. [Paper](https://arxiv.org/pdf/2611.36706)

**Evidence locators.** Step 23 archive, `architectures/results/graded/loop/attempt-1/`. Step 24 archive, `quality/joined.jsonl`, `audit/loom-incorrect-followup.csv`, `loomport/score/logits.csv`, `serving/hybrid/paired.csv`, and `code/revision.json`.

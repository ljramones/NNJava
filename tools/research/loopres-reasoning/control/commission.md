# NNJava Step 37 · Do learned loops earn their inference cost?

**Decision for Larry.** Determine whether the released three-loop LoopRes model solves enough new reasoning problems on the 128 GB M4 Max to justify a small NNJava correctness prototype. Use the authors’ reference implementation first. The result concerns frozen-model inference. Training, persistent learning, self-repair and production integration are outside this commission.

Start from a sibling research checkout at NNJava Step 36 commit `129232a7`. Use the existing M4 benchmark lock. Execute all eligible stages consecutively, repair reproducible harness faults, and return one decision. Preserve prior experiments and the eight reserved learning pairs.

## 1. Pin and qualify the contenders

| Contender | Purpose |
|---|---|
| `oahzxl/LoopRes-Qwen3-1.7B` | Run the released checkpoint at its trained depth. Its 14-layer middle block runs three times between seven entry and seven exit layers. This is 56 layer evaluations per token versus 28 for ordinary Qwen. Measure actual elapsed time. |
| Authors’ one-pass supervised fine-tune | Use if the checkpoint can be verified against the released model’s backbone, Qwen3-8B teacher data and training schedule. This is the paper-matched comparison. A training config alone does not establish weight provenance. |
| `Qwen/Qwen3-1.7B` | Always run this public, post-trained, single-pass model as the practical alternative. Its training differs. If it is the only baseline available, it still supports a local engineering decision. |

Check the authors’ repository, model releases and local cache for matched weights during setup. Proceed with the practical arm if they are unavailable. Record exact revisions, hashes, templates, dtype and device. Leave training a missing baseline and forcing the three-loop checkpoint to exit after one loop for a separate study.

Use eager PyTorch on Apple MPS at the same supported precision in all timed arms. Start with BF16. The published example uses CUDA. A small compatibility patch for equivalent tensor operations is in scope. Verify the three core passes actually run, and check cached decode against full-prefix logits at multiple token positions. Freeze dtype-appropriate numeric tolerances on development prefixes. Check fixed prefixes of different lengths against the authors’ CPU reference, recording full-vector error and top-token agreement. Investigate any disagreement large enough to change a clear winner before using the evaluator. A mixed CPU/GPU path must be identified. If comparable accelerated paths cannot be qualified, finish the one-answer quality comparison on a common CPU reference when feasible. Report the portability finding and defer the accelerated cost and port decisions.

## 2. Freeze a panel that tests reasoning

Use eight development pairs and **48 held-out pairs**, balanced equally across two families. Generate all cases locally with deterministic answer keys. Keep test instances and keys isolated from development, model selection and scoring code changes.

- **Two-hop fact swaps.** Give the model the facts in the prompt. For example, a courier serves a depot and that depot serves a district. Change one decisive link in the paired version so the correct district changes. Add plausible distractors and balance statement order and answer positions.
- **Rules on new event sequences.** Provide a small transition table and an initial state. Ask for the state after a short sequence of events. Change one event in the paired version so a different final state follows. Hold out rule tables and sequences. Check each key with an independent simulator.

Use distinct underlying instances, neutral labels and one unambiguous final answer. Verify that both answers in every pair differ and follow from the supplied information. Freeze fixtures, seeds, parser, prompt, model revisions and decision thresholds before opening the test panel. Never include a sibling prompt, prior answer or answer key in an ordinary request.

## 3. Measure both quality and the cost of obtaining it

Give every arm the same task text and answer format, its documented chat template, greedy decoding, thinking enabled where supported, an empty cache and a single request at a time. Set a common cap of 512 generated tokens including reasoning. If more than one quarter of an arm’s **development** replies hit the cap, use 1,024 for all arms and repeat calibration once. Publish cap and parse failures. These are short-answer local tests, distinct from the paper’s long sampled math evaluations.

1. **One ordinary answer.** Record the complete first response from every arm. Score only the final answer using a frozen, arm-blind parser. A cap, missing answer or ambiguous answer counts as a failure. A pair passes only when both versions are correct.
2. **Equal time per question.** Before opening test, set one common deadline to the slower arm’s 90th-percentile development completion time (use the maximum across all eligible arms). Within that deadline each arm may generate its first answer and then one fixed reconsideration using the original question and its own draft. Use the completed revision if it arrives on time, otherwise the completed draft. If neither finishes on time, score a miss. Freeze the review prompt. Keep both answers and timestamps. Start the review from a clean session. Use the same 512- or 1,024-token cap per call. The clock includes both prefills, all reasoning tokens, decoding and synchronization. A correct answer cannot be chosen retrospectively.

Interleave warmed arms in counterbalanced blocks and synchronize device timing. Report startup separately. Give paired gains and losses by family and overall, deadline misses, generated tokens, time to first token and to completion, and peak memory. For each arm and budget separately, report **total measured answer time across all queries divided by complete pairs solved**, including unsuccessful work and explicitly marking zero solves. Show paired uncertainty with the problem pair as the sampling unit.

## 4. Decide once

Advance the released checkpoint to an **NNJava reference prototype** if, at equal time, it gains **at least six net complete pairs out of 48** over practical Qwen, loses no ground in either family’s aggregate score, and also improves the overall one-answer score. These are engineering thresholds for this pilot. If the matched baseline is available, report the same contrasts against it separately. An advantage over practical Qwen alone supports prototyping that checkpoint. Attributing an advantage to the looped training recipe also requires a win against the matched baseline.

If the prototype threshold is missed, defer the port. If quality improves only with extra elapsed time, report how much time bought how many additional correct pairs. If both arms reach the ceiling or the floor, report the comparison as inconclusive. Close this panel after the prescribed run. Return the local branch and commit, immutable protocol, raw prompts and outputs, paired gains and losses, timing ledger, a few representative changed answers, and a compact review ZIP that independently reproduces the scores. The prototype itself is a subsequent decision.

### Primary references

- [LoopRes paper and model configuration](https://arxiv.org/html/2611.31094v2)
- [Authors’ implementation and baseline recipe](https://github.com/NUS-HPC-AI-Lab/LoopRes)
- [Released three-loop checkpoint and model card](https://huggingface.co/oahzxl/LoopRes-Qwen3-1.7B)
- [Public single-pass comparator](https://huggingface.co/Qwen/Qwen3-1.7B)

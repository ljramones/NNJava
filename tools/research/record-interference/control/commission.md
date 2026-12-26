# NNJava Step 29 — Does teaching one record undo another?

Run a bounded diagnosis on Larry’s M4 Max from local NNJava `research/step28-learning-rule` at `0112155`. Keep the current learner as parent. The decision is whether changing how its updates combine contrasting examples gives it reliable closed-book record binding on new development cases. Keep the Step 25, 27, and 28 reserved panels sealed. Use the existing NNJava runtime, checkpoint, rank-eight output-head adapter, and scorer where applicable.

## Begin at an observed update

In Step 28, after 48 updates, the cold learner answered the neighbor’s teaching question “Ada takes the cradle.” The online fit then performed one update on the clapper record, taking the count from 48 to 49. At 49, before the next update, the neighbor’s first rollout followed the identical “Ada takes the” token prefix and emitted ` cl` where ` cr` was correct. The frozen-base logit hash at this position matches the cold midpoint. At 96 updates the two IDs produced opposite, reversed objects. On held-out wording they both produced Vera and cradle. These are separate failure signatures.

### 1. Replay and measure the cross-record effect

Reproduce the 48→49 event from the original initialization and example order. The Step 28 adapter file saves the two learned factors and update count. Recreate Adam’s moments by replaying the first 48 updates before cloning the full live training state. Check the midpoint adapter hash and the known greedy tokens before interpreting the replay.

At the identical forced prefix “Ada takes the”, collect raw logits for both IDs before and after an update. Define each margin as logit(` cl`) minus logit(` cr`). The target is correct on this choice when its margin is positive, and the neighbor when its margin is negative. Report the two actual margins, other tokens that outrank both candidates, and each full object’s conditional log probability. A margin diagnostic earns credit only in its diagnostic table. Score generated answers separately.

From the same midpoint state, compare one update on the target, one update on the neighbor, and an untouched copy. Record the paired changes on both IDs. Follow the original schedule for all 96 updates, reading both margins on the same state at every step. Reverse the example order from identical initialization and repeat. Use the frozen base to cache hidden states and base logits for read-only probes where exact replay verifies equivalence. A shift that helps the taught record and hurts its neighbor identifies a tradeoff. If an update hurts both, inspect the optimizer step before attributing the effect to competing records.

### 2. Test one repair at equal work

Compare the original alternating learner with a learner that includes both siblings in each update. Use the same number of Adam steps, total loss-bearing positions, exposure to each record, learning rate, initialization, and teacher. A concrete matched schedule for each pair of updates is 12 terms from A followed by 12 from B in the alternating arm, versus 6 from each sibling in each of two joint updates. Balance which positions those six terms cover so both arms see the same factual and termination positions over the block. Compute the second update’s gradients at its current weights. Record actual costs and both training orders.

For the attribution comparison, freeze identical complete teaching trajectories and per-position loss terms across arms. This isolates grouping from changes in what the student generates. If the joint update helps there, confirm it with ordinary student-generated trajectories at matched budgets. Report any difference in actual correct-prefix coverage. Recheck the Step 28 sidecar-to-record mapping and counterbalance ID-to-answer assignments on newly generated cases.

### 3. Decide from closed-book behavior

Use the bell foundry pair to reproduce the effect. Freeze the decision criteria before testing at least four new development document pairs with opaque IDs, two distinct assignments, and teaching and held-out question wording. Teach each pair’s facts before its closed-book test. Use fresh adapters per independent pair and cold evaluation with an empty KV cache. Keep the same unrelated probes across arms. Preserve the start, midpoint, and final learning curves.

The primary outcome is both assignments correct on held-out wording for the same pair. Also report target gains, neighbor losses, worker and object errors separately, termination, and unrelated changes. On held-out wording, let the model generate its own opening. A forced correct worker could conceal exactly the failure seen in Step 28. Report raw counts by independent pair and training order.

* If both margins move together repeatedly and paired updates recover complete pairs on fresh wording across orders, retain the better fixed learner and qualify it as the baseline for a later successor contest. This is one fixed engineering change.
* If teaching answers become correct but paraphrases still collapse, prioritize whether the frozen representation carries the ID consistently across wordings. Use a small, held-out diagnostic on the existing hidden states before changing the architecture.
* If neither schedule works, return the trace, the first failing field, and the strongest remaining explanation. Keep recursive improvement paused. A failed qualification is a complete result for this commission.

Return the local commit, replay hashes, compact margin plots or tables, per-case cold outputs, actual update and compute counts, scorer, and review packet. Run hardware phases serially under the normal M4 benchmark lock.

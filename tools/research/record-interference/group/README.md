# Step 29 matched update and cold evaluation

The four learners for each document pair start from the same Step 28 rank-eight vocabulary-head adapter. They share a frozen Llama 3.1 8B Q4_K_M checkpoint, packed prefill, source-conditioned teacher, closed-book student prompts, a learning rate of 0.02 and 96 Adam updates. Every update takes 12 full-vocabulary teacher-to-student KL terms. Adapter values and gradients use the Step 28 implementation. The checkpoint logit hashes represent 128,256 little-endian float32 values. A hidden hash represents the 4,096 final normalized components returned by the packaged runtime in FP16 and expanded to float32.

## Frozen teaching conditions

For each record, the teacher generates its answer greedily through the end token. Both teacher and student model states consume those same output tokens. The student sees just the case ID and question. The teacher also sees the source document. The harness caches each side's base logits and the closed-book student's final normalized state, indexed by the exact token prefix. The adapter acts after that state. This permits exact reuse of frozen-model outputs across updates and arms.

In block b, each sibling contributes 12 positions starting at trajectory index 12b, wrapping at the end of its own answer. One alternating update consumes the first sibling's 12 terms, and the next consumes the second sibling's 12. A joint update takes six alternating offsets from the first sibling and six complementary offsets from the second. The second joint update takes the remaining six from each sibling. Reversing presentation order swaps which sibling is seen first. It also counterbalances which offsets occur first in the joint schedule. Gradients are accumulated from the current adapter and Adam runs exactly once after all 12 terms. Each two-update block has identical sibling and token-prefix multisets in all four arms. A step-level KL value is that arm's current student loss. It can differ between arms after their parameters diverge.

The frozen-base capture requires two student and two teacher prefills per pair. The number of subsequent decode calls per model is the sum of the two trajectory lengths, less two. Each arm still computes 1,152 current-adapter KLs and gradients, 576 per sibling. Capture costs belong to the common inputs, and are reported once per fit process. Update ledgers include per-step wall time. The process log provides actual peak resident memory and elapsed time. The hardware lock covers the full process.

If the fixed comparison qualifies, live confirmation emits the current student's greedy token, retaining a separate sibling prefix across the two updates in each block. A sibling's end token or a new block starts a fresh answer. Live prefix histories and correct-prefix exposure can differ across arms. Both sides' frozen logits are memoized by the exact ID and history. Inference for previously unseen prefixes is charged to the process in work.json. The conditional comparison holds the number of optimizer steps, total KL terms and sibling exposures fixed.

## Closed-book evaluation and diagnostics

Each completed fit writes the start, step 48 and step 96 checkpoints for all four arms. A fresh JVM reloads these files and checks the recorded update count. The byte-identical start is evaluated once, giving nine distinct checkpoint evaluations for each of ten prompts. Each prompt gets its own empty KV cache, no source or forced opening, and up to 32 greedy tokens. The six unrelated questions are identical across arms. Generation decisions can be reconstructed from answers.jsonl and positions.jsonl including every termination. Per-position frozen-base and adapted output hashes are separate.

The read-only representation probe records each assignment prompt's initial final-normalized state. It also records that state after all four assignment prompts consume the same leading tokens shared by the two source-teacher answers, up to their first divergence. The second capture runs in a separate session and has separate work counters. Neither capture changes a generated answer or contributes to training or cold scoring. The forced-state features concern a particular response decision. The unforced-state features concern the start of generation. Any conclusions from four new training pairs are descriptive.

## Reproduction

Prepare with `python3 -B group/phase.py prepare`. Use the root experiment's single lock owner to invoke train followed by a fresh eval. For example, under that owner:

    python3 -B group/phase.py train --input data/bell/teach.jsonl --mode fixed --out runs/bell-fixed
    python3 -B group/phase.py eval --input data/bell/eval.jsonl --fits runs/bell-fixed --out runs/bell-fixed-cold
    python3 -B group/verify.py --runs runs --out grouping-audit.json --verify-weights

Preparation verifies the base checkpoint and dependency hashes, compiles the Java fixture, and executes the inherited mathematical checks plus an independent schedule test. The CPU-only verifier reads finished runs, checks the realized budget and prefix allocation and tallies actual native model calls. Its optional weight check needs the full local checkpoints. The four arms' checkpoints are intentionally separate from the compact review archive.

For the supplementary descriptive attribution, `margin_components.py` uses the captured forced-prefix hidden vectors and the two sibling tokens at the first source-answer divergence. It replays the adapter's binary32 multiply and accumulation order and reports what the adapter adds to token A minus token B on each ID. A positive difference between those two additions means the adapter changed relative preference in the teacher-indicated direction across IDs. Absolute next-token margins and free-generated answers require separate measurements. This script reads model evidence only after the primary decision has been recorded.

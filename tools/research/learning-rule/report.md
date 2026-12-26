# NNJava Step 28 · Can the learner repair the later fact?

**Keep the parent. The fixed learner did not qualify on either task, so the successor search and the 16-pair transfer contest stayed closed.** Teaching the single target changed the cold answer to “Rose quartz” and that answer survived a paraphrase. It also changed a second record whose correct answer was yellow ochre. Teaching both records together still produced zero complete held-out pairs on the material and assignment tasks. These results measure the baseline's ability to associate facts with case IDs. They do not provide a comparison between learning rules on a new batch.

On the teaching wording, the fixed assignment learner retained the correct worker, Ada, on both IDs and swapped their objects. For the target it generated “Ada takes the cradle.” where the source said “Ada takes the clapper.” The first three output tokens matched. The fourth started the wrong object (` cr` in place of ` cl`). The learner had received loss at exactly this object choice 88 times on the clapper record and 90 times on the cradle record. It had also received termination supervision on the correct complete prefixes 15 and 17 times, respectively. On the contrasting record it generated clapper, spoiling the parent's correct cradle answer. On the held-out wording it gave Vera and cradle for both records. The first failed factual field of the target paraphrase was the worker.

The equal-work comparison narrowed the Step 27 interpretation. With 72 terms and the same teacher trajectory, both diagnostic adapters delivered the identical, naturally terminated “Rose quartz” token sequence for both records on both phrasings. There was no measured accuracy or stopping advantage for either allocation on these four prompts. The two words of the material had received supervision in both arms.

No saved checkpoint completed both held-out versions on either task. The two-field learner reached one of two held-out assignments at 48 updates and zero at 96. It retained five of six unrelated answers throughout. The short learner reached six of six unrelated answers. Neither showed a new unrelated loss at the final checkpoint.

## What the parent and teacher saw

Four new pairs of development documents each had two opaque case IDs. Within a pair the same question and choices appeared on both records. Swapping the ID changed the required material and object while leaving the worker fixed. Every record had a teaching question, a support paraphrase and a separate evaluation paraphrase. Six unrelated probes accompanied evaluation. The teacher received the document. The closed-book parent and students saw the ID and question. Each answer had a 32-token limit. The scorer extracts facts before revealing the arm and joins the expected values afterward. It counts termination separately.

The source teacher completed all 16 development comparisons across teaching and support wording. These represent eight distinct question pairs with two renderings. The parent completed zero. The prespecified selection rule chose the bell foundry pair for both tasks. The parent gave “Yellow ochre.” for both materials and “Ada takes cradle.” for both assignments. The contrasting record genuinely calls for yellow ochre and the cradle. Its answer can regress when the target record is repaired.

## What the cold learners actually said

| Condition | Prompt | Target record | Contrasting record | Both factual answers correct |
|---|---|---|---|---|
| Parent, material | Teaching wording | Yellow ochre. | Yellow ochre. | No |
| Parent, material | Held-out wording | Yellow ochre. | Rose quartz. | No |
| Early-weighted target only | Teaching wording | Rose quartz | Rose quartz | No |
| Early-weighted target only | Held-out wording | Rose quartz | Rose quartz | No |
| Complete-weighted target only | Teaching wording | Rose quartz | Rose quartz | No |
| Complete-weighted target only | Held-out wording | Rose quartz | Rose quartz | No |
| Fixed learner, both materials | Teaching wording | Yellow ochre | Yellow ochre | No |
| Fixed learner, both materials | Held-out wording | Rose Quartz | Rose Quartz | No |
| Parent, assignment | Teaching wording | Ada takes cradle. | Ada takes cradle. | No |
| Parent, assignment | Held-out wording | NAME: Vera ITEM: Cradle | Ada takes cradle. Vera takes clapper. | No |
| Fixed learner, both assignments | Teaching wording | Ada takes the cradle. | Ada takes the clapper. | No |
| Fixed learner, both assignments | Held-out wording | NAME: Vera ITEM: Cradle | NAME: Vera ITEM: Cradle | No |

## Equal-work coverage experiment

The target source answer consisted of three tokens, `rose`, ` quartz`, and end-of-generation. Both diagnostic arms traversed those identical teacher-provided prefixes 24 times. Both began from identical adapter bytes and performed 24 optimizer updates, 72 loss terms, 72 student distributions and 72 teacher distributions. For each arm, each side made 24 prefills and 48 advancing decode calls. The 72 frozen base and teacher logit hashes matched position by position across arms.

| Token receiving loss | Repeated early positions | Complete trajectory |
|---|---:|---:|
| rose | 48 | 24 |
| quartz | 24 | 24 |
| End of generation | 0 | 24 |

The equality of work narrows the interpretation to the trade between the first token and termination. The later material word received 24 terms in each arm. Neither diagnostic trained on the contrasting record. Target, neighbor and unseen-wording delivery are shown above. A single document supplies this contrast.

## Ordinary fixed learner and learning curves

The two qualification fits started independently from the same adapter initialization. Each alternated two contrasting examples over 48 epochs (96 updates). On every visited prefix the student supplied the next token and the teacher supplied a full-vocabulary forward KL loss. Natural termination restarted the same prompt until its position budget was reached. The fixed short fit used eight positions per exposure, or 768 terms. The two-field fit used twelve positions, or 1,152 terms. Both budgets exceeded the full natural teacher answer lengths, including termination. The optimizer was Adam at learning rate 0.02. Midpoint and final adapters were reloaded in separate JVMs, with fresh sessions per question. The final checkpoint determined qualification.

| Learner | Checkpoint | Correct on teaching wording /2 | Correct on held-out wording /2 | Complete held-out pair | Unrelated /6 |
|---|---|---:|---:|---|---:|
| Early-weighted target | 0 updates | 1 | 0 | No | 5 |
| Early-weighted target | 12 updates | 1 | 1 | No | 6 |
| Early-weighted target | 24 updates | 1 | 1 | No | 6 |
| Complete-weighted target | 0 updates | 1 | 0 | No | 5 |
| Complete-weighted target | 12 updates | 1 | 1 | No | 6 |
| Complete-weighted target | 24 updates | 1 | 1 | No | 6 |
| Fixed material learner | 0 updates | 1 | 0 | No | 5 |
| Fixed material learner | 48 updates | 1 | 1 | No | 6 |
| Fixed material learner | 96 updates | 1 | 1 | No | 6 |
| Fixed assignment learner | 0 updates | 1 | 0 | No | 5 |
| Fixed assignment learner | 48 updates | 1 | 1 | No | 5 |
| Fixed assignment learner | 96 updates | 0 | 0 | No | 5 |

The per-case ledger in `audit/qualification.json` separates a factual error from the first token that differs from the teacher. Articles, capitalization or punctuation can diverge while expressing the same fact. All responses, including capped or contradictory ones, remain in the denominators. Each conditional result here concerns one selected document pair. It supplies no population-level uncertainty estimate for a successor.

## Work and reproducibility

| Native phase | Updates | Loss terms | Student / teacher distributions | JVM wall incl. load, s | Peak RSS, GiB |
|---|---:|---:|---:|---:|---:|
| qual-parent | 0 | 0 | 179 / 0 | 33.9 | 6.52 |
| qual-source | 0 | 0 | 0 / 185 | 34.0 | 6.52 |
| diag-coverage | 24 | 72 | 72 / 72 | 39.7 | 6.51 |
| diag-early | 24 | 72 | 72 / 72 | 50.2 | 6.51 |
| fix-short | 96 | 768 | 768 / 768 | 273.4 | 6.53 |
| fix-two | 96 | 1152 | 1152 / 1152 | 236.7 | 6.55 |
| qual-test-short | 0 | 0 | 34 / 0 | 18.9 | 5.84 |
| cold-short | 0 | 0 | 28 / 0 | 17.8 | 6.20 |
| cold-coverage | 0 | 0 | 26 / 0 | 18.5 | 6.21 |
| cold-early | 0 | 0 | 25 / 0 | 18.6 | 6.15 |
| qual-test-two | 0 | 0 | 48 / 0 | 18.9 | 5.98 |
| cold-two | 0 | 0 | 47 / 0 | 19.0 | 6.22 |
| mid-diag-coverage | 0 | 0 | 25 / 0 | 18.6 | 6.26 |
| mid-diag-early | 0 | 0 | 25 / 0 | 18.5 | 6.21 |
| mid-fix-short | 0 | 0 | 28 / 0 | 18.6 | 6.17 |
| mid-fix-two | 0 | 0 | 45 / 0 | 18.7 | 6.21 |

Verified 16 successful native measurements, 0 failed hardware attempts, 2,759 emitted positions and 14.2 minutes summed over the measured JVMs. Each phase ran alone under the shared M4 lock. Counters include restarts after termination. `audit/reloads.json` verifies the separate JVMs, source-free inputs, and adapter hashes. All trained checkpoints and fixture hashes are in the review packet, with binary weights in the separate adapter archive.

The base is local NNJava revision `b1cc208937c5c7999cd217d97c8ae835865cda3f`, the pinned 4.92 GB Llama 3.1 8B Instruct Q4_K_M GGUF and its qualified Metal runtime. The rank-eight FP32 adapter has 1,058,816 trainable parameters on the final vocabulary head. The pretrained transformer remained fixed. The controller is external Python, with NNJava executing all teacher and student model work. Baseline and any executed learning-rule decisions are distinguished in the decision above and in the policy directory. The independent Step 25 repair set and the reserved Step 27 evaluation stayed sealed.


## What to test before reopening the contest

A small diagnostic can separate two explanations for the assignment reversal. At the shared prefix “Ada takes the”, measure the score margin between the clapper and cradle continuations separately for each ID. Record it before training and after updates on each sibling. Then compare alternating single-record updates with one update that combines both siblings' gradients, matching the number of positions and the amount of optimizer work across the arms. A margin that changes sign for both records after each sibling update would be evidence of interference. A fresh, correctly answered swapped pair on unseen wording is the qualification that matters. The current trajectories are consistent with interference, but the alternating order also fixes which sibling was seen last.

The external controller's two candidate algorithms (ordinary complete-answer loss and reweighting toward a later disagreement) and its numerical promotion criteria are archived in `policy/protocol.md` and `policy/operating-point.json`. No successor was selected, no fresh repair trial was attempted, and there is no estimate of a successor's learning rate or advantage. The per-case outputs, pair transitions, retention changes, and first failing tokens for this qualification are in `audit/qualification.json`. The original Step 27 three-arm teacher-distillation comparison remains available separately.

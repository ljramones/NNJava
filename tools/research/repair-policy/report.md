# NNJava Step 25 · Can the repair policy improve how it learns?

**The parent kept its original training rule. No successor qualified.** Across eight separate validation problems, the parent solved both sides of 3 of 16 held-out pairs. An equally trained continuation scored 3/16. A separately measured control that balanced failure types also scored 3/16. The common-learner comparison requires a promoted successor. This run establishes the promotion result and leaves that comparison untested.

## What ran

The M4 Max ran the cached 278M LoopFormer with PyTorch MPS, BF16 arithmetic and Metal fallback disabled. A 230-coefficient ranking head trained on the CPU used 22 frozen LoopFormer diagnostic, option and decision-type representations. The isolated research checkout starts from NNJava `perf/step24` at `b1a4c5c512ccd947707b00b7e9965d46646bf3ca`. This is a research evaluation of LoopFormer plus the head. It makes no change to the Java serving engine.

The corpus has 16 development problems, eight promotion problems, 16 fresh problems and 16 reserved for independent confirmation. The four fresh families cover bicycles, a bakery, an orchestra and a campground. The independent confirmation families remain reserved. Each problem contains two diagnostic pairs and two separately scored target pairs. Renderings of a source pair stay together. Two directly linked facts change between the paired worlds so the correct answers differ. Prompts and decoding were fixed across arms. The blind scorer parses the first assertion from an unrestricted, greedy answer of up to eight tokens. A pair earns a point only if both answers are correct.

## Reproduction and target repairs

On the Step 23 fixture, the native rerun exactly reproduced all 64 token-ID records and all 192 depth-specific prediction records. For the 32 two-hop items, fixed depths 2, 4 and 8 reproduced 8, 21 and 18 correct choices and 0, 7 and 6 complete choice pairs. A gold-informed choice of depth could solve 8/16 pairs. FP32 execution of the BF16-origin checkpoint resolved the two tied maximum cases. It kept one selected token and changed the other from the gold red answer to black.

| Depth | Original generated pairs on legacy /16 | Quantized generated pairs on legacy /16 | Original generated pairs on development /64 | Quantized generated pairs on development /64 |
|---|---:|---:|---:|---:|
| 2 | 0 | 0 | 2 | 1 |
| 4 | 5 | 2 | 7 | 5 |
| 8 | 5 | 1 | 10 | 1 |

Four-pass legacy four-choice accuracy stayed at 21/32 across precision settings. On `easy-two_hop-11-b`, both arms gave green the highest score among the four supplied choices. Original free generation began with “green.” The quantized model generated “black.” This illustrates why the primary measure requires an unconstrained answer.

The reproducible lower-precision copy packs 12 recurrent attention and MLP weight matrices in groups of 64 using symmetric INT4 codes and FP32 scales. Those matrices occupy 226,492,416 bytes at source precision and 63,700,992 bytes in codes and scales. Other weights retain BF16. Both arms executed with BF16 weights on MPS after reconstruction, so these timings describe that implementation. The supplied recipe reproduces packed SHA-256 `8f519f97eee569d25d16cce9b2658c17002c7f5a12d40be300aee79eb7cf82ec`.

Each single-group restoration had a 48 MiB budget and had to improve complete generated pairs in both frozen development folds. Net changes against the four-pass quantized target follow.

| Restored weights | Development fold 1 | Development fold 2 |
|---|---:|---:|
| Block 0 attention | +1 | −2 |
| Block 0 MLP | +1 | 0 |
| Block 1 attention | −1 | −1 |
| Block 1 MLP | −1 | −2 |
| Block 2 attention | +3 | −1 |
| Block 2 MLP | +1 | −1 |

The resulting target menu contained quantized two-, four- and eight-pass execution. The untouched target used four passes. Each contender could keep it or spend one trial on another depth. No group qualified for restoration, so the two-action omission replay lacked a qualified second repair axis. Its value remains unknown.

## Learning-rule decision

The failure-balancing signal was eligible. Of the 32 development test pairs used to categorize training examples, 27 failed even at original precision, two failed only after quantization, and three succeeded. The pilot thus had 81, six and nine action examples in those categories. Balancing equalized the two failure categories. Its quality target stayed the fraction of complete generated pairs.

Across all 16 out-of-fold training problems, a learner trained on the original rule and one trained on balancing achieved identical downstream pair scores on every problem. The initial head varied its highest-ranked depth and training rule between diagnoses. It did not demonstrate a correct preference reversal on the observed opposing depth cases. Rule scores did not identify a diagnosis where the alternate rule would improve held-out pair quality.

The frozen parent chose to keep its rule in round one. This ended revision under the predeclared stopping rule. Validation compared the same starting weights and optimizer, 48 examples, 24 updates and a common training-trace allowance of 949,412 token-passes. Unchanged, continued and externally prescribed balancing arms all solved 3/16 pairs. The parent reload reproduced its exact scores in separate processes. Contest B and the sealed independent repeat remain unrun under the commission’s gates.

Balancing did change the learned head. Relative to the equally trained original rule it changed the first proposal on three validation problems and the final depth on two. It corrected two individual generated answers (11/32 to 13/32), spoiled none, and completed neither affected pair. The pair identities and scores matched on every validation problem. This is a real change in behavior below the prespecified promotion threshold.

## Held-out repairs after a cold restart

The following scores are from the 32 test pairs of the 16 fresh problems. Each trained proposer started in a fresh CPU process for each problem, receiving only the permitted support diagnosis. Every arm used the same untouched target and deterministic MPS trial outcomes. The work measure charges target evaluations by tokens multiplied by depth, including full-prefix recomputation for each generated token. It is an accounting measure for the shared replay experiment.

| Contender | Complete pairs /32 | Candidate trials | Charged token-passes |
|---|---:|---:|---:|
| Unchanged four-pass target | 1 | 0 | 279,628 |
| Parent | 1 | 2 | 287,294 |
| Equally trained continuation | 1 | 14 | 319,006 |
| Development-tuned fixed search, allowed to stop | 1 | 0 | 279,628 |
| Fixed search that used its one allowed trial | 3 | 16 | 447,668 |

The last control tried eight passes on the support items and retained the best measured incumbent using the frozen tie rule. It recovered one pair on the bakery family and one on the bicycle family. The orchestra family contributed the pair already solved at baseline. All families had eight test pairs, and no arm solved a campground pair. This control was frozen before seeing the fresh scores. It reached the hindsight ceiling for choosing one depth per problem on this set, at higher cost. It gained on two problems and tied on 14 (paired two-sided sign-test p = 0.50). Reversing the archived continuation-minus-control contrast gives a +6.25 percentage-point difference in complete pairs, with a problem-resampled 95% interval of 0 to +15.625 points. These small counts support a diagnostic observation on this fixture.

Thirteen of the 16 problems had zero complete pairs at every eligible depth. This limits how strongly the fresh comparison can discriminate learning policies. The parent and continuation tied the untouched target on all 16 problems despite different trial counts. Development lacked a case where one feedback rule produced a higher cross-fold complete-pair score than the other.

## Wording, cost and checks

Forty open source pairs received a second wording with the same facts and answers. The four-pass quantized target went from 5/40 complete pairs on explicit questions to 0/40 on the completion cue. Original BF16 went from 4/40 to 1/40. Two-pass quantized stayed at 1/40. Eight-pass quantized stayed at 4/40, with three pairs gained and three lost. Wording was scored separately from every promotion and trial. The remaining 16 sealed wording pairs and their primary problems have no model outcomes.

The six successful native processes took 432.0 seconds in total, including model loading. The native lock was held for 7 minutes 59 seconds. Across the historical and new tasks, 2,816 unconstrained generations emitted 19,031 tokens in 404.2 seconds of synchronized generation and 4,250,858 token-passes. The frozen feature bank used 1.91 seconds. Offline precomputation lets all contenders replay the same deterministic trial outcomes. Per-contender virtual work and physical timings are reported separately. This is a quality and resource-control experiment, without a production inference speed comparison.

The initial sandboxed anchor stopped after 2.95 seconds when Metal was unavailable. The native retry used the same advisory lock and succeeded without CPU fallback. No model jobs overlapped. Preparation, retries and inter-stage waits brought the wall span from the initial attempt to the last hardware result to 13 minutes 14 seconds. The original model and quantized artifacts remain local. The review packet includes hashes, all score ledgers, proposal chronology, source and the scoring routines. The independent audits checked the raw text, correct-answer margins and all 2,816 generated records, and the configurations selected by each fresh contender against their original held-out predictions.

## Recommendation

Retain the original research policy. Keep this corpus and its wording control as regression fixtures. For a follow-up, develop tasks where different affordable repairs can complete different pairs. Use development-only matched pilots to demonstrate at least two failure diagnoses for which different feedback rules produce different downstream pair outcomes. Freeze new prompt families and compare the restarted system against the fixed strategy that spends its trial. This directly addresses the missing learning signal observed here. The independent Step 25 sealed set remains available for one-shot confirmation of a future preregistered claim.

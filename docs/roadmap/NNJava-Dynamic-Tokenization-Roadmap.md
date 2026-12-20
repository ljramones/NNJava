# Dynamic tokenization in NNJava

## Phased research and adoption roadmap

**Proposal · Revision 0.1 · 19 December 2026**\
**Lead** — NNJava · **Partners** — BurrToken and ExpressoInference (EI)

[Concept](../concept/NNJava-Dynamic-Tokenization-Concept.md) · [Architecture](../architecture/NNJava-Dynamic-Tokenization-Architecture.md)

**Decision in view.** Is a small, jointly trained Java completion model worth pursuing? First establish that grouping preserves necessary distinctions at a measurable reduction in work. Ask EI to support a candidate only after NNJava demonstrates quality and a reproducible export.

All DT phases are proposed. The identifiers belong to this research track and leave existing repository milestones unchanged. This document schedules no execution, hardware window, merge or release.

## 1. How the work fits together

**BurrToken is the upstream dependency.** A verified set of plans from its research build is sufficient for the first training experiment. A released, qualified planner is needed for supported distribution. **EI is the downstream consumer.** Its owners can review the manifest and position assumptions early. The first training comparison can run without an EI build or EI hardware qualification.

| Phase | Lead | Requires | Exit evidence |
| --- | --- | --- | --- |
| DT0 · Research decision | NNJava | Concept, X15 evidence review | Frozen study design and resource envelope |
| DT1 · Prompt plan | BurrToken | DT0 | Versioned plan specification, reference producer and fixtures |
| DT2 · Data and baseline | NNJava | DT0 and pinned base tokenizer | Frozen splits, ordinary model and repeatability evidence |
| DT3 · Composer and training correctness | NNJava | DT1 and DT2 | Causal, gradient, packing and resume checks |
| DT4 · Paired pilot | NNJava | DT3 | A decision on whether joint training merits expansion |
| DT5 · Confirmation | NNJava with BurrToken | DT4 advance decision | Independent quality evidence and selected policy |
| DT6 · Model handoff | NNJava | DT5 and pinned planner | Reproducible bundle and reference cases |
| DT7 · EI qualification | EI | DT6 and compatible BurrToken build | Verified runtime configuration and regression evidence |
| DT8 · System value and release decision | EI with both partners | DT7 | Matched local results, release record and rollback plan |
| DT9 · Growing sessions, optional | BurrToken and EI with NNJava | DT8 technical evidence and incremental prerequisites | Separate append and cache decision |

```mermaid
flowchart TD
    A["DT0 · Design decision"]
    B["DT1 · BurrToken plans"]
    C["DT2 · NNJava baseline"]
    D["DT3 · Training correctness"]
    E["DT4 · Paired pilot"]
    F["DT5 · Confirm quality"]
    S["Archive results or revise the hypothesis"]
    G["DT6 · Export"]
    H["DT7 · EI parity"]
    I["DT8 · System decision"]
    J["DT9 · Optional session support"]
    A --> B
    A --> C
    B --> D
    C --> D
    D --> E
    E -->|Promising| F
    E -->|No viable candidate| S
    F -->|Confirmed| G
    F -->|Unconfirmed| S
    G --> H
    H --> I
    I -.-> J
```

### Cross-repository handoffs

| By phase | Supplier → recipient | What the recipient can rely on |
| --- | --- | --- |
| DT1 | BurrToken → NNJava | A reproducible plan for each budget and visible prefix, with original IDs and piece boundaries. A research export is sufficient. |
| DT5 | BurrToken → NNJava | A pinned producer capable of processing fresh held-out prompts. Stored development plans alone cannot establish generalization. |
| DT6 | NNJava → EI | Loadable model, composer, manifest and reference tensors with no trainer dependency. |
| DT7 | BurrToken → EI | A runtime planner that reproduces the DT6 plans from raw prompts. A pinned candidate build is sufficient for private qualification. |
| DT8 | EI → NNJava and BurrToken | Per-configuration numerical and performance evidence, including any unsupported policy and its reason. |

### Relationship to existing work

| Existing track | Relationship to dynamic tokenization |
| --- | --- |
| BurrToken 1.1.0 and ordinary encoding | Independent. Preserve the current public behavior, conformance evidence and release work. Dynamic grouping is an explicit additional operation. |
| BurrToken T4 · NNJava training | Use its definition binding, dataset identity and ordinary-ID parity evidence in DT2 where available. If incomplete, establish the required subset on this named workload. Full T4 acceptance remains a separate decision. |
| BurrToken T5, T7 and T8 | A new tokenizer profile needs its own qualification. Optimization and native distribution can follow measured demand. Neither is a prerequisite for the first Java pilot. |
| EI 5x, 5b-1 and 5b-2 | Preserve existing prerequisites and receipts. Dynamic models add no gate to ordinary streaming. Plain source completion has no chat dependency. Chat qualification later requires the EI renderer and pinned template evidence. |
| BurrToken T6 and EI Phase 7 | Incremental boundary guarantees and EI prefix-cache semantics become dependencies in DT9. Single-request work can finish independently. |
| X15d | Input to DT0 planning. Record its findings, unresolved arms and backend limitations. Positive frozen-model results are optional. No result is assumed here. |

## 2. Research and parallel preparation

### DT0 · Decide what would justify the experiment

**Lead — NNJava.** Review the X15a–X15c counts and available X15d evidence. Separate failure of an embedding method from failure of the grouping opportunity. If X15d is pending, record the open question and decide explicitly whether the small pilot can proceed with the proposed defaults.

- Choose one Java completion workload, an approved source corpus and a decoder small enough for repeated matched runs. Record model width, parameter count, context limit, training compute ceiling and available hardware. Choose the target depths the pilot can actually support.
- Start with strict frequency ranking (Bv), 16 rules and compact positions. Include zero-budget examples. Reserve recursive ranking (Dv), 32 rules and original span-end positions for controlled comparisons. Specify one variable to change in each comparison.
- Before scoring, freeze data selection, cuts, training schedules, target counts, seeds, numerical comparisons, tolerable quality changes, minimum useful system benefit and stopping rules. State the primary metric at each gate. Record an explicit limit on lost baseline-correct identifiers and literals so that wins on easier cases cannot conceal errors.
- Confirm that EI could represent the proposed tensor operations, dense KV layout and position convention. Obtain a design assessment, leaving runtime work for DT7.

The proposed primary quality measure is the difference in mean continuation loss per original target ID relative to the ordinary model. Sum paired loss differences and divide by the total scored IDs at each depth. The proposed primary runtime measure is paired time to first token for identical original prompts. Report per-project results and paired uncertainty. Set numerical margins at DT0. X15d’s provisional screen does not set release criteria for a newly trained model.

**Exit** — A signed-off experiment plan with a bounded first run and an explicit reason to continue. Defer if approved data, capacity or useful grouping opportunities are insufficient.

### DT1 · Produce one reusable grouping contract

**Lead — BurrToken. Runs alongside DT2.** Pin the base definition and research producer. Supply the plan fields and invariants in architecture §3. Include ordered request-local tuples, positions as original spans, boundaries, eligibility, tie rules, budget charging, length limits and deterministic expansion.

- Verify exact expansion, byte behavior, controls, order independence and zero-budget identity against the ordinary reference. Cover repeated pairs, dead rules, invalid intermediate UTF-8, Unicode boundaries, equal ranks, empty inputs and malformed plans.
- Reconcile the strict frequency results with the earlier X15 evidence where available. Retain unrestricted results as historical comparisons. Measure actual live tuples and unsupported spans separately.
- Provide frozen conformance cases and a reproducible way to generate new plans for approved input splits. The research export and eventual library must produce the same semantic plans. NNJava and EI do not fork the selector.

**Exit** — A versioned producer and verified fixture package. Any drift in original IDs or controls blocks dependent training until resolved.

### DT2 · Establish the NNJava ordinary baseline

**Lead — NNJava. Runs alongside DT1.** Bind training records and checkpoints to the canonical tokenizer. Freeze project-disjoint train, development and held-out partitions before cutting windows. Deduplicate related sources. Preserve the final evaluation set for DT5.

- Build the ordinary prefix-to-answer baseline using exactly the cuts, target IDs, masks and supervision policy planned for the dynamic model. Keep a conventional all-token training run as a separately labeled comparison if available.
- Verify direct tokenization against stored data, including prompt cuts that change the trailing piece. Retain controls and source provenance. Record actual length distributions separately from the historical 4K and 32K byte labels.
- Establish ordinary quality, training variability, cost per supervised ID and the range of tasks that the baseline can solve. Cover identifier and literal copying, near-identical names, unfamiliar tuples, indentation, code completion and long-range references.

**Exit** — A reproducible ordinary run, restart evidence and an evaluation set capable of exposing meaningful regressions. If the baseline cannot solve the critical tasks, improve the baseline or study design before testing compression.

## 3. Training decisions inside NNJava

### DT3 · Establish correctness before scale

**Lead — NNJava.** Join the two preparation tracks. Exercise the proposed order-sensitive composer and mean-only control on small fixtures. Use plans exported by BurrToken. Test realistic tensors after the reference checks pass.

| Check | Required evidence |
| --- | --- |
| No answer leakage | Changing only the answer leaves the plan, positions, prompt vectors and first prediction invariant in deterministic evaluation. |
| Correct training labels | Hand-verified one- and two-ID answers, boundary cuts, packed isolation, masked padding and exact supervised counts. |
| Gradient integrity | Shared and independently recomputed tuple vectors agree in loss, gradients and one optimizer update. Include repeated members and reversed tuples. |
| Uncompressed path | A zero-budget execution agrees with the ordinary path of the same checkpoint. |
| Resumption | A saved run reproduces the next batch, policy choices, masks, loss and optimizer progression under the declared resume contract. |
| Test sensitivity | Deliberate answer-dependent ranking, a label shift and a dropped repeated-group gradient each fail the intended check. |

**Exit** — All structural checks pass. A correctness failure sends work back to the responsible contract owner. Quality scores cannot override such a failure.

### DT4 · Run the smallest decisive comparison

**Lead — NNJava.** Use the development split, the DT0 compute cap and the identical cuts from DT2. Keep the backbone dimensions and supervised exposure fixed for the primary comparison of A, C and D. Report any additional composer parameters.

| Arm | What changes | Question |
| --- | --- | --- |
| A · Ordinary | Ordinary training and input rows | What quality and cost does the baseline establish? |
| B · Composer only | Freeze A and train a composer on Bv16 prompts | Can the model use grouped inputs with only the composer adapted? |
| C · Joint | Train the composer and decoder together with Bv16 and zero-budget examples | Does joint training recover quality or improve the tradeoff? |
| D · Fixed dictionary | Joint training with a frozen, training-only dictionary and the same composer | Does per-request ranking add enough value? |

Evaluate the ordinary path of each supported checkpoint too. Count the cost of A when reporting the full training cost of B. Match the zero-budget schedule for C and D. Report rule budgets, actual live groups, fallback share and effective rows after packing. Keep the evaluation prompts, answers and scoring identical.

**Exit** — Select the simplest viable method. If D matches C at lower cost, prefer D. If B suffices, record the case for avoiding a new full training run. If C shows a credible advantage, take it to DT5. If no candidate protects critical tasks or reduces actual work, document the strongest counterexample and stop or revise.

### DT5 · Confirm the result independently

**Lead — NNJava. BurrToken supplies the pinned selector and fresh conformance evidence.** Use development data to finish any comparison of Dv, 32 rules or span-end positions. Train each policy under its declared serving convention. Avoid selecting an inference-time policy the model never learned.

1. Repeat the finalist and baseline across the predeclared seeds. Compare equal supervised data exposure and equal total compute separately. Include a capacity-matched ordinary control if added parameters could explain the difference.
2. Freeze the candidate before opening the held-out projects. Measure paired loss per original answer ID and per byte, exact critical answers lost and gained, code completion, retrieval and zero-budget behavior. Report uncertainty by independent project and by seed.
3. Separate cases where the decisive source span was actually compressed. Report unseen tuples, near-misses and failures at each supported depth. Do not extrapolate from a short-context model to 32K.
4. Account for grouping, forward and backward composition, redundant prompt processing, padding, optimizer state, peak memory and model size. Count original bytes, supervised IDs and physical rows separately.

**Exit** — A named candidate clears predeclared quality limits and has a plausible cost advantage. If the result is ambiguous, classify it as inconclusive. Reserve fresh data for any revised design. A successful Java study supports Java claims only.

## 4. Prove portability and value

### DT6 · Hand a complete model to EI

**Lead — NNJava.** Freeze a research bundle for one checkpoint, precision, selector and position policy. Include the manifest and conformance cases in architecture §6. Bind every tensor and vocabulary row, tokenizer profile, grouping policy, supported budget, fallback choice and numerical rule.

Round-trip the bundle through an independent NNJava load without training state. Compare ordinary and grouped cases, emitted tensors, positions and continuation logits. Where a conversion tool participates, check the mapping before and after conversion. Provide cases with wrong profiles, missing tensors and unsupported capabilities.

**Exit** — EI can consume the documented artifacts without an NNJava training installation. Record the handoff digest, required BurrToken build, exact fixtures, tolerances and rollback checkpoint. This stage establishes export readiness. EI acceptance belongs to DT7.

### DT7 · Qualify one EI execution path

**Lead — EI.** Pin the compatible BurrToken build in an isolated research configuration. Start with the simplest device path and precision that can be compared with NNJava.

- Compare IDs, controls, groups and positions first, then composed embeddings, selected layer outputs, prompt-end logits, aligned continuation logits and generated IDs. Localize the first disagreement.
- Check ordinary model loading, explicit capability errors, allowed fallback, context limits, sampling coordinates, cancellation, cleanup, repeated execution and request isolation. Verify the original four EI captures are unchanged.
- Give the new model its own captures and replay receipts. Validate each advertised numerical mode and backend independently. Treat quantization, chat serving and speculative decoding as separate qualifications.

**Exit** — A compatibility matrix identifies exactly which model, runtime and settings passed. Keep an unsupported combination unavailable. Failure to meet one numerical mode’s contract cannot be hidden behind a different mode.

### DT8 · Measure the user-visible result and decide on release

**Lead — EI with NNJava and BurrToken.** Use the existing isolated measurement protocol on Larry’s M4 Max, with coordinated locks, matched ordering, noise controls and separate correctness runs. Use the same original prompts, completion policy and output lengths. State the actual depth and include both 4K and 32K when supported. Report unqualified depths explicitly. Use the matched host protocol with exclusive measurement windows, stability controls and interleaved baseline and candidate runs. Record excluded samples and keep valid slow states.

| Comparison | Decision it informs |
| --- | --- |
| Same dynamic checkpoint at K = 0 versus enabled | Does grouping pay for selection and composition on this runtime? |
| Best ordinary model versus the dynamic candidate at matched quality | Would a user benefit from choosing the dynamic model? |
| Training cost at matched quality and compute | What is the cost of obtaining that benefit? |

Include end-to-end time to first token, prefill per original byte and base ID, generation rate, total request latency, peak memory and allocated KV bytes. Break out ranking, composition and transfer for diagnosis. Treat the historical EI speed projections as hypotheses. Report mixed results by workload.

**Exit** — Recommend release only for settings with reproducible benefit, acceptable quality, verified interoperability and a tested rollback. Record separate approval decisions for library publication, model distribution and EI adoption. A research-only outcome is valid.

### DT9 · Consider growing sessions separately

**Leads — BurrToken and EI. NNJava owns any retraining.** This optional phase follows the single-request evidence. Require incremental boundary evidence from BurrToken and compatible EI prefix reuse semantics. Freeze completed segments, keep the mutable tail private and enforce a cumulative budget. If training used only whole-prompt ranking, test the serving mismatch before reuse and retrain if needed.

**Exit** — Demonstrate deterministic plans across transport chunking, edits and rollback. Verify replay, cache isolation, physical reclamation and net latency after charging for recomputed rows. A failure leaves the single-request capability independently usable.

## 5. Decision records and release order

For each phase retain the owner, input identities, evidence, exclusions, failures, unresolved dependencies and decision. Use **advance**, **revise**, **inconclusive** or **stop**. Changes to a frozen plan require a visible amendment and appropriately fresh evidence.

| Review point | Decision |
| --- | --- |
| DT0 | Approve, revise or park the bounded experiment. |
| DT4 | Decide whether additional training is justified. |
| DT5 | Decide whether the quality evidence justifies EI work. |
| DT8 | Decide availability by model, depth, precision and backend. |
| DT9 | Decide session reuse independently. |

For a supported release, publish and verify the required BurrToken capability first. Pin it in both consumers, recheck the qualified NNJava export and verify EI against the exact distribution candidate. Make the compatible EI version available before advertising the model for general use. Retain the prior ordinary model and runtime pins for rollback. Never reinterpret a dynamic checkpoint as an ordinary one unless its manifest explicitly permits that mode.

**Immediate recommendation** — Keep the two preparation tracks independent, review X15d evidence at DT0 and defer production EI changes until a model earns the handoff. No current BurrToken or EI release waits on this roadmap.

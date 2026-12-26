# Dynamic tokenization in NNJava

## Architecture and cross-repository contracts

**Proposed architecture · Revision 0.1 · 19 December 2026**\
**Design owner** — NNJava · **Contract partners** — BurrToken and ExpressoInference (EI)

[Concept](../concept/NNJava-Dynamic-Tokenization-Concept.md) · [Phased roadmap](../roadmap/NNJava-Dynamic-Tokenization-Roadmap.md)

This document defines a research architecture. It reserves no release number, changes no existing API and authorizes no implementation. Names for records and policies describe their meaning. Their Java types, packages and on-disk representation remain open.

## 1. Architecture decision

**Compress the visible prompt. Predict ordinary tokens.** Train a decoder and a small neural network called the *composer* together. The composer turns an ordered sequence of base input embeddings into one vector. The model learns when two almost identical names, such as `readTimeout` and `readTimeOut`, require different answers.

The first model targets Java source completion. It uses a fixed base vocabulary, deterministic grouping, ordinary causal attention and an ordinary output head. There are no permanent IDs for newly formed groups. The pilot accepts one complete input per request. Incremental prompt edits, shared prefix caches, speculative verification and learned segmentation are future questions. Emitting ordinary answer IDs as they are committed remains compatible with this scope.

The key architectural choice is **where the state lives**. BurrToken owns the rule for constructing groups. NNJava owns the learned interpretation of a group. EI owns its execution and lifetime inside a request. A trained checkpoint can be evaluated in NNJava before EI supports it.

### Evidence and limits

The X15a–X15c Java study found that the strict recursive selector removed 6.77% of original positions in its 4K workload and 3.92% in its 32K workload at 16 rules. Those workloads averaged 3,504 and 28,378 original IDs. These are compression counts on historical byte windows. They establish neither training savings nor inference quality. The proposed first selector is the simpler frequency method, whose strict results must be measured separately.

X15d studies substitution into a frozen model. A failure there may identify a distinction the composer needs to learn. A selector that rarely finds useful groups, however, leaves little work to save even with perfect representations.

## 2. Ownership and dependency direction

| Decision | Authority | Obligation of the other components |
| --- | --- | --- |
| Base ID meanings, byte decoding, piece boundaries and protected controls | BurrToken | Both consumers pin the definition and explicit encode options. |
| Eligibility, ranking, budgets, tuple identity and expansion | BurrToken | NNJava selects supported policies. EI uses the exact policy declared by the checkpoint. |
| Corpus, prompt cut, labels, packing, loss and optimization | NNJava | BurrToken receives the visible prompt. EI has no training dependency. |
| Composer math, tensor layout, position policy and reference outputs | NNJava | EI implements a compatible forward pass and verifies it against exported examples. |
| Checkpoint export and vocabulary row correspondence | NNJava | An optional NNJavaBridge conversion preserves the contract. EI validates the result independently. |
| Runtime capability checks, chat rendering, execution, KV allocation, sampling and replay | EI | NNJava uses pinned, already rendered chat fixtures if chat support is added. |
| Numerical qualification | Each producer for its own artifacts | BurrToken certifies plans. NNJava certifies reference behavior. EI certifies each runtime configuration. |

BurrToken remains a standalone Java library with no model tensors or GPU dependency. Both consumers can import it independently. The checkpoint and evidence cross the repository boundary as data. EI requires neither an NNJava runtime nor an online call to a trainer. Existing kernel libraries remain implementation dependencies of their respective consumers.

```mermaid
flowchart TD
    D["NNJava · split a training example"]
    B["BurrToken · plan the visible prefix"]
    T["NNJava · train composer and decoder"]
    M["Checkpoint, manifest and reference cases"]
    P["EI · prepare the complete prompt"]
    R["BurrToken · plan the live prompt"]
    E["EI · compose and prefill"]
    Y["EI · generate ordinary IDs"]
    D -->|Prompt only| B
    D -->|Target IDs| T
    B -->|Groups and spans| T
    T --> M
    P --> R
    R -->|Same plan contract| E
    M --> E
    E --> Y
```

## 3. BurrToken’s prompt plan

### 3.1 Inputs and invariants

A call receives a canonical tokenizer definition, explicit options, one complete visible prompt or an equivalent verified encoding, and a grouping policy. An offline NNJava pilot may read plans exported from a pinned BurrToken research build. The same conformance cases must pass before replacing that build with a published runtime. A saved plan is valid only for the exact visible prefix, tokenizer and policy that produced it. Replan when a rotating training cut changes the prefix.

| Record | Minimum content |
| --- | --- |
| Source identity | Definition digest, profile, options, control treatment, encoding convention and original ID count N. Record the library build separately. |
| Policy identity | Version, selector, rule budget K, maximum tuple length L, eligibility and tie rules, overflow behavior, plus dictionary identity if used. |
| Original sequence | Ordered base IDs, ordinary piece boundaries, protected controls and byte coordinates where defined. Synthetic controls can lack a source byte span. |
| Retained sequence | M ordered rows, each with a half-open original ID span, kind and base ID or local tuple reference. |
| Tuple table | Distinct ordered groups of base IDs in first-use order. Each reference belongs to one plan. |
| Accounting | Rules considered and applied, groups used, occurrences, expansions, N, M and the canonical plan digest. |

Spans partition the original sequence once, without gaps or overlap. Every ordinary piece keeps at least one row. A control remains a singleton. Groups cannot cross a piece, control, prompt, document or packed-example boundary. Expanding all rows must recover the exact original ID sequence. Verify original bytes from raw token bytes where defined, including whitespace and partial UTF-8 characters. A display decoder may apply cleanup.

The canonical digest covers semantic inputs, all ordered spans, tuple contents and effective policy. Define field order, integer widths, byte order, framing and version in the shared specification before producing golden digests. Keep build provenance outside semantic equality. Provide one fixture in which tuple references are renumbered and verify that canonical first-use numbering restores the same digest. Never rely on address identity, hash-table iteration order or the local tuple index alone.

### 3.2 Candidate selection

- **Bv** counts eligible adjacent original pairs across the prompt once, removes invalid candidates before ranking and applies the fixed ranked prefix. A selected rule still consumes budget if earlier replacements removed every match.
- **Dv** recomputes eligible frequencies after each rule. New groups may participate in later pairs. Validate every intermediate concatenation.
- **Frozen dictionary** applies an ordered list learned on training projects only. Bind the list, construction procedure and profile to a digest.

Count overlapping candidates. Replace disjoint matches left to right. Break equal counts by ascending lexicographic order of the two expanded ID tuples. Require valid UTF-8 for each new group. Preserve all original singleton IDs. Enforce L before ranking. K counts rules per prompt, independent of group length and occurrence count. Bv produces pairs, so its effective maximum length is two.

A zero budget gives M = N. When no pair qualifies, emit the unchanged plan and record why. If an explicitly supported expansion rule restores a span to base IDs, finalize its rows, positions and digest before model execution. A malformed plan or incompatible checkpoint is an error. Silent policy substitution would invalidate the experiment.

## 4. NNJava’s training architecture

### 4.1 Choose the boundary before grouping

Partition projects into training, development and held-out sets before forming windows. Keep related files together. NNJava owns the cut between visible prompt and answer. Choose it without consulting the answer. Tokenize the prompt as it would appear to EI. Retokenize an affected trailing piece whenever a stored document encoding disagrees with that cut. Pin the answer-boundary convention.

The planner receives only the prompt. The budget, any prompt truncation and the decision to expand a group must also be independent of the target. A causal attention mask cannot repair a ranking that has already seen the answer. For supervised chat training, retain the template identity and rendered boundaries for later EI replay.

Let the visible prompt have N original IDs and M retained rows. Let the ordinary answer have T IDs, including a terminal ID only when specified. With a nonempty prompt, the training input has M + T − 1 rows. The loss has T targets.

| Model row, zero based | Input | Supervision |
| --- | --- | --- |
| 0 through M−2 | Earlier prompt rows | Masked |
| M−1 | Final prompt row | First answer ID |
| M through M+T−2 | Preceding ordinary answer IDs | Next answer ID |
| Padding | No content | Masked and excluded from attention |

For a one-ID answer only the final prompt row contributes loss. Reject empty supervised targets. Require an explicit beginning control when an otherwise empty prompt is allowed. Apply a causal mask independently within each packed example, reset positions and prevent attention across examples. Normalize cross-entropy by the number of scored original answer IDs.

Rotate cuts across training exposures. Preserve an uncompressed share of training examples so the same checkpoint can be evaluated at K = 0. Use the same cuts, target IDs, data order and loss masks for the paired ordinary model. Report the cost of rereading overlapping prompts. A separate all-token training objective would need its own causal grouping design.

### 4.2 A bounded first composer

The proposed reference uses an order-sensitive projection with a residual mean. It is small enough to inspect and can represent a tuple it has never seen. Let d be the decoder width and r a smaller hidden width. The base embedding table supplies each member vector. For a group of length ℓ, compute

$$g(x_1,\ldots,x_\ell)= \frac{1}{\ell}\sum_{i=1}^{\ell} E[x_i] + W_o\,\mathrm{tanh}\!\left(b_\ell + \frac{1}{\ell}\sum_{i=1}^{\ell} W_i E[x_i]\right).$$

Each slot has its own projection of shape r × d. The length bias has r entries and the output projection is d × r. Choose r and the supported lengths in the experiment plan. The residual mean supplies a transparent baseline. Slot-specific projections let the model distinguish reversed tuples. Apply the projections to the flattened tuple in original order. Two merge histories for the same tuple therefore share one representation. The formula is a proposed starting point, with no claim of superiority over other composers.

Singletons and controls bypass the composer. Apply no group-specific dropout in the reference. Compute each distinct tuple once per example, scatter its vector to each occurrence and apply the decoder’s normal position convention separately. Sum all occurrence gradients into the shared computation, including gradients to the member embeddings. Discard cached vectors after the forward/backward step. No gradient passes through discrete ranking.

NNJava trains the embedding table, composer, decoder and ordinary output weights jointly from initialization in the main experiment. A frozen-backbone comparison trains the composer alone. Tied input/output weights retain their declared relationship. The number and meaning of the output IDs stay fixed. An identifier grouped on input must still be generated as the actual sequence of ordinary IDs.

### 4.3 Decisive training tests

| Risk | Test and expected outcome |
| --- | --- |
| Future information changes the plan | Replace the answer with repetitions of a rare prompt identifier. With stochastic operations disabled, prompt IDs, plan, vectors, positions and first-answer logits remain unchanged. |
| Packed records influence each other | Replace or move the neighboring example and vary padding. The example’s plan and reference predictions remain invariant under the declared comparison. |
| Reuse loses gradients | Compare a repeated group against independent recomputation at every occurrence. Check loss, embedding gradients, composer gradients and a single optimizer update. |
| Order is discarded | Use reversed tuples and a controlled asymmetric projection. Verify the expected distinction. Keep the mean-only control to expose order-insensitive behavior. |
| Label shift | Score one- and two-ID answers by hand. Change a future answer ID and verify earlier predictions remain unchanged. |
| Stale saved state | Reload a training checkpoint and replay the next deterministic batch. Compare its cuts, policies, masks, losses and updated weights under the resume contract. |

## 5. EI execution and position accounting

EI resolves the model’s declared mode, validates tokenization and context capacity, obtains the finalized plan and supplies one embedding row per retained position. It stores KV entries in contiguous logical slots regardless of physical paging. It generates ordinary IDs using the existing output vocabulary, sampler and decoder.

**Keep three coordinates separate.** The original ID index describes the source. The rotary position controls the model’s positional encoding. The KV slot locates stored state. The proposed sampler retains the original absolute token index as its position key, subject to EI contract review.

For example, take `BOS a b + a b =`. One Bv rule selects `(a,b)` twice. N is 7, M is 5 and only one vector needs composition.

| Coordinate | Prompt | First generated ID when fed back |
| --- | --- | ---: |
| Original span ends | 0, 2, 3, 5, 6 | 7 |
| Dense KV slots | 0, 1, 2, 3, 4 | 5 |
| Compact rotary positions | 0, 1, 2, 3, 4 | 5 |
| Span-end rotary positions | 0, 2, 3, 5, 6 | 7 |

For generation index j starting at zero, sample using logical position N + j. On feedback, store in slot M + j and rotate at M + j for compact or N + j for span-end. The last prompt row predicts the first generated ID. Training and serving must agree on one rotary convention per candidate. Never pad gaps with dummy tokens. If a backend couples slots and positions, it must reject unsupported span-end execution.

Check original input limits, rotary range and allocated KV capacity separately, allowing for the requested completion. Bound plan storage and the temporary group matrix before allocating. If U is the number of distinct live groups and s is the number of bytes per embedding element, their output matrix alone requires U × d × s bytes. Charge any additional staging rows, indices and workspace separately. Grouping alone gives no entitlement to a longer context. The first release candidate, if any, supports only the configurations explicitly qualified.

## 6. Export, compatibility and replay

### 6.1 Artifact boundaries

| Artifact | Producer | Required contents |
| --- | --- | --- |
| Plan fixtures | BurrToken | Approved example inputs, tokenizer identity, expected IDs, controls, tuple table, spans, plan digests and failure cases. |
| Resumable training checkpoint | NNJava | Model and optimizer state, data and split identities, cut schedule, grouping policy, RNG state and training progress. Private to training. |
| Inference bundle | NNJava | Backbone, input table, composer and output tensors, checksums, shapes, precision, tying rules and a versioned manifest. No optimizer or corpus. |
| Reference cases | NNJava | Ordinary and grouped inputs, expected embeddings, row order, rotary positions, representative logits and output IDs with comparison rules. |
| Qualification and receipt | EI | Exact bundle and runtime identities, supported modes, plan and fallback details, numerical comparisons, performance evidence and rollback target. |

The manifest binds the tokenizer definition and options, policy versions, selector and permitted budgets, tuple lengths, dictionary identity when applicable, composer math and precision, position convention, logical and physical limits, ordinary-mode capability and output row mapping. Preserve base token ID to tensor row correspondence across conversion. Use a local research bundle first. Any public format or GGUF extension requires a separate decision.

### 6.2 Runtime decisions

| Condition | EI behavior |
| --- | --- |
| Ordinary model with no dynamic declaration | Use the unchanged ordinary path. Reject an explicit unsupported dynamic request. |
| Compatible dynamic bundle and permitted policy | Execute the declared path and record the effective plan. |
| Valid dynamic bundle with unavailable optional capability | Use ordinary mode only when the model declares it supported and the caller allows it. Record the reason and recheck capacity. Otherwise decline the request. |
| Wrong digest, missing required tensor, invalid span, unknown required semantics or inconsistent row map | Reject before evaluation. A fallback cannot repair invalid model data. |

EI records the identities of the model, composer, tokenizer, policy, position convention, numerical mode and backend, plus requested and effective budgets, N, M, expansion counts, plan digest, template identity if used and sampler settings. A digest supports comparison. Replay also requires authorized access to the original inputs. Avoid logging source text, reversible tuples or embedding values in normal receipts.

The plan, temporary group vectors and in-flight input buffers belong to one request. On cancellation, stop new submissions and defer recycling until outstanding device work has released every reference. Drop the plan and clear any private retained scratch on success, cancellation and failure. Only immutable model state is eligible for sharing in this design.

### 6.3 What exactness means

1. **Representation** — Identical IDs, controls, spans, tuple expansion and plan identity across approved producers for the same settings.
2. **Ordinary execution** — Preserve EI’s existing four frozen captures. Test the actual embedding-injection path using unchanged rows at K = 0, even when the optimized route would bypass it. Require agreement with the same checkpoint’s ordinary lookup path under its numerical contract before scoring grouped inputs.
3. **Grouped execution** — Give each supported configuration its own captures. Specify cross-runtime tolerances before comparing tensors. Require byte identity wherever EI advertises it, including for the composer. Approximate agreement alone cannot qualify fast exact mode.
4. **Model quality** — Evaluate different budgets and separately trained checkpoints against matched targets. Their logits may differ. Requalify any quantized export independently.

### 6.4 Later support for growing prompts

BurrToken can certify which pieces have closed. EI alone can authorize KV reuse. The X15 safe-append 32K sample lost 93.94% of otherwise stable compressed positions under whole-request reranking at 32 rules. Keep this behavior out of the initial serving path for growing sessions.

A later policy would freeze completed segments, retain a mutable tail, bind a cumulative budget to the sequence and preserve tuple meanings. Require compatible model, policy, vectors, positions, segment history and isolation scope for cache reuse. Test identical transcripts under different transport chunking, edits and rollback. Count recomputed rows and memory growth as well as final compression.

## 7. Architectural decisions reserved for review

| Decision | Proposed starting point | Revisit when |
| --- | --- | --- |
| Selector and positions | Bv at 16 rules, compact, with K = 0 support | Verified strict counts or X15d expose a better tradeoff. |
| Composer | Slot-specific projections with a residual mean | Copy failures or measured vector cost justify added complexity. |
| Runtime support | Complete Java prompts and one validated precision | Additional data, formats or backends have independent evidence. |
| Packaging | Local versioned research artifact | The quality and portability gates justify a supported release format. |

The [roadmap](../roadmap/NNJava-Dynamic-Tokenization-Roadmap.md) defines the evidence for each decision. The [concept](../concept/NNJava-Dynamic-Tokenization-Concept.md) contains the source studies, archived evidence identity and related literature.

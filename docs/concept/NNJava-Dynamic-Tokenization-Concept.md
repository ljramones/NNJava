# Training NNJava models with dynamic tokenization

**Concept for review · Revision 0.1 · 19 December 2026**\
**Proposed home** — NNJava · `docs/concept/NNJava-Dynamic-Tokenization-Concept.md`\
**Scope** — Research direction for BurrToken, NNJava and ExpressoInference (EI). No implementation, release dependency or change to EI’s numerical contract is authorized.

## 1. The proposal

Train a model to **read a recurring sequence of subwords in one input position while continuing to write ordinary tokens**. Start with Java source, where a model may need to reproduce a long identifier exactly hundreds of lines after its declaration.

BurrToken chooses which adjacent subwords to group. NNJava trains a small neural network, called the **composer**, to turn each ordered group into an input vector. EI runs the trained composer and the model using the same grouping rules. The base vocabulary remains the common language for datasets, generated text, sampling and decoding.

The research question is whether **training with compressed prompts from the beginning** preserves more useful information per input position than compressing prompts for an existing model. The first decision is whether to run a small, matched NNJava experiment. The long-term objective is lower end-to-end cost at a given level of task quality.

### A concrete example

Suppose a Java identifier appears twice and BurrToken represents each occurrence with three ordinary IDs, shown as `u v w`. This is a schematic split. The actual profile determines the pieces and IDs.

| Representation | Prompt sequence | Positions |
| --- | --- | ---: |
| Ordinary input | `BOS u v w + u v w =` | 9 |
| Grouped input | `BOS G + G =` | 5 |
| Original positions retained at span ends | `0 3 4 7 8` | 5 |

Here `BOS` marks the beginning of the sequence and `G` refers to the ordered tuple `(u,v,w)` inside this request. NNJava’s composer computes one vector and uses it twice. The model still processes each occurrence at its own position and in its own context. If the answer contains that identifier, the model must predict `u`, then `v`, then `w` through its ordinary output head.

The grouping record can recover every original ID. The learned vector may lose distinctions such as case or ordering. **Exact reconstruction of the record and accurate use of the vector are separate tests.**

## 2. Why investigate this now?

The X15a–X15c study counted positions that BurrToken 1.0.0 could combine within existing piece boundaries. The Java results below use recursive selection with valid UTF-8 required at every new merge. The budget counts pair rules per request.

| Java workload | Rules | Positions removed | Mean positions saved per request | Mean distinct groups to represent |
| --- | ---: | ---: | ---: | ---: |
| 4K · 300 requests | 16 | 6.77% | 237 | 13.49 |
| 4K · 300 requests | 32 | 9.02% | 316 | 25.66 |
| 32K · 32 requests | 16 | 3.92% | 1,113 | 14.28 |
| 32K · 32 requests | 32 | 5.37% | 1,525 | 28.47 |

At 16 rules, each distinct group accounts for about 18 saved positions at 4K and 78 at 32K. The longer prompts could justify a more expensive composer. Actual vector construction, memory use and prefill latency remain unmeasured. The workload names denote byte windows averaging about 3,504 and 28,378 original IDs. Missing project identities limit generalization.

**X15d and this proposal answer different questions.** X15d investigates what a frozen Llama 3.1 8B Instruct model can do with substituted input vectors. Its results can guide the controls, position policy and failure cases here. A weak frozen-model result could strengthen the case for joint training. A failure to find enough eligible positions would instead put the grouping policy in question.

Training can help the model tolerate a particular grouping. It cannot increase the position savings available under the same grouping rules. More aggressive compression would require a separately evaluated change to those rules.

## 3. Responsibilities and boundaries

| Owner | Owns | Hands off |
| --- | --- | --- |
| **BurrToken** | Canonical tokenization and decoding, byte spans, piece and control boundaries, deterministic pair selection, rule budgets, tuple expansion and conformance fixtures. | A request-local plan that both consumers can reproduce from the same input, profile and policy. |
| **NNJava** | Dataset splits, prompt and target boundaries, model architecture, composer parameters, gradients, optimization, position policy, quality evaluation and checkpoint export. | Trained weights, the model’s supported input policies and reference examples for EI. |
| **ExpressoInference** | Chat rendering, runtime capability checks, invocation of BurrToken, execution of the exported composer, position assignment, prefill, KV storage, generation, sampling and replay receipts. | Ordinary generated IDs and text, plus evidence of the exact model and input policy used. |

**BurrToken owns the grouping algorithm.** It has no dependency on tensors, training, model weights or a GPU. NNJava specifies which policies the checkpoint supports. EI validates and executes that specification. Neither consumer maintains its own pair-ranking algorithm.

**NNJava owns the model definition.** Its reference forward pass defines the composer’s behavior. EI can optimize the inference implementation through the existing kernel stack and must prove agreement at the export boundary. EI needs no optimizer, training runtime or network call to NNJava. If a bridge is used for packaging, it carries the same contract.

Each environment invokes its own copy of the same versioned BurrToken library. During training, only the prompt enters the grouping algorithm. The target goes directly to NNJava’s training objective.

```mermaid
flowchart TD
    T["NNJava splits a training example"]
    BT["BurrToken plans the training prompt"]
    L["NNJava trains the composer and decoder"]
    R["EI renders a request"]
    BR["BurrToken plans the live prompt"]
    E["EI executes the trained model"]
    O["Ordinary output IDs and text"]
    T -->|Visible prefix| BT
    T -->|Target IDs| L
    BT -->|Groups and spans| L
    R -->|Complete prompt| BR
    BR -->|Groups and spans| E
    L -->|Checkpoint and manifest| E
    E --> O
```

For chat training, NNJava consumes already rendered examples with a pinned template identity and answer boundary. EI retains responsibility for live template rendering. The conformance set must show that the two paths produce the same prompt IDs. Plain Java completion needs no chat template.

## 4. What crosses the boundary

### The request plan from BurrToken

Keep the canonical ID sequence. Describe each retained input position by its half-open original ID span, byte span where applicable and kind — singleton, protected control or grouped tuple. Store each distinct tuple once per request. Preserve order and cover every original position exactly once. A temporary tuple index has meaning only within its plan.

Start with the two X15 selectors. **Bv** ranks eligible original pairs once. **Dv** updates the ranking after each merge. Both filter invalid UTF-8 concatenations before selection, use the same deterministic tie rule and preserve ordinary singleton IDs even when one ID contains only part of a character. Never merge across a piece, protected control, document, packed example or prompt boundary. The zero-budget plan preserves all IDs.

Store canonical IDs and piece boundaries with the training data. NNJava can then vary the budget without rewriting the corpus. Require parity between plans built from stored boundaries and plans built directly from the same prompt text. Recompute any boundary affected by a new cut.

Version the policy, including the rule budget, maximum group length, tie order and handling of unsupported spans. Use an explicit, reproducible expansion to base IDs for a span the model cannot compose. Recompute the realized position count after expansion.

### The checkpoint from NNJava

Ship the backbone and composer together with a versioned manifest. Include the base tokenizer profile and digest, selector versions, trained budgets and length bounds, composer architecture and weights, tensor shapes and precision, position convention, context limits, permitted ordinary-input mode and output vocabulary identity. Provide reference inputs, plans, vectors, positions and continuation logits. Specify tolerances by precision and backend before qualification.

The first prototype can use a local research bundle. A public GGUF extension or new file format is a later decision. An ordinary GGUF supplies no evidence that a model supports this feature. An incompatible or incomplete bundle must produce an explicit compatibility result. EI may use the ordinary route only if the model declares it supported and the caller permits that choice.

## 5. How NNJava would train the model

### Protect the prediction boundary

A document-wide frequency ranking can leak information about an answer into the representation of its prompt. A causal attention mask cannot undo that leak. **Split the example before selecting any merges.**

1. Choose a source document and a cut using a rule independent of the answer. Establish the prompt exactly as it would be available at inference. Tokenize it independently. Where tokenizing the whole passage changes its final prompt IDs, use a verified split or tokenize the two segments under an explicit boundary policy. Keep the target IDs separate.
2. Give BurrToken only the visible prompt. Select a supported budget, including zero in a share of training examples. Compose the selected groups. Keep the answer in ordinary IDs.
3. Have the last prompt position predict the first answer ID. For subsequent predictions, supply only the preceding answer IDs under the causal mask. Score each answer ID once. Mask prompt and padding losses and isolate examples in packed batches.
4. Rotate the cut across training exposures so different passages receive supervision. Apply the same cuts, masks and target counts to the matched ordinary baseline.

**Leakage test.** Hold the prompt and settings fixed. Replace the entire target with repetitions of a rare prompt identifier. The plan, prompt vectors, positions and first-answer distribution must remain unchanged in deterministic evaluation. Repeat with another example packed beside it.

This objective supports pretraining from ordinary source files by treating the visible prefix as context and the next span as the prediction task. It also supports instruction tuning with an explicit answer boundary. A future objective that scores every position in one pass would need a separately verified causal grouping policy.

### Learn a representation for unfamiliar groups

Start with a small, order-sensitive composer shared by all groups. It reads the original embedding rows in tuple order, incorporates length and within-group position, and projects to the backbone’s input width. Compute each distinct group once per example and accumulate gradients from every occurrence. Singletons and controls use the original embedding lookup.

Train the composer, embedding table and backbone jointly from initialization in the main experiment. The pair choices are deterministic and receive no gradient. The training signal comes from ordinary answer-token cross-entropy. For example, if the composer blurs `readTimeout` and `readTimeOut`, an exact-copy task penalizes the wrong case through the same output head used for every other answer. A later ablation can add teacher guidance at aligned answer predictions if copying suffers. Charge any teacher work to training cost.

The usual output vocabulary and ID meanings remain fixed. A newly trained model learns its output weights normally. Repeated groups have no permanent vocabulary entries. Keep composed vectors local to the current forward pass during training, since an optimizer update can change their values. Compare gradients against a reference that recomputes the vector at every occurrence to catch accidental detachment or missing contributions.

### Measure the right savings

If only the prompt is compressed, a 4,096-position prompt reduced by 8% followed by 1,024 ordinary answer positions removes about **6.4% of the combined training positions**. Padding back to the original shape can erase the compute benefit. Count the actual work after packing, the composer’s backward pass and the number of supervised targets. Report training cost separately from inference savings.

## 6. How EI would run it

EI renders the complete prompt, asks BurrToken for the declared plan, creates the distinct group vectors and supplies one row per retained position. It stores KV entries densely. Generated tokens always use ordinary embeddings, the base output head and existing sampling logic.

| Position policy | Prompt with N original IDs and M retained rows | First continuation position |
| --- | --- | ---: |
| Compact | Consecutive rotary positions from 0 through M−1 | M |
| Original span end | Each row uses the last original index in its span | N |

Train and serve a given candidate with its declared convention. Test the alternatives as matched experiments. Keep the sampling counter tied to the declared logical generation position, independent of a KV storage slot. Validate the model’s logical context limit and physical KV capacity separately. A smaller cache alone does not qualify a longer context window.

**Determinism.** Existing EI models retain their existing paths and four frozen captures. For a dynamic model, verify zero-budget identity against the ordinary path of that same checkpoint. Qualify nonzero budgets with their own captures and replay contract. Record tokenizer version and digest, model and composer identity, selector, budget, position and fallback choices, plan digest, numeric mode and sampling parameters. Replaying a fixed policy and matching a different policy’s logits are distinct requirements.

**Growing conversations.** Begin with complete, single-request prompts. At 32 rules, whole-request reranking invalidated 93.94% of previously stable compressed positions in the 32K safe-append sample. Before enabling prefix caching, freeze completed segments, retain an editable tail and test the same transcript under different transport chunking, edits and rollback. Keep request mappings private. Cache reuse must match the model, policy, vectors, positions and segment history.

## 7. The experiment that would justify adoption

Use a small decoder that NNJava can train repeatedly. Start with Java completion and reserve entire projects before windowing. Keep novel identifiers, similar names, numeric literals, whitespace-sensitive cases, long-range references and unseen tuples in the evaluation. Separate synthetic tests from held-out project results. Add prose and multilingual data before making broader claims.

| Comparison | Question answered |
| --- | --- |
| Ordinary model trained on identical prompt/answer splits | What does grouping change at equal supervision? |
| Same ordinary checkpoint with a frozen backbone and a trained composer | How much can the composer learn alone? |
| Jointly trained model with a fixed group dictionary | How much does request-specific selection add? |
| Jointly trained model using Bv or Dv, with 0, 16 and 32 rules | Does learning together help, and does recursive selection earn its cost? |

Use a common base profile, backbone size, data order and evaluation targets. Account for extra parameters and repeat promising findings across seeds. Compare both equal data exposure and equal total training compute. Include a parameter-matched ordinary control if added capacity could explain the result.

**Make three decisions in order.**

1. **Representation quality.** Compare continuation loss per original target ID and per byte, exact identifier and literal copying, code completion, and long-range retrieval. Report paired regressions by project, depth and whether the answer depended on a grouped span. Set tolerances before scoring. Keep zero-budget quality visible.
2. **Portability.** Replay the same exported fixtures in NNJava and EI. Require identical plans and positions, then check embeddings, logits, generated IDs and deterministic replay under the declared numerical contract. Requalify quantized artifacts separately.
3. **System value.** On Larry’s M4 Max, measure latency to first token, prefill per original input byte or base ID, generated tokens per second, peak memory, allocated KV bytes and total request latency. Include tokenization, ranking, composition, transfer and fallback. Use matched requests at both depths and the established isolated measurement protocol.

Advance the simplest candidate that meets the quality criteria and produces a repeatable end-to-end benefit. If a fixed dictionary performs equally well, prefer it. If grouping saves positions but loses critical copy accuracy or consumes its savings in overhead, stop that approach. The earlier EI speed projections are planning scenarios only.

## 8. Recommendation and references

Keep this concept in NNJava’s research backlog. For the first comparison, use Bv with 16 rules, a zero-budget control and compact positions. Carry Dv, 32 rules and original span-end positions as comparisons, subject to X15d findings. Review X15d first, then decide whether to authorize the small paired training study. BurrToken’s normal releases and EI’s existing qualification work can proceed independently. Learned segmentation, dynamic output vocabularies, online adaptation and broader piece boundaries remain separate research questions.

### Evidence behind the proposal

- **BurrToken X15a–X15c**, local review and external assessment, 19 December 2026. The Java table uses the strict Dv rows in `per-document.csv` joined to `data.csv`. Prefix reuse uses the K = 32 safe cuts in `prefix.csv`. Review archive SHA-256 `8b31532c4aa4fa3080fdb97a3054b21b28cb48fcdbb63211fcd48933833f95c8`.
- **Feher, Vulić and Minixhofer (ACL 2025)**, [Retrofitting Large Language Models with Dynamic Tokenization](https://aclanthology.org/2025.acl-long.1444/). The prompt-specific merging procedure and the original-output comparison in §4.2 motivate the input-only design.
- **Xu et al. (2026)**, [Compressing Sequences in the Latent Embedding Space](https://arxiv.org/abs/2604.15153). Their learned fixed-width grouping and model adaptation provide a close comparison for composing input vectors while retaining ordinary generation. Their group width differs from BurrToken’s rule budget.
- **Hwang, Wang and Gu (2025)**, [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955). H-Net explores learning the segmentation itself. The first NNJava experiment keeps segmentation reproducible in BurrToken and learns how to use the resulting groups.

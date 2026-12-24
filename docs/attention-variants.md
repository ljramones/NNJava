# Attention variants

Status of the attention and Transformer-variant work on `feature/attention-variants`. Everything listed as implemented is
a CPU reference built from NNJava's differentiable operations, so it trains with the existing tape. No GPU (Metal)
kernels have been written for these variants yet.

## Implemented

| Mechanism | Source | NNJava | Notes |
|---|---|---|---|
| Scaled dot-product, multi-head, MQA, GQA | Vaswani et al. 2017; Shazeer 2019; Ainslie et al. 2023 | `Attention`, `MultiHeadAttention` | Existing. MQA and GQA through `kvHeads`. |
| FlashAttention 1 and 2 (tiling, online softmax) | Dao et al. 2022; Dao 2023 | `TiledAttention.flash` | FlashAttention-2's arrangement: deferred normalization, causal blocks skipped. A CPU reference for the kernels. |
| Ring attention | Liu, Zaharia and Abbeel 2023 | `TiledAttention.ring` | Emulated: query shards stay put while key-value shards rotate around the ring. |
| Paged attention | Kwon et al. 2023 | `PagedAttentionCache`, `GpuPagedAttention` | Existing, CPU and GPU. |
| Additive | Bahdanau, Cho and Bengio 2015 | `AdditiveAttention` | `vᵀ tanh(W_q q + W_k k)`. |
| Multiplicative | Luong, Pham and Manning 2015 | `MultiplicativeAttention` | Dot and general scores, optionally scaled. |
| Cross-attention | Vaswani et al. 2017 | `CrossAttention` | Memory keys and values are projected once and reused. |
| Multi-head latent attention | DeepSeek-V2, 2024 | `LatentAttention` | Decoupled RoPE. Decoding caches only the latent and the shared RoPE key. |
| Sliding window | Beltagy et al. 2020; Jiang et al. 2023 | `Masks.slidingWindow`, `Masks.band` | |
| Sparse Transformer | Child et al. 2019 | `Masks.sparseTransformer` | Strided and fixed patterns, either component or their union. |
| Longformer | Beltagy, Peters and Cohan 2020 | `Masks.longformer` | Band plus global positions. |
| BigBird | Zaheer et al. 2020 | `Masks.bigBird` | Block window, global blocks and seeded random blocks. |
| Reformer LSH | Kitaev, Kaiser and Levskaya 2020 | `Masks.lsh` | Random-rotation hashing over several rounds. Exact same-bucket attention, without the sorted-chunk approximation. |
| Native Sparse Attention | Yuan et al. (DeepSeek) 2025 | `NativeSparseAttention` | Compression, selection and sliding-window branches with sigmoid gates and separate keys and values per branch. The first block and the two most recent are always selected. Only shared blocking is supported (compression block = stride = selection block): the paper's Eq. 9 for differing blocks is printed with an ambiguous sign. φ is a single learned linear map with a position embedding. Training and prefill only, with no decoding cache. |
| Top-k selection | | `Masks.topK` | Ties go to the earlier key. |
| DeepSeek Sparse Attention indexer | DeepSeek-V3.2-Exp, 2025 | `LightningIndexer` | `I(t,s) = Σ_j w(t,j) ReLU(q(t,j)·k(s))`. The KL warm-up loss is the caller's. |
| Linear Transformer | Katharopoulos et al. 2020 | `LinearAttention.attend`, `LinearAttention.State` | Associative, masked and recurrent forms, with the elu+1 feature map. |
| Performer (FAVOR+) | Choromanski et al. 2021 | `LinearAttention.Performer` | Positive random features, optionally block-orthogonal. |
| Linformer | Wang et al. 2020 | `LinformerAttention` | Sequence projections shared across heads, optional key-value sharing. |
| Gated linear attention | Yang et al. 2024 | `FastWeightMemory`, `GATED_LINEAR` | Per-key-channel decay. |
| DeltaNet, Gated DeltaNet | Schlag, Irie and Schmidhuber 2021; Yang, Kautz and Hatamizadeh 2024 | `FastWeightMemory`, `DELTA` and `GATED_DELTA` | |
| Attention sinks (learned) | OpenAI gpt-oss, 2025 | `BiasedAttention.attend`, `sinks` | A per-head logit in the softmax denominator that carries no value. |
| StreamingLLM | Xiao et al. 2024 | `Masks.streaming` | The first n keys plus a recent window. |
| ALiBi | Press, Smith and Lewis 2022 | `BiasedAttention.alibi`, `alibiSlopes` | Slopes follow the authors' code, including head counts that are not powers of two. Any additive bias can go through `BiasedAttention`. |
| T5 relative position bias | Raffel et al. 2020 | `RelativePositionBias` | Learned per-head biases over log-bucketed offsets, bidirectional or unidirectional, for use with `BiasedAttention`. |
| Hierarchical attention | Yang et al. 2016 | `AttentionPooling` | HAN's context-vector attention pooling, applied over words and then over sentences. The encoders are the caller's. |
| Bidirectional attention | Devlin et al. 2019 | `MultiHeadAttention` with `causal = false` | Existing. |
| Axial attention | Ho et al. 2019 | `AxialAttention` | Row attention, then column attention, each with its own multi-head attention. |
| Swin (shifted) window attention | Liu et al. 2021 | `SwinWindowAttention` | M×M windows with a relative-position bias table and a cyclic shift with region masking. Excluded positions are removed outright rather than given −100, which differs by at most e^−100. |
| Squeeze-and-excitation | Hu, Shen and Sun 2018 | `SqueezeExcitation` | Channel attention over [batch,channels,positions...]. |
| Graph attention (GAT) | Veličković et al. 2018 | `GraphAttention` | LeakyReLU scores over neighbours from a BOOL adjacency; heads concatenated or averaged. |
| Block Recursive Transformers (looped) | Marques et al. 2026, arXiv 2610.24998, §3 and Algorithm 1 | `BlockRecursiveTransformer` | S contiguous blocks of shared layers, each run R times before the next, with E = 0 or 2 unshared boundary layers. Decoding uses one KV cache per executed layer; the paper does not discuss caching. |
| Loopback Transformer (looped) | Ouyang et al. 2026, arXiv 2611.07226, §4.2 Eq. 16; checked against the authors' MIT code | `LoopbackTransformer` | Depth attention over RMS-normalized updates with a decay-only prior and learned per-read queries. λ = 1/4 in the paper; ε = 1e-6 as in the code. Extra inference iterations are not supported. |
| Falcon fast weight attention | Zhang et al. 2026, arXiv 2608.27763, §4 | `FastWeightMemory`, `FALCON_1`, `FALCON_2`, `FALCON_1A`, `FALCON_2A` | Next-latent pairing `(k_{t−1}, v_t)` with normalized step sizes. |

The sparse patterns are masks passed to `Attention.scaledDotProduct` as `allowed`. They decide exactly which keys each
query sees, but the attention is still computed densely, so they save no memory or time. Block-sparse execution
belongs to the GPU work.

`FastWeightMemory` and `LinearAttention.State` are recurrent scans built from differentiable operations. They are
reference forms, not chunk-parallel kernels.

## Verification

All checks are in `nnjava-integration-tests`, in `AttentionVariantsTest`, which has 26 tests.
- Each mechanism is compared with an independent double-precision reference written from its paper.
- Gradients are checked against central finite differences.
- Decoding through each cache or recurrent state reproduces the full pass, and splitting a sequence across two calls
  gives the same result as one call.
- Tiled and ring attention reproduce exact attention, causal and not, including tilings in which a query row
  sees no key inside a tile.
- Axial attention is checked against ordinary multi-head attention over the flattened grid, masked to rows and
  then to columns.
- Every test checks that no tensor outlives its use.
- `TransformerTest` still passes, unchanged.

## Not yet implemented

- **Sparse.** Native Sparse Attention with differing compression and selection blocks (Eq. 9 must be confirmed
  first), and its decoding cache.
- **Linear.**
  - Random Feature Attention needs sine and cosine operations, which NNJava does not have.
  - Falcon-3, the sliding-window mini-batch update.
  - Chunk-parallel forms of the recurrences.
- **Exact-efficient.** The Metal FlashAttention kernel. FlashAttention-3's Hopper-specific asynchrony and FP8 paths
  have no CPU or Metal counterpart.
- **Structural.** Spatial attention (CBAM), and Swin's patch merging and full hierarchy.
- **Looped architectures.** All except Block Recursive Transformers and Loopback; see the next section.
- **Metal kernels** in DynamisMLKernels and DynamisGPU.

## Looped architectures: sources

All twelve requested papers were found on arXiv under the requested names and dates. Their equations still have to be
checked against each PDF before implementation.

| Architecture | arXiv | Official code | Specified fully enough to implement |
|---|---|---|---|
| LOOM | 2610.01153 | Linked, but the link returned 404 | Partly: the routers are underspecified |
| Block Recursive Transformers | 2610.24998 | None | Yes: a schedule over standard blocks |
| LoopFold | 2610.35556 | None | The algorithm yes, the configuration partly |
| ARLoop | 2611.05234 | Yes, MIT | Partly from the paper; fully with the code |
| Loopback Transformer | 2611.07226 | Yes, MIT | Yes |
| Looped causal encoder–decoder | 2611.13378 | None | Partly |
| MoLo | 2611.41582 | None | Partly. It is a text-to-image flow model, not a language model. |
| Final-Loop Mixtures | 2612.04683 | None | Yes |
| LoopBit | 2612.15928 | None | Partly. It is a distillation of Qwen3.5-4B. |
| DeltaLoop | 2612.22671 | None | Mostly |
| Orthogonal Looped Transformer | 2612.24410 | None | Yes, except initialization |
| HelixLoop | 2612.24497 | None | Partly |

Two further papers came up while answering questions:
- **Graph-Looped Transformer** (arXiv 2612.23876) runs a complete graph of decoder blocks over several cycles, joined
  by feed-forward edge messages. Its code is public.
- **Falcon** (arXiv 2608.27763) is implemented above.

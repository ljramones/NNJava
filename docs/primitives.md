# NNJava GPU primitives

The `nnjava-gpu-primitives` module owns the ML kernels, precision contracts and device routing. It uses DynamisGPU for devices, dispatch, replay, general data-parallel kernels and shader compilation. The release numbers in the measurements below refer to the original DynamisGPU benchmarks. [General kernel reference](https://github.com/ljramones/DynamicGPU/blob/main/docs/primitives.md)

With the pinned releases installed in `MAVEN_REPOSITORY`, run `python3 tools/build_gpu_shaders.py` after changing a Slang source. The Apple fidelity job verifies the generated Metal, SPIR-V and reflection files byte-for-byte.

`nnjava-gpu-primitives` (module `org.dynamisengine.nn.gpu.primitives`) supplies exact and throughput kernels for `nnjava-backend-gpu`. Its Slang shaders are built with `dynamis-gpu-shaders`. Each primitive documents its numerical contract.

| Primitive | Does | Since |
|---|---|---|
| `GemmF16` | the GEMM family: FP16, BF16 or FP32 inputs, transposed A or B, batches, fused epilogues, skinny decode, small and grouped multiplies; FP32 or FP16 output | 1.2.0 (forms 1.4.0, family 1.8.0) |
| `Softmax` | row-wise softmax of FP32 scores, causal mask, FP32 or FP16 output; backward pass (1.12.0); valid-length masks (1.14.0) | 1.4.0 |
| `AttentionF16` | scaled dot-product attention for every head: `softmax(scale Q K^T + mask) V`; fused (flash, decode, grouped-query, paged) since 1.11.0, batched decode since 1.11.1, training forward and backward since 1.12.0 | 1.4.0 |
| `PagedKvCache` | a KV cache in fixed-size pages, shared across sequences with copy on write | 1.11.0 |
| `Activations` | FP32 activation functions and their backward passes, with striding and broadcasting | 1.10.0 |
| `QuantizedMatrix`, `Quantize` | block-quantized weights (Q8, Q4, Q4M; the K formats Q4K, Q5K, Q6K): CPU and GPU encoders and decoders, bit for bit | 1.9.0 (K formats 1.9.1) |
| `GgufBlocks` | llama.cpp's GGML blocks (Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K) to and from `QuantizedMatrix`, without loss | 1.9.1 |
| `Norms` | RMSNorm and LayerNorm per row, with an optional fused residual add; backward pass (1.12.0) | 1.10.0 |
| `CrossEntropy` | each row's cross-entropy against a GPU target, and its gradient (in place, ignore index) | 1.12.0 |
| `Optimizer` | AdamW and SGD steps, FP32 or FP16 gradients, a GPU gradient scale, an FP16 weight copy; bit for bit | 1.12.0 |
| `Rope` | rotary position embedding from a host table, positions on the GPU; backward pass (1.14.0) | 1.10.0 |
| `Embedding` | rows gathered by GPU-resident tokens from FP32, FP16 or quantized tables | 1.10.0 |
| `Sampler` | greedy, temperature, top-k and top-p sampling on the GPU, seeded (multi-group 1.10.1) | 1.10.0 |
| `QuantizedGemm` | matrix multiply with quantized weights, dequantized in the kernel, for decode and prefill | 1.9.0 |
| `GradientClip` | a fixed-order global squared norm over many tensors, and clipping by it on the GPU | 1.14.0 |
| `GpuNoise` (module `dynamis-gpu-noise`) | FastNoiseLite plain and domain-warped 2D and 3D grids, every noise, fractal, rotation, cellular and warp mode; see [GPU noise](#gpu-noise-dynamis-gpu-noise) | unreleased |

Every primitive since 1.7.0 publishes its accuracy contract as data (`contract(...)`, a kit `AccuracyContract`):
- **What it says:** the input types, the accumulation type, the output rounding, the order class and the bound.
  - **Order class:** `FIXED` gives the same bits on every device; `DEVICE` means the result is bounded.
  - **Bound:** exact against a named CPU reference, within ULPs, or a formula.
- **Measured:** the tests check each primitive against its contract on native Metal, MoltenVK and lavapipe.

Output types are `Precision.FP32` and `Precision.FP16`. FP16 output is the FP32 result rounded once to the nearest
half.

## `GemmF16`: the GEMM family

`C = epilogue(alpha * op(A) * op(B) + beta * C)`:
- **Layout:**
  - A is `m x k`, or `k x m` when transposed; B is `k x n`, or `n x k` when transposed.
  - A and B are FP16, BF16 or FP32 (`GemmF16.Input`, 1.8.0); C is `m x n`, in FP32 or FP16 (`Precision`).
  - All are row-major with leading dimensions in elements (`GemmF16.Shape`).
- **Use:**
  - **Linear layers:** with transposed B it computes `x W^T`, with the weights as stored, and a fused bias,
    activation, gate or residual.
  - **Decode:** for `m` up to 16 the skinny kernel streams the weights at close to memory bandwidth.
  - **Attention:** with a batch, it runs the per-head products in one dispatch.
  - **Backward pass:** with transposed A it computes the weight gradient `dY^T X`.
  - **Mixture of experts:** the grouped form runs every expert's multiply in one dispatch.
  - **Small networks:** batches of 16 x 16 or 32 x 32 multiplies, such as game-AI layers, run on the small kernel.

```java
try (GemmF16 gemm = GemmF16.create(device)) {              // FP16 A and B, FP32 C; create(device, Input, Precision)
    var shape = GemmF16.Shape.of(m, n, k, 1f, 0f);          // dense: lda = k, ldb = ldc = n
    gemm.encode(encoder, a, b, c, shape);                    // a, b: >= shape.aBytes(input), bBytes(input); c: cBytes(output)
}
var linear = GemmF16.Shape.ofTransposedB(tokens, out, in, 1f, 0f);       // C = X W^T, W stored out x in
var heads = GemmF16.Shape.ofTransposedB(seq, seq, headDim, scale, 0f).batched(numHeads);   // one Q K^T per head
var shared = GemmF16.Shape.of(m, n, k, 1f, 0f).withBatch(count, m * k, 0, m * n);         // stride 0: one B for all
var gradient = GemmF16.Shape.ofTransposedA(out, in, tokens, 1f, 0f);    // dW = dY^T X, dY stored tokens x out
```

- **Transposed B:** `Shape.ofTransposedB`, or `transposeB = true` with `ldb >= k`.
- **Transposed A** (1.8.0): `Shape.ofTransposedA`, or `transposeA = true` with `lda >= m`. Every algorithm but
  SKINNY takes it.
- **Batches:** `batched(count)` packs the matrices densely one after another; `withBatch(count, strideA, strideB,
  strideC)` sets the strides.
  - **Sharing:** a stride of 0 shares one matrix across the batch.
  - **Overlap:** C matrices may not overlap.
  - **Dispatch:** the batch is the dispatch's z dimension.
- **Column-major operands** (1.8.0): there are no column-major kernels. A column-major product is the row-major
  `C^T = op(B)^T op(A)^T`, which `Shape.columnMajor(m, n, k, lda, ldb, ldc, alpha, beta, transposeA, transposeB)`
  describes. Encode it with the buffers of A and B swapped.
- **FP16 output:** `Precision.FP16` computes in FP32 as above, then rounds the result once to the nearest half.
  Overflow gives infinity.
- **`beta == 0`:** C is not read (as in BLAS), so it may hold anything.
- **Buffer sizes:** transfers move whole 32-bit words, so round 2-byte buffers up to a multiple of 4 bytes.
- **Refusal:** `create` throws `UNSUPPORTED` on a device without `FP16` when the inputs or C are FP16.
- **Indexing:** element indices are 32-bit, so each operand, batch included, spans fewer than 2^32 elements.

### Algorithms

`GemmF16.create(device)` compiles every algorithm the device runs and picks one per shape;
`create(device, algorithm, input, output)` runs one algorithm for every shape.

| Algorithm | Runs on | Kernel | Order |
|---|---|---|---|
| `TILED` | every device | Slang (`gemm_body.slang`, `gemm_tile.slang`): 64 x 64 tiles, shared FP32 tiles and fused multiply-adds | fixed: `reference` |
| `SIMDGROUP_MATRIX` | native Metal on Apple7+ GPUs (`SUBGROUP_MATRIX_F16`); FP16 and FP32 inputs | MSL (`metal/gemm_f16_simdgroup.metal`): 8 x 8 hardware multiply-accumulate | the hardware's |
| `SKINNY` (1.8.0) | every device; `m <= 16`, A not transposed | Slang (`gemm_skinny_body.slang`): streams B once with every row of A | fixed: `referenceSkinny` |
| `SMALL` (1.8.0) | every device | Slang (`gemm_small_body.slang`): 16 x 16 tiles, one element per thread | fixed: `reference` |

- **The matrix kernel:** a group of four SIMD-groups computes a 64 x 64 tile, each SIMD-group a 32 x 32 quarter.
  - **Interior tiles** (`k` a multiple of 8) load 8 x 8 blocks straight from device memory; the caches serve the
    reuse. Transposed operands load their blocks transposed, in separate loops: testing the layout inside the loop
    cost about 15 %.
  - **Edge tiles** stage zero-filled copies in threadgroup memory.
  - **Why the direct loads:** staging every tile in threadgroup memory, a half at a time, ran at 3.7 TFLOP/s.
- **The skinny kernel** (the decode step of an LLM):
  - **B transposed** (the weights of a linear layer): a group of 256 threads computes 16 columns. Each column's k
    elements are split over 32 lanes in chunks of 8, and each thread computes 2 columns, so a value of A serves both.
  - **B not transposed:** a group computes 64 columns, 16 lanes of 16 threads, each thread 4 adjacent columns.
  - **The vector build:** with B transposed, every row on a multiple of 8 elements and the buffers at 16-byte
    offsets, A and B are read 16 bytes per lane. Otherwise they are read as 32-bit words. Both builds sum in the
    same order.
  - **Lanes:** they combine in a fixed tree in group memory, never through subgroup operations, whose width differs
    between devices.
- **The small kernel:** each thread sums its element's k products in order, as TILED does, so it is bit for bit
  `reference`. It wins wherever TILED's 64 x 64 tiles would be mostly padding or too few to fill the GPU.

### Inputs (1.8.0)

`GemmF16.Input`: FP16, BF16 or FP32. Every family has a kernel per input and output type, 30 Slang kernels in all.
- **FP16 and BF16:** they widen exactly to FP32 in the kernel (BF16 by a shift), and their products are exact in
  FP32. The fixed-order algorithms are therefore bit for bit their references on every device.
  - **BF16** is never narrowed to FP16, whose exponent range is smaller.
  - **Subnormals:** devices that flush FP32 subnormals (Apple GPUs) also flush BF16 subnormal inputs.
- **FP32:** products round, so each step is one fused multiply-add.
  - **The references** use `Math.fma`, and are bit for bit where the device reports `FUSED_FMA` (native Metal and
    MoltenVK).
  - **On lavapipe drivers that round `fma` twice,** results are within the bound. The runtime measures fusion on each device.
- **References:** `reference(algorithm, Elements a, Elements b, ...)` reads A and B through `GemmF16.Elements`
  (`fp16`, `bf16`, `fp32`). `bf16ToFloat` and `floatToBf16` (ties to even) convert.
- **The matrix kernel** takes FP16 and FP32. FP32 SIMD-group matrices ran at only 2.7 to 3.0 TFLOP/s at 4096^3,
  against the tiled kernel's 4.9 to 5.3, so shape dispatch leaves them out for FP32 inputs.

### Fused epilogues (1.8.0)

`GemmF16.Epilogue` is applied to each element in FP32, in this order, before the one rounding to C's type:
1. `r = fl(fl(alpha acc) + fl(beta c))`, as without an epilogue;
2. `r + bias`, per column (`bias[j]`, a linear layer's bias) or per row (`bias[i]`), shared by every matrix of a
   batch;
3. the activation: ReLU (`Math.max(r, 0)`, so NaN stays NaN), GELU in its tanh form, or SiLU;
4. `r * gate`, the gated linear unit: SiLU with the up projection as gate is SwiGLU (`Epilogue.swiGlu()`);
5. `r + residual`.

```java
var ep = GemmF16.Epilogue.NONE.withBias(GemmF16.Epilogue.Bias.COLUMN).withActivation(GemmF16.Epilogue.Activation.GELU);
gemm.encode(encoder, x, w, h, GemmF16.Shape.ofTransposedB(tokens, hidden, dim, 1f, 0f), ep, bias, null, null);
```

- **Operands:** gate and residual are laid out as C (`ldc`, `strideC`), and bias, gate and residual have C's
  element type. Each is passed exactly when the epilogue uses it, else null; an unused slot binds a placeholder.
- **Exactness:** bias, ReLU, gate and residual round as written, so TILED, SKINNY and SMALL stay bit for bit with
  `reference(algorithm, ..., epilogue, bias, gate, residual)` (`Epilogue.exact()`).
- **GELU and SiLU** use the device's `exp`, written so that its overflow and underflow give the right limits; they
  are held to the bound. `contract(algorithm, input, output, epilogue)` states it.

### Grouped GEMM (1.8.0)

`encodeGrouped(encoder, a, b, c, problems, grouped, epilogue, bias, gate, residual)` runs many multiplies of
different shapes in one dispatch, such as the experts of a mixture-of-experts layer.
- **The table:** `problems` is a buffer of `Problem` records (48 bytes each: sizes, leading dimensions and element
  offsets into the shared A, B, C and bias buffers). A kernel can write it, a router for example; `Problem.encode`
  writes it from the host.
- **Shared by all problems:** alpha, beta, the layouts and the epilogue (`Grouped`). `maxM` and `maxN` bound the
  problems and size the dispatch.
- **The kernel:** each problem runs the tiled kernel, so it is bit for bit `referenceGrouped`. Empty problems (an
  expert with no tokens) cost nothing.
- **Safety:** a problem that reaches outside a buffer, or beyond `maxM` or `maxN`, is skipped and reported through a
  `KernelErrors` buffer, so the submission fails with `KERNEL_ERROR`.

### Accuracy and reproducibility

- **Contract:** before `alpha` and `beta`, `|C - exact| <= k * 2^-24 * sum |a b|`. Later kernel versions may sum in
  another order, for example on matrix hardware, within the same bound.
- **The accumulation** is FP32 for every input. A narrower accumulation would be a separate, named variant; there
  is none. Every contract states its accumulation type and order (`contract(...)`).
- **The fixed-order algorithms are reproducible across devices** that round FP32 add and multiply correctly:
  - **TILED and SMALL:** each element is `acc = fma(a, b, acc)` over `k` in order. For FP16 and BF16 the product is
    exact, so this is `fl(acc + a b)` whether or not the device fuses `fma`.
  - **SKINNY:** element `q` of k goes to lane `(q / chunk) % L`, with `L` 32 and `chunk` 8 when B is transposed, 16
    and 2 when not. Each lane sums in order of `q`, then lane `t` takes lane `t + w` for `w = L/2, ..., 1`.
  - **The epilogue:** `fl(fl(alpha acc) + fl(beta c))`, with the add marked `NoContraction`, then the steps above.
  - **Checking it:** the references compute the same bits on the CPU, and the tests require equality on native
    Metal, MoltenVK and Mesa lavapipe (FP32 inputs where `FUSED_FMA` holds).
  - **On the CPU:** NNJava can reproduce a GPU layer bit for bit.
- **The matrix algorithm:** it is held to the bound only.
  - **Measured:** on an M4 Max it matched `GemmF16.reference` bit for bit on every test shape, FP16 and FP32 inputs
    alike. So that GPU's multiply-accumulate sums in order with FP32 rounding.
  - **Not promised:** Apple does not document this, and other GPU generations are unverified.

### Shape dispatch

`GemmF16.create(device)` compiles every algorithm the device runs for the input type, all or none, and `encode`
picks one per shape (`algorithm(shape)`) from `GemmF16.REGISTRY`, a kit `ShapeRegistry` (1.7.0).
- **Reproducible mode:** it is TILED only.
- **An explicit algorithm:** `create(device, algorithm, input, output)` runs that algorithm for every shape.
- **The costs** (1.8.0) are estimated GPU times (`GemmF16.Costs`), fitted to sweeps on an Apple M4 Max
  (`-Dgemm.shapes=true`, `-Dgemm.decode=true`; native Metal and MoltenVK agree):
  - **TILED:** 5.5 TFLOP/s over its 64-padded work when the GPU is full, which takes about 100 groups. A 128^3
    multiply (4 groups) runs at 4 % of that.
  - **SMALL:** 2.15 TFLOP/s over its 16-padded work, full from about 190 groups.
  - **SKINNY:** B at 400 GB/s when B is transposed (300 when not), slower by 17 % (45 %) per extra row of A. It is
    offered only for decode-sized products: k of at least 256 and at least 32 groups.
  - **SIMDGROUP_MATRIX:** 0.5 of TILED's time from `m = 64`, 0.75 with B transposed and `m <= 16`, else 1.5.
  - **Checked:** on all 46 measured shapes the model picks the fastest algorithm or one within 1.2 times of it,
    with the matrix kernel and without (`GemmF16Test.costModelPicksTheMeasuredFastest`).
- **Some measured choices** (GPU time relative to TILED, M4 Max):

  | Shape (m x n x k x batch) | B | Fastest | Its time | Matrix kernel |
  |---|---|---|---|---|
  | 1 x 4096 x 4096 | transposed | SKINNY | 0.14 | 0.68 |
  | 16 x 4096 x 4096 | as stored | SMALL | 0.59 | 1.63 |
  | 128 x 128 x 128 | as stored | SMALL | 0.29 | 0.76 |
  | 16 x 16 x 16 x 4096 | as stored | SMALL | 0.26 | 2.25 |
  | 512 x 512 x 512 | as stored | matrix | 0.52 | 0.52 |
  | 2048 x 2048 x 128 | as stored | matrix | 0.57 | 0.57 |

- **Checking it:** `REGISTRY.checkLimits(device, shape)` compiles every variant the device supports and checks it
  against the pipeline's and the device's limits. The tests run it on every backend.

For dense `GemmF16` with transposed B on an M4 Max, the selector also models two contiguous, independent
matrices with N=384–1,024 and K=1,024–4,608 (K divisible by eight). It applies to FP16 inputs and to BF16
inputs with FP32 output. The thresholds describe the range where AUTO compares the measured SKINNY cost;
use `algorithm(shape)` to inspect the winning implementation. A changed implementation can change low bits.

### Decode bandwidth (1.8.0)

`-Dgemm.decode=true` measures the decode products and reports them as GB/s of B and as a share of the device's
streaming-read bandwidth, measured in the same run as a row sum over 256 MiB. On an M4 Max that measurement varies
between runs, from 415 to 516 GB/s (nominal 546).

| m = 1, n = k = 4096 | B transposed | B as stored |
|---|---|---|
| TILED (1.7.0) | 53 GB/s | 67 GB/s |
| SKINNY, FP16 weights | 378-408 GB/s, 77-96 % | 304-345 GB/s, 59-67 % |
| SKINNY, BF16 weights | 368 GB/s, 89 % | 294 GB/s, 71 % |
| SKINNY, FP32 weights | 395 GB/s, 80 % | 511 GB/s |

- **Rows of A:** each extra row costs about 17 % with B transposed: 52 % of TILED's time at `m = 16`.
- **MoltenVK** runs the same kernels at the same rates.

### Performance

Measured on an Apple M4 Max (40-core GPU, macOS 27). The figures are GPU time (`GpuSubmission.gpuTime`) over
back-to-back multiplies in one submission (`-Dgemm.benchmark=true`; `-Dgemm.input` picks the input type). MoltenVK
runs the Slang kernels.

| Size (m = n = k) | Metal, `SIMDGROUP_MATRIX` | Metal, `TILED` | MoltenVK, `TILED` |
|---|---|---|---|
| 512 | 7.8 TFLOP/s | 3.9 TFLOP/s | 3.0 TFLOP/s |
| 1024 | 11.3 TFLOP/s | 5.0 TFLOP/s | 4.6 TFLOP/s |
| 2048 | 12.8 TFLOP/s | 5.6 TFLOP/s | 5.4 TFLOP/s |
| 4096 | 12.7 TFLOP/s | 5.3-5.7 TFLOP/s | 5.4 TFLOP/s |

- **Inputs at 4096^3:** TILED runs 5.3 TFLOP/s with FP16, 5.1 with BF16 and 5.3 with FP32; the matrix kernel 12.7
  with FP16 and 2.7 to 3.0 with FP32.
- **The tiled kernel:** a group of 16 x 16 threads computes a 64 x 64 tile, each thread 4 x 4 outputs. k advances in
  steps of 16 through shared FP32 tiles.
- **Alternatives measured on the same GPU:**
  - 128 x 128 tiles with 8 x 8 per thread: 3.6 TFLOP/s;
  - steps of 32: 4.2 TFLOP/s.
- **Unrolling:** the fixed loops are `[ForceUnroll]`ed. The shader build compiles at `-O0`, and without unrolling the
  SPIR-V keeps the accumulators as indexed arrays. MoltenVK then ran 14 times slower: 376 against 5,261 GFLOP/s.
- **Epilogues** cost nothing measurable: the 4096^3 rates are the same with the 1.8.0 parameter block.
- **Peak:** the tiled kernel reaches about a third of the GPU's FP32 peak, and the matrix kernel about three
  quarters.

## Quantized weights (1.9.0)

Decode is limited by memory bandwidth, so weights in fewer bytes are faster: 4-bit weights with block 32 take 0.28
of FP16's bytes.

### `QuantizedMatrix`: the block formats

A `rows x cols` matrix (a linear layer's `n x k` weights) is quantized by blocks of 32 or 64 along its rows. Each
block holds integer codes and FP16 parameters; the formats are compatible in meaning with the common Q8_0, Q4_0 and
Q4_1 schemes.

| Format | Value | Codes | Parameters | Bytes per weight (block 32) |
|---|---|---|---|---|
| `Q8` | `q d` | -127 .. 127 | `d = fp16(max abs x * (1/127))` | 1.0625 |
| `Q4` | `q d` | -8 .. 7 | `d = fp16(v * (-1/8))`, `v` the value of largest magnitude, which maps to -8 | 0.5625 |
| `Q4M` | `fl(q d + m)` | 0 .. 15 | `m = fp16(min)`, `d = fp16((max - min) * (1/15))` | 0.625 |

- **Block size:** 32, 64 or 128 (1.9.1; the group size of GPTQ and AWQ models).
- **K formats** (1.9.1; llama.cpp's Q4_K, Q5_K and Q6_K, the formats most GGUF models ship in):

  | Format | Value | Codes | Scales | Bytes per weight |
  |---|---|---|---|---|
  | `Q4K` | `fl(D q - M)` | 0 .. 15 | per 256: FP16 `d`, `dmin`; per 32: 6-bit `sc`, `mn`; `D = d sc`, `M = dmin mn` | 0.578 |
  | `Q5K` | `fl(D q - M)` | 0 .. 31 | as Q4K | 0.703 |
  | `Q6K` | `fl(D q)` | -32 .. 31 | per 256: FP16 `d`; per 16: int8 `sc`; `D = d sc` | 0.828 |

  - **Exact:** `D` and `M` are exact in FP32, and the values are bit for bit llama.cpp's dequantization.
  - **Encoding:** `quantize` has a simple encoder: scales from each sub-block's range, codes nearest. llama.cpp's
    tools search the scales and are more accurate; import their output with `GgufBlocks`. There is no GPU encoder
    for these formats.
  - **Layout:** a code plane in element order, then Q5K's and Q6K's high bits (`highOffset`), then the scales,
    including llama.cpp's 12 packed scale bytes as they are. It is within 3 % of llama.cpp's size.
- **Codes:** each is the integer nearest to `x / d` (Q4M: `fl(x - m) / d`), ties to even, then clamped. A block with
  `d = 0` has codes 0.
- **The same bits on every device:**
  - **Scales:** one correctly rounded multiply, never a division (GPU division is not correctly rounded). The
    reciprocal constants are Java's `1f / 127f` and `1f / 15f`.
  - **Codes:** an estimate, corrected by comparing with the exact midpoints `(2c + 1) d / 2`.
  - **FP16 rounding:** in integer arithmetic on the GPU, as `Float.floatToFloat16`.
- **Layout:** codes row-major (Q8 one byte, Q4 and Q4M a nibble each, element `2t` low), then from a 16-byte boundary
  the block parameters, row-major (`d`, or `d, m`). `bytes()`, `parameterOffset()` and `rowCodeBytes()` give it.
- **Refusals:** values must be finite and each block's scale must fit FP16.
- **Accuracy:** `errorBound()`: half a step inside the code range, plus Q4M's FP16 rounding of the minimum.
- **Apple GPUs** flush FP32 subnormals, so `Quantize` flushes subnormal weights, which the CPU encoder does not.

```java
var w = new QuantizedMatrix(QuantizedMatrix.Format.Q4, 32, n, k);
byte[] packed = w.quantize(weights);                       // or Quantize.pack on the GPU: the same bytes
```

### `GgufBlocks`: llama.cpp's blocks (1.9.1)

`fromGgml(type, data, offset, rows, cols)` converts a tensor's GGML blocks to a packed `QuantizedMatrix`, and
`toGgml` converts back. No information is lost: the codes and scales move unchanged.

- **Types:** `Q4_0`, `Q4_1` and `Q8_0` (block 32), and `Q4_K`, `Q5_K` and `Q6_K`.
- **Shapes:** a GGUF tensor of `ne0 x ne1` is `ne1` rows of `ne0`, so a linear layer's weights are `rows = n`,
  `cols = k`.
- **Not included:** reading the GGUF container (header, metadata, tensor table) is left to the caller;
  `bytes(type, rows, cols)` gives a tensor's size.
- **Checked against gguf-py** (llama.cpp's Python package), bit for bit:
  - **Synthetic blocks:** every supported type (`ggml-blocks.bin`, written by `scripts/ggml-oracle.py`).
  - **Real models (opt-in):** with `-Dgguf.samples`, slices of real models' Q4_0, Q4_K, Q6_K and Q8_0 tensors. They
    import, dequantize on the GPU and multiply bit for bit on native Metal, MoltenVK and lavapipe.

### `Quantize`: on the GPU

`pack(encoder, values, matrix, packed)` and `unpack(encoder, matrix, packed, values)` quantize FP32 weights already on
the GPU and dequantize them, bit for bit as `QuantizedMatrix.quantize` and `dequantize`. `pack` takes Q8, Q4 and
Q4M; `unpack` takes every format. A non-finite value, or a
scale beyond FP16, fails the submission with `KERNEL_ERROR`.

### `QuantizedGemm`

`C = epilogue(alpha * A * W^T + beta * C)`, with A FP16 or BF16 activations and W a packed `QuantizedMatrix`,
dequantized inside the kernel.

```java
try (var gemm = QuantizedGemm.create(device, GemmF16.Input.FP16, Precision.FP32)) {
    gemm.encode(encoder, x, w, packedBuffer, y, GemmF16.Shape.ofTransposedB(tokens, n, k, 1f, 0f));
}
```

- **Shapes:** a `GemmF16.Shape` with B transposed, whose `n` and `k` are W's. A batch of A and C shares W. The
  epilogues are `GemmF16`'s.
- **Algorithms.** `SKINNY` supports up to 16 activation rows. `TILED` supports all row counts.
  Query the actual AUTO choice with `gemm.algorithm(shape, weights)`.
  - **Fixed decode dispatches on the 40-core Apple M4 Max.** A caller that sets all bindings, parameters and workgroups
    during encoding can use `QuantizedGemm.createForFixedDispatches(device, input, output)`. NNJava uses this
    factory for its checked, single-sequence decode graph. The ordinary `create` factories retain the existing
    six-slot dispatch layout for recordings whose callers update bindings, parameters or groups during replay.
    - For a dense (M, N, K) of (1, 4096, 14336) with Q4_K or Q6_K weights and a residual-only epilogue,
      each SIMD group computes one FFN down output in SKINNY order, adds the residual in FP32 and rounds once to FP16.
    - For (1, 1024, 4096) and an empty epilogue, the fixed path uses 64-thread groups with scalar packed loads for
      Q4_K and vector packed loads for Q6_K. Both kernels use the original K/V weight buffer.
    - These kernels require native Metal, FP16 input/output, dense transposed weights, alpha 1 and beta 0.
      The vector inputs require 16-byte alignment. Output and the down residual require FP16 alignment. The Metal
      adapter reads its core count from its device-specific registry entry during discovery. Unknown counts and
      other configurations follow the ordinary selector. Reproducible AUTO selects TILED.
  - **Q6K short prompts.** The portable policy keeps SKINNY through 16 rows at widths up to 1,024, and through
    13 rows above that. On the Apple M4 Max, `algorithm(shape, weights)` also considers the input, output, batch,
    K and backend at K=4,096–8,192. For FP16→FP16 and BF16→FP32, batch one keeps SKINNY through 16 rows at N≤3,200.
    Batch two extends to N=1,600 below K=5,632. At larger K it extends to 1,856, or 2,048 for BF16→FP32 on Metal.
    Batch four has separate measured intervals above N=1,024:

    | Batch-four precision | Metal width interval | MoltenVK width interval | K interval |
    |---|---|---|---|
    | BF16→FP32 | 1,025–1,536 | 1,089–1,344 | 4,096–8,192 |
    | BF16→FP16 | 1,025–1,152 | 1,089–1,152 | 4,096–8,192 |
    | FP16→FP16 | 1,089–1,280 | 1,089–1,280 | 5,632–8,192 |
    | FP16→FP32 | 1,089–1,152 | 1,089–1,152 | 5,632–8,192 |

    Outside these extensions use the portable cutoff. The calibration used a 40-core M4 Max. Native Metal reports all 40 cores.
    MoltenVK reports zero cores, so other Apple GPUs reporting the same limits and shader features can match
    its profile. On first use of each open device the profile lookup logs its measured fingerprint and
    `matched=true` or `matched=false`. A missing feature, including `FUSED_FMA` after a probe timeout,
    selects the portable route when the resulting fingerprint has no registered match. The new selections choose existing fixed-order algorithms, so
    a changed AUTO decision can change low bits. Forced and reproducible selections pin the accumulation order.
  - **SKINNY:** a row of W's blocks is dealt to 32 lanes, each lane adding its blocks in order, then a fixed tree.
  - **TILED:** 64 x 64 tiles, k in steps of 32, each block's term added as the block ends.
  - **Specialization:** the pipelines are compiled on first use per format, block size and (SKINNY) rows tier (1, 4
    or 16). A decode step then holds one row of accumulators instead of sixteen.
  - **The K formats** work in units of 32 elements: a Q4K or Q5K sub-block adds `fl(fl(D s) - fl(M sum a))`, and a
    unit of Q6K adds its two sub-blocks' `fl(D s)` in turn.
  - **Group memory:** the tiled kernel stages each unit's scales with the tiles (reading them after the step's
    barrier made Q4K prefill take 64 ms instead of 4.0). It packs two rows of A per word, to stay within 16 KiB.
- **Accuracy for a fixed algorithm** on native Metal, MoltenVK and lavapipe:
  - **Exact products:** an activation (11 or 8 significant bits) times a code (at most 8) is exact in FP32. So each
    block's `s = sum a q` depends only on its order, which both algorithms fix.
  - **Unfused terms:** the block adds `fl(d s)`, and Q4M also `fl(m sum a)`, with the adds unfused.
  - **The reference.** For exact epilogues, each algorithm matches its own `QuantizedGemm.reference` or `referenceF16`
    bit for bit. GELU and SiLU use the device exponential and retain their documented bounds.
    A change of AUTO route can change the low bits because SKINNY and TILED sum blocks in different orders.
    Use the forced-algorithm factory to pin either order, or enable `dynamisgpu.reproducible` to select TILED
    for every AUTO call. The error bound against A times the dequantized W is `(k + 2) 2^-24 sum |a w|`.
- **Paired Q4_K feed-forward projections.** On native Metal on an Apple M4 Max,
  `encodeFusedQ4kUpGate` encodes a single token with 4,096 FP16 activations and two packed
  14,336 × 4,096 Q4_K matrices. It produces the same FP16 gate output as dependent up and
  SwiGLU gate calls using SKINNY. It keeps the SKINNY sum order, rounds up to FP16 before
  the multiply, and retains the gate epilogue’s existing SiLU accuracy contract. Inputs and
  packed weights need 16-byte alignment. Use the two ordinary calls for other shapes, devices,
  or when the required reduction order is TILED. The paired timing used the 40-core M4 Max.
- **Decode, measured** (`-Dquant.decode=true`): M4 Max, m = 1, GPU time per product (1.9.1).
  - **Method:** the quantized weights rotate through copies over 256 MiB, so the system cache cannot serve them.
    Each figure is the best of rounds of about 20 ms, after a warm-up round.

  | n x k | FP16 (`GemmF16` SKINNY) | Q8 | Q4 | Q4M | Q4M, block 128 | Q4K | Q5K | Q6K |
  |---|---|---|---|---|---|---|---|---|
  | 4096 x 4096 | 87 us | 44 (2.0x) | 29 (3.0x) | 30 (2.9x) | 38 (2.3x) | 30 (2.9x) | 38 (2.3x) | 41 (2.1x) |
  | 11008 x 4096 | 254 us | 108 (2.4x) | 62 (4.1x) | 68 (3.8x) | 76 (3.3x) | 68 (3.7x) | 85 (3.0x) | 92 (2.8x) |
  | 4096 x 11008 | 229 us | 112 (2.0x) | 68 (3.4x) | 74 (3.1x) | 87 (2.6x) | 75 (3.1x) | 94 (2.4x) | 101 (2.3x) |

  - **More rows:** at m = 4 the quantized product runs 1.2 to 2.3 times faster than FP16. At m = 16 it ranges from
    about even (Q4, Q8) to half (Q6K).
- **Prefill:** TILED takes 3.5 to 4.1 ms at 512 x 4096 x 4096 for every format (4.2 to 4.9 TFLOP/s), a little below
  the FP16 tiled kernel's 5.3. The matrix kernel's
  12.7 TFLOP/s for FP16 weights has no quantized form yet.

## Inference kernels (1.10.0)

The kernels of a decode step around the matrix products, for FP32 or FP16 activations. The step's values (positions,
tokens) stay on the GPU between steps.

### `Norms`

RMSNorm and LayerNorm of each row (`Norms.Kind`), optionally fused with the residual add:

```java
try (var norms = Norms.create(device, Precision.FP16, Precision.FP16)) {
    // h += attention output; y = RMSNorm(h) * w   (h updated in place, the next layer's residual stream)
    norms.encode(encoder, Norms.Kind.RMS, h, attnOut, h, weight, null, y, Norms.Shape.of(tokens, dim, 1e-5f));
}
```

- **Values:** `v = x`, or with a residual `h = in(x + res)`, written to h (which may be x), and `v = h`.
  - **RMSNorm:** `y = v rsqrt(sum v^2 / n + eps) w`.
  - **LayerNorm:** `y = (v - mean) rsqrt(sum (v - mean)^2 / n + eps) w + b`, with two passes for the variance.
- **Types and order:** FP32 throughout, rounded once to the output type. `w` and `b` are FP32. The sums use a fixed
  tree over the group's 256 threads.
- **Accuracy:** h is exact. y is bounded, because rsqrt and the division by n are the device's (`Norms.exact`, in
  double, is what tests check against).

### `Rope`

Rotary position embedding of each head of each token. Each token's position comes from a GPU buffer (uint32 per
token).
- **Layouts:** `INTERLEAVED` rotates pairs `(2i, 2i + 1)` (GPT-J); `HALVES` rotates `(i, i + rotaryDim / 2)`
  (GPT-NeoX, llama).
- **Partial rotary dimensions:** the elements from `rotaryDim` to the head's end pass through.
- **Tables:** the cosines and sines come from a `Rope.Table` computed on the host in double. GPU sine is coarse at
  large angles: Vulkan allows `2^-11` absolute.
  - **Built in:** `Table.standard(positions, rotaryDim, theta)` and `Table.scaled(..., scale)` (linear
    interpolation).
  - **Any other scheme** (NTK, YaRN, llama 3): pass its values with `Table.of`.
- **Exactness:** each element is two correctly rounded products and an unfused add, so the result is bit for bit
  `Rope.reference` on every device.
- **Errors:** a position past the table fails the submission.
- **In place:** pass the same buffer for x and y; it is bound once.

### `Embedding`

`y[t] = table[tokens[t]]`, with the tokens read from a GPU buffer, the `Sampler`'s output for instance.
- **Tables:** FP32, FP16 or a packed `QuantizedMatrix` of any format.
- **Exactness:** values are bit for bit the table's (`QuantizedMatrix.value` for a quantized table).
- **Errors:** a token past the vocabulary fails the submission.

### `Sampler`

A token from each row of FP32 logits, into a uint32 GPU buffer. Since 1.10.1 a row is spread across the GPU:

- **Stage 1 (`sample.chunks`):** one group of 1024 threads per chunk of 1024 logits, for the chunk's max, its first
  argmax and its sum of weights. With top-k or top-p, it also sorts the chunk into runs of 256.
- **Small top-k:** for at least 64 chunks and k up to 64, `sample.bounds` finds each chunk's winner and its strongest
  minimum over complete 64-token windows. The row's k-th largest logit bounds these minima from above. A second
  lower bound comes from ranking 128 disjoint bucket winners by logit and then token index. Each `sample.filter`
  group compacts all tokens that meet both bounds, sorts the survivors and emits one list of k entries for its chunk.
  A chunk can retain all 1024 tokens. The candidate buffers use 16 × k bytes per chunk across both pairs (640 bytes
  at k = 40).
- **Subgroup sorting:** for other restricted draws with at least 64 chunks, devices with subgroup shuffle and arithmetic can exchange the
  short bitonic strides in registers. Long strides use group memory. The kernel checks lane ordering and active
  width, and can use group memory for every stride.
- **Merge rounds (`sample.merge`, top-k or top-p only):** each group merges a power of two of sorted lists (a
  pairwise merge tree, one binary search per element and level) and keeps the first k.
- **Stage 2 (`sample.final`):** one group per row combines the chunks, merges the last lists, and draws.

```java
var settings = new Sampler.Settings(0.8f, 40, 0.95f, seed);   // temperature, top-k, top-p, seed
sampler.encode(encoder, logits, token, Sampler.Shape.of(1, vocab), settings, step);
embedding.encode(encoder, token, 1, table, tableBuffer, x, dim);    // the next step reads the token on the GPU
```

- **Greedy** (temperature 0 or `k = 1`): the first index of the largest logit, with NaN counting as -infinity.
- **Sampling:** weights `exp((l - max) / T)`.
  - **Without top-k and top-p:** over the whole vocabulary, in index order: a chunk is drawn by its total weight,
    then a token within it.
  - **With them:** over the k largest (`k <= 1024`), sorted by logit then index, and cut at top-p. Top-p alone
    takes the 1024 largest.
  - **The draw:** `u = rand * total`, with `rand` from a counter-based hash of (seed, row, step); the token is the
    first whose running sum exceeds u.
- **Accuracy:**
  - **Greedy:** exact.
  - **Repeatable:** the same seed and step give the same token on a device.
  - **Across devices:** tokens agree unless the draw falls within exp's error of a boundary.
  - **Measured:** in every test, all three backends matched `Sampler.reference` on every draw, and the draws
    follow the softmax.

### Activations and log-sum-exp

- **`Activations`** implements `SILU`, `GELU` (the tanh form, as the GEMM epilogue) and the binary `SWIGLU` (`silu(a) b`).
  They are bounded by the device's exp.
- **`Reduce.logSumExp`:** `max + log(sum exp(x - max))` per row, over the same strided views as `rows`.

### Measured

`-Dinference.benchmark=true` gives GPU time on an M4 Max, at llama-like sizes:

| Kernel | Size | Time |
|---|---|---|
| residual add + RMSNorm | 1 x 4096 / 512 x 4096 | 8.3 us / 54 us |
| RoPE | 32 heads x 128, 1 / 512 tokens | 21 us / 32 us |
| embedding gather | 1 row of 4096, FP16 | 16 us |
| sampling, vocabulary 128256 | greedy / temperature / top-k 40 + top-p | 12 / 17 / 47 us (76 in 1.10.1; 41 on the varied logits below) |
| log-sum-exp | 128256 | 10 us |

- **Small top-k measurements:** whole-encode GPU times on native Metal, Apple M4 Max, one row of 128256 logits,
  k = 40 and p = 0.95. `InferenceConformance.topKBenchmark` uses a warm-up and the best of four timed rounds.
  “Skewed” depresses every 64th logit, “concentrated” puts every finite logit in one chunk, and “suppressed chunks”
  suppresses every 40th chunk, which can weaken a cutoff computed from the least of 40 bucket winners.

  | Whole encode (us) | Tied | Varied | Skewed | Concentrated | Suppressed chunks | Ascending |
  |---|---:|---:|---:|---:|---:|---:|
  | 1.11.0 | 76.20 | 75.13 | 75.29 | 76.78 | 75.58 | 69.26 |
  | Ranked winners and window minima | 44.13 | 41.46 | 41.06 | 56.00 | 41.46 | 41.22 |

  On the same M4 Max via MoltenVK, the ranked prefilter reduced varied logits from 96.05 to 63.26 us and
  concentrated logits from 94.66 to 75.91 us.

  A chunk-local cutoff took 41.71 / 57.99 / 89.11 us on tied / varied / skewed logits. The least of 40 row-wide
  bucket winners gave 37.05 us on varied logits but needed 94.28 us on suppressed chunks. Ranking 128 winners
  serially per lane took 55.41 us on varied logits and 80.45 us on ascending logits. Adding the 64-token window
  bound reduced the ascending case to 57.72 us. Splitting each rank across eight lanes gives the times above.
  All variants retain the deterministic order of logits and token indices, and the final weights and draw keep
  their original operations and rounding.
- **Subgroup sort measurements:** on native Metal (Apple M4 Max, 128256 logits, k = 1024, p = 0.95), whole
  encodes fell from 121.85 to 111.86 us on fixed-seed uniform logits and from 122.05 to 108.70 us on tied logits.
  With k = 40, the same sort took 65.04 us on uniform logits (release 75.17 us). No weight, scan or draw changes.
- **Before 1.10.1:** one group per row took 19 / 51 / 526 us for sampling and 124 us for log-sum-exp. On a single
  row it left most of the GPU idle.
- **Top-k + top-p by stage:** sorting runs takes 51 us (temperature alone: 10 us), the merges 16 us, and the final
  stage 14 us. Other selections measured slower:
  - a radix select in group memory, 67 us for the select alone: the largest keys share a few bins, so the atomics
    contend;
  - sorting every chunk in full, 68 us;
  - sorting 2048 slots per merge group, 67 us.
- **RoPE and the gather** include their error check (an error-buffer reset and check around the dispatch).

#### Host cost of sampler and log-sum-exp scratch

An allocation trial on the M4 Max reused each primitive's private buffers across successive calls in the same
encoder. A different encoder received fresh storage so independently submitted or replayed command lists could
retain their own buffers. The release and candidate ran the same warmed, whole-encode batches for one row of
128256 logits. Each entry is microseconds per call, release → reuse, from the second of two paired runs, using
the best of six rounds of at least 20 ms GPU time. Wall time includes recording, submission and completion.

| Operation | Calls per encoder | CPU recording (µs) | GPU (µs) | Wall (µs) |
|---|---:|---:|---:|---:|
| `Reduce.logSumExp` | 2400 | 3.13 → 2.79 | 9.70 → 9.46 | 16.39 → 15.58 |
| Greedy draw | 2400 | 2.73 → 1.33 | 11.83 → 11.70 | 18.95 → 15.82 |
| Top-k 40, top-p 0.95 | 384 | 4.00 → 2.09 | 76.21 → 76.01 | 128.06 → 82.77 |

The top-k batch's live labelled scratch at recording time fell from 793.5 MB to 2.07 MB with the 1.11.0
sort-buffer layout. In a fresh encoder holding one log-sum-exp and one top-k draw, CPU record-and-close time was
23.35 → 18.65 µs in one pair and 18.57 → 20.69 µs in the repeat. The trial also kept the final scratch buffers
alive until the next encoder or primitive close. Reuse was deferred pending an encoder-scoped lifetime and a
repeatable benefit in that single-step workload. The sampler and reduction calculations were identical.

## `Softmax`

`y[j] = exp(s[j] - max) / sum exp(s[j'] - max)` over each row of an `m x n` matrix of FP32 scores. Masked columns
are 0.

```java
try (Softmax softmax = Softmax.create(device, Precision.FP16)) {      // FP16 output feeds GemmF16 directly
    softmax.encode(encoder, scores, probs, Softmax.Shape.of(rows, cols).causal(cols - rows).batched(heads));
}
```

- **Causal mask:** row `r` sees columns `0 .. r + causalOffset`. With a cache of `n` keys and `m` new queries the
  offset is `n - m`.
- **Batches:** the batch is the dispatch's z dimension.
- **The kernel:** one group of 256 threads per row. The max and the sum are combined by a fixed tree, so a device's
  result doesn't depend on scheduling. The row's max and sum live in their own group variables, because Slang's
  SPIR-V target may reread a local copy of a groupshared value after a barrier.
- **Accuracy:** `exp` is the device's own, so results are bounded, not bit-identical across devices. For an unmasked
  element, with `x = s - max` and `xbar` the softmax-weighted mean of `|x|`:
  `|y - exact| <= (n + 10 + 2|x| + 2 xbar) 2^-24 exact + 2^-126`, plus one rounding to half for FP16. The `2^-126`
  allows for Apple GPUs flushing subnormal results to zero.
- **Measured:** the tests check every element on native Metal, MoltenVK and lavapipe. FP32 output stays within a
  quarter of the bound; FP16 output is dominated by its final rounding.

An unmasked NaN score makes every visible softmax probability in its row NaN. Masked positions remain zero, and a masked NaN does not affect visible probabilities. Rows containing only negative infinity remain zero.

## `AttentionF16`

`O = softmax(scale Q K^T + mask) V` for every head.
- **Reproducible mode** is captured at primitive creation. Fused prefill and backward use portable fixed-order kernels. Decode uses the fixed reduction tree for short, long and batched queries. Software exponential and logarithm come from the DynamisGPU shader library.
- **Long grouped-query decode** streams successive score tiles inside each split when needed. A 64-query-head, eight-KV-head sequence can cross 131,072 keys without exceeding the combine kernel's 1,024 splits.
- **Layout:** Q is `[heads][queries][headDim]`, K and V `[kvHeads][cacheKeys][headDim]` (of which the first `keys` are
  attended), all FP16. O has the layout of Q, in FP16 or FP32.
- **Grouped-query attention (1.11.0):** `kvHeads` divides `heads`; query head `h` reads KV head `h / (heads / kvHeads)`.
- **A cache (1.11.0):** `cacheKeys` is the keys K and V hold per head; only the first `keys` are read.

```java
try (AttentionF16 attention = AttentionF16.create(device, Precision.FP16)) {
    var shape = AttentionF16.Shape.of(heads, queries, keys, headDim).asCausal()   // scale = 1/sqrt(headDim)
            .withKvHeads(kvHeads).withCacheKeys(capacity);
    attention.encode(encoder, q, k, v, o, shape);                  // fused: no scratch
    attention.encode(encoder, q, cache, layer, sequence, o, shape); // fused, over a PagedKvCache
}
```

### Valid key lengths (1.14.1)

The fused inference, training forward and backward, paged forward and batched paged decode
overloads accept a GPU storage buffer of unsigned 32-bit lengths and a positive head count per length.
Flattening a batch of sequences into the dense head dimension gives this training pair:

```java
var shape = AttentionF16.Shape.of(batch * headsPerSequence, queries, keys, headDim)
        .withKvHeads(batch * kvHeadsPerSequence).asCausal();
attention.encode(encoder, q, k, v, o, lse, shape, lengths, headsPerSequence);
attention.backward(encoder, q, k, v, o, lse, dO, dQ, dK, dV, shape, lengths, headsPerSequence);
```

Query head `h` in a dense shape reads `lengths[h / lengthGroup]`. Batched paged decode reads
`lengths[(sequenceIndex * heads + h) / lengthGroup]`. Any positive group size works, including one group shared
by all heads. Pass the same lengths to both training calls. The buffer needs one word per group, rounding the
group count up. A length at or above the physical key count admits all available keys.

A length limits **key columns**. Causality still uses the physical key count of that sequence, so query row
`i` sees keys below both the length and `i + keys - queries + 1`. A zero length produces zero O,
FP32 negative-infinity LSE, zero dQ and zero contributions to dK and dV. Shared KV heads still receive the
gradients from their visible query heads. Cache capacity beyond `shape.keys()` retains the existing write rules.
Ordinary attention uses the original overloads. The fused kernels retain their published forward and backward
accuracy bounds over the visible keys. [Release notes](https://github.com/ljramones/DynamicGPU/blob/main/docs/releases/1.14.1.md)

### Fused (1.11.0)

One pass over the keys with an online softmax (FlashAttention-2): the scores never reach memory, so memory is linear
in the sequence, and with the causal mask key blocks that no query of a group sees are skipped.

- **Kernels:** `fusedKernel` names the one a shape runs.
  - **Flash, portable** (Slang): 16 rows x 8 threads a group, key blocks of 32 (16 at head dimension 256) in group
    memory. Head dimensions are even and at most 256.
    For the 128-dimension variant, Vulkan devices with room for 256 threads use 16 lanes per row. Each lane
    computes two dot products together. Their independent FP32 accumulators visit each dimension in the original order.
  - **Flash, Metal matrix** (hand-written MSL, `simdgroup_matrix`): native Metal at head dimensions 64 and 128. Each
    SIMD-group owns 8 rows: `S = Q K^T` and `P V` are matrix products, the accumulators are rescaled by a diagonal
    matrix, and K and V blocks are staged in threadgroup memory. P is rounded to FP16 for its product.
  - **Decode** (Slang): at most 8 rows per KV head (a decode step's query heads). A group takes one range of keys of a
    KV head in chunks of the scores it keeps (`1024 / rows` keys), rescaling its running max, sum and accumulators
    between chunks (1.11.1). Unbatched decode sizes its ranges to one chunk each. Pipelines specialize the maximum row count to 1, 4 or 8. The compiler can then
    eliminate dot products and accumulators for unused rows. The order within each active row is preserved.
  - **Paged decode on the 40-core M4 Max.** On native Metal, a completely visible 256-key partition can skip its
    per-key bounds checks. The tail retains the ordinary checks. Both preserve page-list addressing and the existing
    FP32 reduction order. This applies to 4,097–4,224, 24,575–24,702 and 32,769–33,280 visible keys with a single causal query, 32 query heads,
    eight KV heads, head dimension 128, inverse-square-root scaling, 64-token pages and FP16 output. Reproducible
    mode at primitive creation and explicit key-length masks select the ordinary path. On two occupied 32K
    Llama 3.1 8B prompts, the final package saved 0.83 and 1.02 ms/token and matched all stock logits bit for bit.
    Starting from 24,574 occupied tokens, the 24K-only package saved 1.24 ms/token in four paired 128-call
    confirmations. After a 32,768-token prefix, ordinary decode resumes on call 513 (33,281 visible keys).
    [Step 19 hardware results](https://github.com/ljramones/DynamicGPU/blob/main/docs/history/benchmarks-1.15-step19.md), [Step 20 range qualification](https://github.com/ljramones/DynamicGPU/blob/main/docs/history/benchmarks-1.15-step20.md),
    and [Step 21 application measurements](https://github.com/ljramones/DynamicGPU/blob/main/docs/history/benchmarks-1.15-step21.md)
  - **Short decode, Metal** (head dimension 128, up to 512 keys and 8 rows per KV head). One 512-thread group per
    output row computes Q·K, the softmax, and P·V, then writes O directly. K and V can be paged. This needs
    32-lane SIMD-groups and room for 512 threads in the compiled pipeline. Other configurations use Slang decode.
    Dot products, FP32 weight sums and value sums use a different order within the existing scalar bound.
- **Grouped-query attention:** a group's rows are the queries of one KV head's query heads, so each K and V block is
  read once for all of them.
- **Key ranges:** with few rows, the keys are split into ranges across groups (aiming at 256 groups), and a second
  dispatch combines their maxima, sums and accumulators.
- Portable forward attention stages K and V in the same tile at different times. `fusedSupports` compares the
  reflected allocation with the device limit.
- **Accuracy (`fusedContract`):** bounded. Each weight carries:
  - the scores' error;
  - the rounding of its exponent's argument;
  - one device exp per key block it is rescaled through, plus one per combined range, and a rounding per rescale.

  The sums add `(keys + 2 + 2 blocks) 2^-24` of their magnitudes, `acc / l` rounds once, and so does O. The matrix
  path adds the FP16 rounding of P. The tests check every element against that bound, computed in double precision
  from the same half inputs.
  - **Shapes checked:**
    - head dimensions 2 to 256;
    - causal and unmasked;
    - grouped-query;
    - caches with a NaN tail, which must not be read;
    - decode, and ranges split 2 to 128 ways.
  - **Backends:** native Metal, MoltenVK and lavapipe.
  - **Worst measured error:** 2 % of the bound with FP32 O on the portable kernels, and 63 % on the matrix path.
    With FP16 O it reaches 90 %, which is the rounding of O itself.

### Composed

The overload with scratch buffers records three dispatches. It needs `kvHeads == heads` and `cacheKeys == keys`.
  1. `S = scale Q K^T`: `GemmF16` with transposed B, FP32.
  2. `P = softmax(S)`: FP16, causal if asked.
  3. `O = P V`.
- **Algorithm:** both products use the fastest `GemmF16` algorithm the device has.
- **Memory:** the scratch buffers hold `heads * queries * keys` scores and probabilities.
- **Causal:** query `i` sees keys `0 .. i + keys - queries`, so new queries at the end of a KV cache see the whole
  cache. One decode step (`queries = 1`) sees every key. The fused attention uses the same mask.
- **Accuracy:** the error of O is the composition of the steps' bounds.
  - The scores' `GemmF16` error perturbs P by at most `2 P max|dS|`.
  - `Softmax` adds its bound, and P adds one rounding to half.
  - The value product adds `(keys + 2) 2^-24 sum P |V|`, then the rounding of O.
  - The tests check every element of O against that composition. The worst measured error is 37 % of the bound.

### Measured

On an Apple M4 Max (native Metal), by GPU time (`-Dgemm.benchmark=true`).

- **Prefill:** 32 heads, head dimension 128, causal, FP16 O.

  | Sequence | Composed (`SIMDGROUP_MATRIX`) | Fused (matrix path) |
  |---|---|---|
  | 512 | 0.68 ms | 0.41 ms |
  | 1024 | 2.24 ms | 1.38 ms |
  | 2048 | 8.40 ms | 5.13 ms (13.4 TFLOP/s dense-equivalent) |

- **Portable prefill review.** MoltenVK on the M4 Max, 32 heads, dimension 128, causal, FP16 O.
  Lower is faster. Each column shows milliseconds for a whole encode, with the best of repeated trials.

  | Rows per group | Lanes per row | Dot products per lane | 512 | 1024 | 2048 |
  |---:|---:|---|---:|---:|---:|
  | 16 | 8 | Sequential (1.11.0) | 0.921 | 3.373 | 12.822 |
  | 16 | 8 | Interleaved | 0.796 | 2.937 | 11.346 |
  | 16 | 16 | Sequential | 0.701 | 2.624 | 10.227 |
  | 8 | 16 | Interleaved | 1.111 | 4.331 | 17.921 |
  | 16 | 16 | Interleaved (selected) | 0.646 | 2.412 | 9.385 |

  At 2048 tokens the selected kernel repeated at 9.448 ms, and the release control at 12.916 ms.
  On arm64 lavapipe (LLVM 20.1.2), eight heads at 128 and 256 tokens took 1.994 / 6.712 ms on the release
  kernel and 1.595 / 4.949 ms on the selected kernel. Smaller workgroup limits use the eight-lane release path.

- **Prefill mask review (M4 Max, native Metal).** Each row now tests a block's last key once. A fully visible block
  skips the per-key mask. Tail, padded and causal-edge keys retain the per-key check. The arithmetic and rounding
  order are identical. With finite seeded FP16 Q, K and V, warmed whole encodes and the best of four rounds of at
  least 20 ms, the same 512 / 1024 / 2048-token shapes took 0.426 / 1.440 / 5.291 ms before and
  0.411 / 1.376 / 5.118 ms after. Three runs of the original benchmark inputs gave 5.317–5.334 ms before and
  5.115–5.121 ms after at 2048 tokens.

  | Other native Metal prefill trials | 512 tokens (ms) | 1024 tokens (ms) | 2048 tokens (ms) |
  |---|---:|---:|---:|
  | Release kernel, dimension 128 | 0.424 | 1.429 | 5.317 |
  | Scores, probabilities and output rescale in matrix fragment registers | 0.449 | 1.473 | 5.357 |
  | Register fragments plus alternate K/V staging banks | 0.484 | 1.651 | 6.133 |
  | Register fragments plus prefetch of the next K/V into registers | 0.454 | 1.469 | 5.363 |
  | Register fragments with 64-key blocks | 0.489 | 1.673 | 6.370 |
  | Register fragments with 16-key blocks | 0.552 | 1.860 | 6.910 |
  | Register fragments with a visibility test per block | 0.446 | 1.482 | 5.320 |
  | Tile-major K/V staging | 0.424 | 1.433 | 5.321 |
  | Tile-major K/V staging with register fragments | 0.449 | 1.493 | 5.393 |
  | Pre-scale half Q by scale × log2(e), then use exp2 | 0.428 | 1.431 | 5.272 |
  | Release portable kernel, dimension 256 | 1.439 | 5.471 | 21.115 |
  | Matrix kernel, dimension 256, 16-key blocks | 2.605 | 9.828 | 38.548 |

  The register softmax passed the elementwise attention tests on the M4 Max. Its lane layout is hardware-specific.
  Pre-scaling introduces a new FP16 rounding and can overflow half Q at supported scales. Neither variant is used.

- **Host recording time.** Each fused encode checks its kernel's group-memory requirement. The byte count is now
  read from the packaged SPIR-V once per head-dimension variant and shared across devices. With the release kernels,
  recording four layers of paged decode (512 keys, 32 query heads, 8 KV heads, D128, FP16 O) on the M4 Max took
  4,149 µs before caching and 54 µs after. End-to-end time including completion fell from 4,810 to 347 µs.
  The timed work included the original page-table uploads. Run the opt-in `benchmarkPagedDecode` to measure
  host encoding, GPU execution and wall time separately.

- **Decode:** one query on 32 heads with 8 KV heads, head dimension 128, initialized inputs.

  | Keys | Kernel | Fused | K and V read |
  |---|---|---|---|
  | 512 | `decode.short` (one dispatch) | 9.7 us | 216 GB/s |
  | 4096 | `decode` (subgroup reductions) | 44.6 us | 377 GB/s |
  | 32768 | `decode` (subgroup reductions) | 326 us | 412 GB/s |

  The benchmark reads the same K and V each round, so the rates can include cache traffic. On the same harness, the
  decode kernel before the review below took 63.5 / 89.8 / 411 us. The 40 / 61 / 396 us first published for it
  timed uninitialized buffers.
- **Four layers of paged decode** (512 keys): 20 us of host encoding, 61 us of GPU time and 90 us wall, against
  3,916 / 346 / 4,321 us before metadata caching and reusable page tables.

- **Decode review, row specialization.** Repeating the whole encode with four timed rounds of at least 20 ms
  on the M4 Max (32 query heads, 8 KV heads, dimension 128, FP16 O), 512 / 4096 / 32768 keys took
  64.8 / 94.6 / 410.4 us on 1.11.0 and 51.4 / 71.8 / 345.2 us with row specialization alone.
  Subgroup reductions on the specialized kernel measured 41.4 / 65.3 / 329.3 us. Each subgroup processes
  one row independently, then the group shares its weights for the value product. On devices with subgroup
  arithmetic, the FP32 probability sum rounds in subgroup reduction order. The scalar attention bound covers
  this order. Devices without subgroup arithmetic use the fixed-tree version.
  On MoltenVK on the same M4 Max, matched 512 / 4096 / 32768-key encodes took 50.6 / 78.7 / 432.9 us with
  the release kernels, 46.4 / 63.7 / 359.4 us with row specialization, and 39.9 / 58.0 / 335.6 us with both.
  All three Vulkan runs cached immutable kernel metadata. With eight rows per KV head, dimension 256 and 4096
  keys, the release / specialized / subgroup times were 164.8 / 159.5 / 155.6 us on MoltenVK and
  158.4 / 149.7 / 157.0 us on native Metal.
- **Short decode, native Metal.** At 32 / 128 / 257 / 512 keys, the release took 39.5 / 54.5 / 61.4 / 64.8 us.
  One group per output row folded the combine into a single dispatch and took 5.2 / 6.6 / 9.7 / 14.0 us in the
  same benchmark. At 512 keys with 1 / 3 / 8 rows per KV head, direct decode took 14.7 / 13.7 / 18.9 us
  against 39.9 / 52.3 / 85.0 us on the release. Its FP32 dot products, probability sums and value sums round in
  a different reduction order within the existing scalar bound.
- **Padded matrix decode, native Metal.** One SIMD-group matrix tile with four active rows padded to eight took
  87.0 / 123.9 / 759.9 us at 512 / 4096 / 32768 keys against 98.0 / 100.7 / 412.4 us in its paired
  release run. It also rounded P to FP16 for the value product. The direct and subgroup kernels retain FP32 P.
- **Cross-group atomic combine.** A last-group counter needs release/acquire ordering to publish partials from
  other groups. SDK Slang 2026.1 lowered `Atomic<uint>.add(1, MemoryOrder.AcquireRelease)` to a Metal
  `atomic_fetch_add_explicit` with `memory_order_seq_cst` on ordinary device storage. The M4 Max runtime
  compiler rejected that overload, so this candidate has no GPU time.

- **Alternatives that lost:**
  - **The portable flash kernel on Metal:** 0.66 / 2.5 / 9.9 ms at 512 / 1024 / 2048.
  - **The matrix kernel loading K and V from device memory:** 0.85 / 3.0 / 11.4 ms. Each matrix served one product, and
    all four SIMD-groups loaded it.
  - **16 rows per SIMD-group:** 0.98 / 3.2 / 11.4 ms; the extra matrices per lane cost more than the reuse saved.
  - **The flash kernel for decode:** 967 us at 32768 keys, because 12 of a group's 16 rows were idle.
  - **The decode kernel:**
    - one V load at a time: 740 us;
    - 4096 scores per group: 550 us, since fewer groups fit a core;
    - one reduction tree for all rows: 87 against 57 us at 4096 keys.

## `PagedKvCache`

Keys and values of many sequences in fixed-size pages of a pool (1.11.0).

```java
try (var cache = PagedKvCache.create(device, new PagedKvCache.Config(layers, kvHeads, headDim, 64, pages))) {
    var seq = cache.newSequence();
    cache.reserve(encoder, seq, tokens);                    // pages, copy on write
    for (int l = 0; l < layers; l++)
        cache.write(encoder, l, seq, position, k, v, tokens, tokens * headDim, headDim);   // [kvHeads][tokens][headDim]
    attention.encode(encoder, q, cache, layer, seq, o, shape.withKvHeads(kvHeads));
    var branch = cache.fork(seq);                           // shares every page
}
// a decode step for many sequences at once (1.11.1): Q and O are [batch][heads][queries][headDim]
attention.encodeBatch(encoder, q, cache, layer, List.of(seqA, seqB, seqC), o, AttentionF16.DecodeBatch.of(heads, kvHeads, headDim));
```

- **Pages:** a page holds `pageSize` tokens (a multiple of 32) of every KV head, `[kvHeads][pageSize][headDim]` FP16.
  Each layer has its own K and V pools, and a page index means the same tokens in every layer, so one page list
  serves the whole model.
- **Steps:**
  - `reserve` grows a sequence by n tokens: it takes pages from the pool and records any copy on write.
  - `write` stores one layer's keys and values. Overwriting a shared range after a fork or truncation first copies the affected pages in every layer. Its strides take head-major and token-major sources.
  - `truncate` shortens a sequence (a rejected speculation).
- **Sharing:**
  - **`fork`:** shares all of a sequence's pages (reference counts): the mechanism prefix caching needs. The prefix
    index itself belongs to the serving layer.
  - **Copy on write:** a page is written only while one sequence holds it. `reserve` copies a shared, partly filled
    last page first, in every layer.
- **Facts without a sync:**
  - **`stats()`:** total, free, pinned (referenced by an active sequence), evictable (referenced only by unpinned
    ones) and shared pages, and open sequences.
  - **Per sequence:** `tokens()` and `pages()`.

  All of these are host-side bookkeeping.
- **Attention:** reads K and V through an immutable snapshot of the sequence's page table in shared memory. Layers
  attending the same page list reuse the snapshot. Switching sequences or changing a page index creates a new
  snapshot on the next use. Recorded commands retain their original table. On the M4 Max, four layers of
  512-key decode with cached kernel metadata took 224 µs on the GPU with a private table upload per layer
  and 195 µs with the snapshot. Wall time fell from 343–347 to 290–293 µs in two runs each.
- **Recording lifetime.** Before each submission, single-sequence and batched attention check the captured
  page mappings of each referenced sequence. Truncating, remapping or closing one of those sequences
  requires a new recording. A fork keeps read recordings valid and requires recapture for writes.
  A replayed write can advance into newly reserved tokens inside pages that were private at capture.
  Paged dispatches retain the captured pool and table bindings. Rejection raises
  `ComputeException.Code.STALE_RECORDING` before GPU work. Batch headers retain their captured lengths.
  On the M4 Max, unchanged 512-token decode with one KV write and one paged attention read took
  23.21 → 25.38 µs of host submission time on Metal and 30.46 → 30.38 µs on MoltenVK
  (alpha.3 → alpha.4). Submit through completion measured 229.88 → 244.21 µs and
  231.33 → 218.04 µs respectively. Each figure is the median of three fresh-JVM medians,
  with 100 warm-ups and 900 samples per JVM under the shared lock. The timing ranges overlap.
- **Batched decode (1.11.1):** `AttentionF16.encodeBatch` decodes a batch of sequences of different lengths, which may
  share pages, in one dispatch, as continuous batching needs.
  - **How:** group x of the decode kernel is the sequence. Its tokens and the offset of its pages come from a header
    in the batch's page table.
  - **Ranges:** chosen for parallelism (about 256 groups), and a range longer than the kernel's score memory is taken
    in chunks. A large batch gets one range per sequence and needs no combine.
  - **The table:** kept, immutable, while the batch and its sequences' tokens and pages are unchanged, so the layers
    of a step share it.
  - **Rows:** at most 8 per KV head (`heads / kvHeads * queries`). Batched prefill is not covered.
  - **Measured** (M4 Max, 32 heads, 8 KV heads, head dimension 128, FP16 O, each sequence on its own pages):

    | Batch x keys | Batched: GPU / host | One encode per sequence: GPU / host |
    |---|---|---|
    | 8 x 4096 | 422 us (318 GB/s) / 12 us | 580 / 70 us |
    | 32 x 1024 | 414 us (324 GB/s) / 7 us | 1,251 / 223 us |
    | 32 x 4096 | 1,549 us (347 GB/s) / 10 us | 2,323 / 209 us |
    | 64 x 512 | 373 us (360 GB/s) / 8 us | 1,420 / 337 us |

- **Long-context paged decode:** at 32,768 keys and batch one on the M4 Max, reusing one layer's
  FP16 pages took 379 µs per call on Metal. Rotating through 384 MiB of layers also took 379 µs.
  At 4,096 keys the same comparison took 67.6 and 73.4 µs. [Working-set measurements and codec study](paged-kv-study.md)

- **Tests:**
  - **Paged against contiguous:** a cache built through `reserve`, `write`, `fork` with copy on write, and `truncate`
    gives the same bits as the contiguous attention over the same keys and values, on all three backends. The test
    covers decode, prefill and split shapes, and checks the stats at each step.
  - **Batched decode:** checked element by element against each sequence's own fused bound. The batches cover mixed
    lengths (1 to 4100 keys), 33 sequences in chunked ranges, two queries per sequence, and a fork sharing pages.
  - **The fixed-tree kernel:** forced through the same checks, since every device here would otherwise take the
    subgroup kernel.

## Training kernels (1.12.0)

Backward passes for the forward kernels above, a loss and two optimizers. Every reduction is in a fixed order (no
atomics), so a device's gradients do not depend on scheduling. Each backward reference (`backwardExact`, and the
formulas the attention test uses) is checked against finite differences of its forward pass in double
(`GradientReferenceTest`).

```java
// forward with the log-sum-exp, then the backward pass
attention.encode(e, q, k, v, o, lse, shape);
attention.backward(e, q, k, v, o, lse, dO, dQ, dK, dV, shape);
norms.backward(e, Norms.Kind.RMS, h, weight, dy, dh, dWeight, null, Norms.BackwardShape.of(rows, n, eps), true);
crossEntropy.encode(e, logits, targets, loss, logits, 1f / tokens, CrossEntropy.Shape.of(rows, vocab));   // dlogits in place
optimizer.adamW(e, param, grad, Precision.FP32, m, v, clipScale, fp16Weights, n, Optimizer.AdamW.of(3e-4f, 0.1f), step);
```

### Activations and softmax

- **`Activations.Binary` provides three backward passes:** each takes `a = x`, the forward input, and `b = dy`.
  - **`RELU_BACKWARD`:** exact.
  - **`SILU_BACKWARD` and `GELU_BACKWARD`:** bounded. The bounds are absolute, carried through each step from exp's
    error, because the derivatives cross zero.
  - **SwiGLU's gradients compose from them:** `d(gate) = SILU_BACKWARD(gate, dy * up)`, `d(up) = dy * silu(gate)`.
- **`Softmax.backward`:** `dx = y (dy - sum dy y)` over each row's unmasked columns, with the forward pass's mask,
  batches and layouts, for FP32 or FP16 y.
  - **Accuracy:** the sum uses the forward pass's fixed tree, and the result is within
    `|y| (k 2^-24 sum|dy y| + 2^-24 |dy - sum|) + 2^-24 |dx|`.
  - **Measured:** the worst error is 48 % of that bound.

### `Norms.backward`

RMSNorm's and LayerNorm's dv from v (x, or h after the residual add), w and dy.

- **Statistics:** recomputed as the forward pass computed them.
- **Accumulate:** adds dv to the existing buffer, which carries the residual stream's gradient. With the forward
  pass's `h = x + res`, the result is the gradient of both x and res.
- **The weight and bias gradients** are added to `dWeight` and `dBias`, so zero them before the first micro-batch.
  - **How:** each group of 16 rows builds column partials row by row, and a column kernel adds the blocks in order.
- **Tests:** dv, dWeight and dBias are checked against the double reference for both kinds and both input types,
  including row lengths from 1 to 4096.

### `CrossEntropy`

`loss[r] = lse(row) - l[t]` and `dl = scale (softmax - one-hot)`.

- **Log-sum-exp:** the multi-group `Reduce.logSumExp`.
- **Loss and gradient:** one dispatch over the elements. The gradient may overwrite the logits.
- **Targets:** uint32 on the GPU.
  - `CrossEntropy.IGNORE` gives a row of zeros.
  - A target past the vocabulary fails the submission.
- **Accuracy:** within the log-sum-exp's bound carried through, checked at a vocabulary of 128256.

### `Optimizer`

AdamW and SGD (momentum, Nesterov, weight decay) over FP32 parameters.

- **Gradients:** FP32 or FP16.
- **Gradient scale (optional):** a single float read on the GPU, for clipping or unscaling a loss scale without a host
  sync.
- **FP16 copy (optional):** of the updated parameters, the weights a mixed-precision forward pass reads.
- **Bit for bit `adamWReference` and `sgdReference`:** every operation rounds once, none fused.
  - **Division and square root:** correctly rounded on all three test backends (0 ULP measured).
  - **NNJava's `GpuOptim`** holds twins that fuse two operations, as `Optimizer` does.

### Attention: the training forward pass and the backward pass

- **Forward:** `AttentionF16.encode(..., lse, shape)` also writes each row's log-sum-exp of the scaled scores. The
  flash kernels and the combine write it. A shape that would decode runs a flash kernel instead.
- **Backward:** `AttentionF16.backward` gives dQ, dK and dV in FP32 from Q, K, V, O, L and dO.
  - **Kernels:**
    1. a pre-pass for `D = rowsum(dO O)`;
    2. a kernel per block of 16 keys that walks its queries for dK and dV;
    3. a kernel per block of query rows that walks its keys for dQ.
  - **P:** recomputed from L in FP32.
  - **Coverage:** grouped-query attention, the causal mask (with blocks skipped) and caches longer than the keys.
  - **On Apple GPUs (1.12.1):** native Metal at head dimensions 64 and 128 runs hand-written `simdgroup_matrix`
    kernels.
    - **dQ:** 32-row groups over 32-key blocks.
    - **dK and dV:** 32-key groups over 16-row tiles.
    - **Rounding:** dO, P and dS are rounded to FP16 for the products, as the forward matrix path rounds P. Every sum
      is still in a fixed order.
    - **Elsewhere:** reproducible mode (`-Ddynamisgpu.reproducible=true`) and other devices run the portable kernels,
      with P and dS in FP32.
- **Accuracy:** each gradient element is checked against double from the same half inputs, within a bound that
  carries the forward pass's errors in O and L and every step of the backward's own.
  - **Portable kernels:** the worst measured error is 48 % of the bound, at head dimension 2 with FP16 O; most shapes
    measure under 10 %.
  - **The matrix path:** its bound adds the FP16 roundings, which dominate; the worst measured error is 81 % of it.
  - **Coverage:** both paths are tested on Metal (a test switch forces the portable one).
- **Measured** on an M4 Max: 32 heads, head dimension 128, causal, FP16 O.

  | Sequence | Training forward | Backward, matrix (1.12.1) | Backward, portable (1.12.0) |
  |---|---|---|---|
  | 512 | 0.41 ms | 2.84 ms | 3.5 ms |
  | 1024 | 1.38 ms | 9.84 ms | 13.2 ms |
  | 2048 | 5.15 ms | 37.8 ms | 51.5 ms |

  - **Each matrix kernel alone, at 2048:** dQ 16.8 ms against about 22 for the portable kernel, and dK and dV
    21.1 ms against 29.1.
  - **Alternatives that lost:**
    - **dQ over key blocks of 16** (half the threadgroup memory): the same time.
    - **K and V held in registers for dK and dV, with 32-row tiles:** 23.6 ms.
    - **Running each thread's dot products one after the other (portable):** the backward took 65.7 ms at 2048.
  - **The cost of determinism:** the dQ kernel recomputes P and dP. FlashAttention-2 instead accumulates dQ with float
    atomics, whose results depend on scheduling, and that is not used.
  - **What is left:** each matrix kernel still takes 3 to 4 times the forward pass's time, for 1.5 to 2 times its
    matrix work. The elementwise passes go through threadgroup memory.

### Attention fidelity baselines

DynamisGPU and NNJava timing steps acquire the same exclusive host lock at `/tmp/dynamis-gpu-benchmark.lock`.
A second run waits until the holder exits, including when the runner accounts have different temporary directories.
Use `scripts/with-benchmark-lock.py` from the pinned DynamisGPU workflow checkout for local calibration.

#### M4 Max staging calibration

The table gives staged / compact GPU milliseconds for 32 causal heads, head dimension 128 and FP16 output. Each pair ran under the shared lock on NNJava `2381ec5`, with a fresh JVM for each configuration. The second sweep reversed variant, backend and token-count order. Each process warmed up twice, then profiled five individual submissions and reported the median per dispatch. Cells are medians of the JVM medians. Metal at 512 and MoltenVK at 2,048 had four additional alternating pairs. Dispatch timestamps include profiler overhead and the two gradient times need not add up to the unprofiled backward gate.

| Backend | Tokens | Forward | Forward with LSE | dK/dV | dQ |
|---|---:|---:|---:|---:|---:|
| metal | 512 | 0.70 / 0.63 | 0.64 / 0.62 | 2.65 / 3.98 | 1.55 / 1.72 |
| metal | 1,024 | 1.44 / 1.28 | 1.43 / 1.28 | 5.83 / 12.10 | 4.27 / 5.30 |
| metal | 2,048 | 5.08 / 4.68 | 5.09 / 4.68 | 31.63 / 45.24 | 25.63 / 64.41 |
| metal | 4,096 | 19.82 / 18.31 | 19.85 / 18.22 | 122.43 / 177.36 | 89.52 / 256.05 |
| metal | 8,192 | 77.58 / 72.21 | 77.61 / 72.15 | 482.80 / 705.66 | 329.89 / 1018.67 |
| moltenvk | 512 | 0.65 / 1.02 | 0.65 / 1.02 | 2.03 / 0.89 | 1.52 / 2.10 |
| moltenvk | 1,024 | 2.42 / 3.76 | 2.41 / 3.75 | 22.04 / 18.39 | 15.22 / 10.78 |
| moltenvk | 2,048 | 9.42 / 14.86 | 9.40 / 14.81 | 98.97 / 102.82 | 71.22 / 58.52 |
| moltenvk | 4,096 | 37.83 / 60.96 | 37.87 / 60.84 | 391.91 / 416.81 | 280.51 / 235.27 |
| moltenvk | 8,192 | 151.21 / 247.48 | 151.26 / 247.62 | 1455.39 / 1698.85 | 1034.97 / 962.50 |

The Metal profile uses compact forward at head dimension 128 and staged backward. For dimension 64, both FP16 and FP32 output use staged forward. Two supplemental locked sweeps covered the other three native Metal forward entry points at the same five lengths. At 4,096 tokens, the two FP16 runs at dimension 64 measured 6.50/6.83 and 6.49/6.87 ms (staged/compact). The FP32 runs measured 6.54/6.90 and 6.49/6.84 ms. At dimension 128, FP32 measured 19.87/18.39 and 19.81/18.31 ms. The shared staged shader serves both dimension-64 entries. On MoltenVK, forward prefers staged. dK/dV prefers staged from 4,096 keys and compact below that. At 2,048 its results overlapped across six pairs. dQ prefers staged up to 512 keys and compact thereafter. Devices without a matching profile use compact staging. The compiled memory requirements still govern eligibility.

To repeat a measurement on the calibration runner, invoke `-Dtest=StagingCalibration#calibrate` in the GPU profile with `-Dstaging.backend=metal` or `moltenvk`, `-Dstaging.tokens=2048`, and `-Ddynamisgpu.test.attention.staged=true` or `-Ddynamisgpu.test.attention.compact=true`. Run each invocation in a fresh JVM under the shared lock. The removed Metal forward branch can be measured by running the calibration test against the parent commit's kernels.

The fidelity job checks the selected pipelines at all five lengths. It also times 2,048 tokens, with limits of 52 ms for Metal backward and 12 ms for MoltenVK fused forward. On the updated profile, fused forward / backward measured 4.64 / 37.69 ms on Metal and 9.42 / 167.88 ms on MoltenVK. The correctness jobs exercise the profile and both forced staging choices when supported. Previous measurements and the reasoning behind the timing limits are in the [pre-N1 fidelity baselines](https://github.com/ljramones/NNJava/blob/2381ec533b78563304c244931615101de399a5f3/docs/primitives.md#attention-fidelity-baselines).

| Tokens | Restored Metal fused forward | Restored Metal backward |
|---:|---:|---:|
| 512 | 0.42 ms | 2.85 ms |
| 1,024 | 1.38 ms | 9.93 ms |
| 2,048 | 5.08 ms | 38.57 ms |

Pre-G1 at 2,048 tokens, Metal backward measured 37.88 and 38.81 ms and MoltenVK fused forward measured
9.50 and 9.53 ms. The restored Vulkan selector measured 9.36 ms on MoltenVK. Metal grouped-query decode
with 32 query heads and eight KV heads measured 9.9, 46.2 and 331.4 µs at 512, 4,096 and 32,768 cached keys.

The MoltenVK backward comparison used four fresh JVMs per revision on one M4 Max under a single benchmark
lock, in the order A, B, B, A, B, A, A, B. A was the pre-G1 control at `cf6a3fc`; its attention, Vulkan
backend and benchmark sources match tag `v1.16.0`. B was the `v1.17.0` merge at `48e299d`.

| Revision | 2,048-token backward runs (ms, in execution order) | Median |
|---|---|---:|
| Pre-G1 | 160.93, 162.74, 163.82, 162.58 | 162.66 ms |
| 1.17.0 | 162.47, 161.87, 162.75, 164.68 | 162.61 ms |

The historical 1.14.1 result was 154.97 ms and the
1.17.0 merge CI run measured 182.25 ms. The matched revisions differed by 0.05 ms. [1.14.1 benchmark](https://github.com/ljramones/DynamicGPU/blob/main/docs/benchmarks-1.14.1.md) · [1.17.0 merge CI](https://github.com/ljramones/DynamicGPU/actions/runs/47447585451)

## Tensor programs (1.14.0)

1.14.0 adds what NNJava's adapter needs to run whole tensor programs on the GPU (its requests G-T1 to G-T7, in
NNJava's `docs/numerical-coverage.md`). Every kernel accumulates in a fixed order: none uses float atomics.

### Activations

`Activations` implements sigmoid and the sigmoid and tanh backward operations. DynamisGPU implements the general tanh function.
- **Backward from the input:** like the other activation gradients, they take the forward input (`a = x`,
  `b = dy`), not the output. Vectrix's CPU versions take the output; the input form has no cancellation.
- **tanh:** below |x| = 0.625 an odd polynomial (the Taylor series through x^25); above, `1 - 2 / (exp(2|x|) + 1)`
  with x's sign, where the subtraction amplifies exp's error at most 0.8 times. Below 2^-12 it returns x, so -0 and
  subnormals keep their bits.
- **Gradients:** both derivatives are even, computed from `e = exp(-|x|)` (sigmoid: `e / (1 + e)^2`) and
  `e = exp(-2|x|)` (tanh: `4e / (1 + e)^2`), so they stay relative for large |x|. Where e is below 2^-126 (|x| above
  about 87, or 43.6 for tanh) a device that flushes subnormals gives 0.
- **Measured** on an M4 Max, native Metal and MoltenVK, over 65,536 inputs in [-90, 90]: sigmoid 3 ULP, tanh 2,
  both backward passes 5, within contracts of `(6 + 2|x|)`, `(8 + 4|x|)` and `(9 + 2|x|)` / `(9 + 4|x|)` ULP.
- **Not done:** GELU's erf form; `GELU` remains the tanh form.

### `GradientClip`

- **`squaredNorm(parts, out)`:** the sum of squares of a list of FP32 tensors (any views) into one GPU value: chunks
  of 4096 elements per group, fixed trees, then one group combines the partials, tensor after tensor. Bit for bit
  `GradientClip.referenceSquaredNorm` on every device.
- **`clip(sumSq, maxNorm, parts)`:** scales the tensors in place by `maxNorm / sqrt(s)` when `sqrt(s) > maxNorm`,
  reading s on the GPU (no host round trip per step), and leaves them unchanged otherwise (also when s is NaN), as
  Vectrix's `Optim.clipFactor`. Within 9 ULP: the device's sqrt and division, then one product.

### Masks in `Softmax`

- **Valid lengths:** `encode` and `backward` take an optional uint32 buffer of lengths. Matrix z also masks the
  columns at or past `lengths[z / lengthGroup]`, so batched attention scores (sequences x heads, lengthGroup the head
  count) ignore each sequence's padding keys. It combines with the causal mask.
- **Fully masked rows:** a row with no unmasked column, and since 1.14.0 a row whose unmasked scores are all
  -infinity (an additive mask), is all zeros, and its gradient is zero (a -0 where the mask was additive).
- **Not in `AttentionF16`:** its fused kernels take only the causal mask. Padded attention composes from `GemmF16`
  (scores), `Softmax` with lengths, and `GemmF16` (values), forward and backward.

### `Rope` backward

`encodeBackward` rotates the gradient by the negated angle, the rotation's gradient (it is orthogonal), for both
layouts and partial rotary dimensions. `b (-sin)` is `-(b sin)` exactly, so it is bit for bit
`Rope.referenceBackward` on every device. `GradientReferenceTest` checks it against the forward rotation's columns.

## Planned

- **A faster attention backward:** the matrix path runs at about 7 times the forward pass's time.
- **Batched prefill across sequences:** batched decode (1.11.1) takes at most 8 rows per KV head. Mixing prompt
  chunks of several sequences into one dispatch is not covered.
- **GEMM:** a Vulkan cooperative-matrix path, once there is hardware to test it on; a faster FP32 matrix kernel.
- **Quantized weights:** a quantized form of the matrix kernel for prefill.
- **GELU's erf form,** convolution and pooling (NNJava's G-T8), and mixed-precision training support (G-T9).

package org.dynamisengine.nn.bench;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.function.BiConsumer;
import java.util.stream.IntStream;
import org.dynamisengine.nn.cpu.Rope;
import org.dynamisengine.nn.formats.Gguf;
import org.dynamisengine.nn.formats.TensorFile;
import org.dynamisengine.nn.gpu.primitives.DecodeAttention;
import org.dynamisengine.nn.gpu.primitives.Norms;
import org.dynamisengine.vectrix.core.ReproducibleMath;

/**
 * CPU twin of NNJava's exact-tier GPU forward pass (Larry 2026-12-12, option (c)): a Llama GGUF with Q4_0 matrices,
 * paged FP16 KV, DynamisGPU reproducible mode ({@code -Ddynamisgpu.reproducible=true}, provider
 * {@code dynamis-gpu-throughput}). Its logits are meant to equal the GPU's bit for bit at every prefill and decode step.
 * <p>
 * It composes DynamisMLKernels' and Vectrix's CPU twins, in the order {@code CausalLanguageModel},
 * {@code TransformerBlock}, {@code MultiHeadAttention} and {@code GatedFeedForward} run them:
 * <ul>
 * <li>embedding: {@code QuantizedMatrix.value} ({@code q d}) of the Q4_0 table ({@code Embedding} primitive);</li>
 * <li>RMSNorm (FP32 in and out, reproducible): {@code Norms}' fixed order, 256 thread partials, the kit's width-halving
 *     tree, {@code fl(sum * fl(1/n))}, {@link Norms#fixedRsqrt}, then {@code (v - 0) inv w} (norm_body.slang);</li>
 * <li>projections: the FP32 input rounded to FP16 (DynamisGPU {@code Cast}, round to nearest even), then
 *     {@code QuantizedGemm} C2.1 SKINNY for passes of at most 16 rows and TILED above, no epilogue, FP32 C. The fast
 *     loops here are {@code QuantizedGemm.reference}'s sums (checked against it by {@link ExactTierCpuTwinTest});</li>
 * <li>RoPE: dynamis-ml-kernels-cpu {@code Rope.plan(64, base, HALF).apply} (GpuRope's twin);</li>
 * <li>attention: Q, K and V rounded to FP16 (the KV cache holds FP16); passes of more than 16 rows run the
 *     reproducible flash ({@code AttentionF16.reproducibleReference}'s order with the FP32-output store), passes of at
 *     most 16 rows run C2.4 ({@link DecodeAttention#reference}), rounded to FP16 and widened;</li>
 * <li>SiLU: {@code x * ReproducibleMath.sigmoid(x)} (Vectrix; GpuActivations' twin); MULTIPLY and ADD in FP32;</li>
 * <li>final RMSNorm, then the tied Q4_0 embedding as the LM head.</li>
 * </ul>
 */
final class ExactTierCpuTwin {
    static final int HEAD_DIM = 64, CHUNK = 32, SKINNY_MAX_M = 16, ACCUMULATORS = 16;

    /** A Q4_0 matrix in GGML block order: per row, per 32-element block an FP16 scale d and 32 signed codes. */
    static final class Q4 {
        final int rows, cols, units;
        final byte[] codes;    // rows * cols, q - 8
        final float[] scales;  // rows * units, d as FP32 (exact)

        Q4(int rows, int cols, byte[] ggml) {
            if (cols % 32 != 0 || ggml.length != (long) rows * (cols / 32) * 18) throw new IllegalArgumentException("not Q4_0 " + rows + "x" + cols);
            this.rows = rows;
            this.cols = cols;
            this.units = cols / 32;
            codes = new byte[rows * cols];
            scales = new float[rows * units];
            for (int r = 0; r < rows; r++) {
                for (int b = 0; b < units; b++) {
                    int src = (r * units + b) * 18;
                    scales[r * units + b] = Float.float16ToFloat((short) ((ggml[src] & 0xFF) | (ggml[src + 1] & 0xFF) << 8));
                    int c0 = r * cols + b * 32;
                    for (int i = 0; i < 16; i++) {
                        int v = ggml[src + 2 + i] & 0xFF;
                        codes[c0 + i] = (byte) ((v & 0xF) - 8);
                        codes[c0 + 16 + i] = (byte) ((v >>> 4) - 8);
                    }
                }
            }
        }

        /** {@code QuantizedMatrix.value}: {@code fl(q d)}, exact. */
        float value(int r, int c) {
            return (float) codes[r * cols + c] * scales[r * units + c / 32];
        }
    }

    record Layer(float[] attentionNorm, float[] feedForwardNorm, Q4 query, Q4 key, Q4 value, Q4 output, Q4 gate, Q4 up, Q4 down) { }

    final int width, layers, heads, kvHeads, hidden, vocabulary, capacity;
    final float eps;
    final double ropeBase;
    final Q4 embedding;
    final float[] finalNorm;
    final Layer[] blocks;
    final Rope rope;
    final float scale = (float) (1 / Math.sqrt(HEAD_DIM));   // GpuPagedAttention: (float) (1 / Math.sqrt(headDim))
    /** The FP16 KV cache: [layer][kvHead][position * 64 + c]. */
    final short[][][] keys, values;
    int length;
    /** Optional observer of named intermediates (layer, point), for bisecting against GPU dumps. */
    BiConsumer<String, float[]> trace = (name, values) -> { };

    private ExactTierCpuTwin(Map<String, Object> metadata, Map<String, Q4> matrices, Map<String, float[]> vectors, int capacity) {
        width = integer(metadata, "llama.embedding_length");
        layers = integer(metadata, "llama.block_count");
        heads = integer(metadata, "llama.attention.head_count");
        kvHeads = integer(metadata, "llama.attention.head_count_kv");
        hidden = integer(metadata, "llama.feed_forward_length");
        // GgufLlamaCheckpoint: (float) number(...epsilon), number(...freq_base) as double
        eps = (float) ((Number) metadata.get("llama.attention.layer_norm_rms_epsilon")).doubleValue();
        ropeBase = ((Number) metadata.get("llama.rope.freq_base")).doubleValue();
        if (width / heads != HEAD_DIM) throw new IllegalArgumentException("head dimension " + width / heads);
        embedding = matrices.get("token_embd.weight");
        vocabulary = embedding.rows;
        finalNorm = vectors.get("output_norm.weight");
        blocks = new Layer[layers];
        for (int i = 0; i < layers; i++) {
            String p = "blk." + i + ".";
            blocks[i] = new Layer(vectors.get(p + "attn_norm.weight"), vectors.get(p + "ffn_norm.weight"), matrices.get(p + "attn_q.weight"),
                    matrices.get(p + "attn_k.weight"), matrices.get(p + "attn_v.weight"), matrices.get(p + "attn_output.weight"),
                    matrices.get(p + "ffn_gate.weight"), matrices.get(p + "ffn_up.weight"), matrices.get(p + "ffn_down.weight"));
        }
        // GpuTensorKernels.rotary: Rope.plan(dim, base, factors (none here), HALF) -- MultiHeadAttention's half pairing
        rope = Rope.plan(HEAD_DIM, ropeBase, null, Rope.Layout.HALF);
        this.capacity = capacity;
        keys = new short[layers][kvHeads][capacity * HEAD_DIM];
        values = new short[layers][kvHeads][capacity * HEAD_DIM];
    }

    private static int integer(Map<String, Object> metadata, String key) {
        return ((Number) metadata.get(key)).intValue();
    }

    /** Loads a Llama GGUF whose matrices are Q4_0 and whose norms are F32, as GgufLlamaCheckpoint maps it. */
    static ExactTierCpuTwin load(Path gguf, int capacity) throws IOException {
        try (TensorFile file = Gguf.open(gguf)) {
            var metadata = file.metadata();
            if (metadata.containsKey("rope_freqs.weight") || !"none".equals(metadata.getOrDefault("llama.rope.scaling.type", "none"))) {
                throw new IllegalArgumentException("the twin covers standard rotary frequencies only");
            }
            int heads = integer(metadata, "llama.attention.head_count"), kvHeads = integer(metadata, "llama.attention.head_count_kv");
            var matrices = new java.util.HashMap<String, Q4>();
            var vectors = new java.util.HashMap<String, float[]>();
            for (var tensor : file.tensors().values()) {
                MemorySegment data = file.data(tensor.name());
                switch (tensor.type().name()) {
                    case "Q4_0" -> {
                        int rows = Math.toIntExact(tensor.shape().getFirst()), cols = Math.toIntExact(tensor.shape().getLast());
                        byte[] bytes = data.toArray(ValueLayout.JAVA_BYTE);
                        if (tensor.name().endsWith(".attn_q.weight")) bytes = splitHalves(bytes, rows, heads);
                        if (tensor.name().endsWith(".attn_k.weight")) bytes = splitHalves(bytes, rows, kvHeads);
                        matrices.put(tensor.name(), new Q4(rows, cols, bytes));
                    }
                    case "F32" -> {
                        float[] v = new float[Math.toIntExact(tensor.elements())];
                        MemorySegment.copy(data, ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN), 0, v, 0, v.length);
                        vectors.put(tensor.name(), v);
                    }
                    default -> throw new IllegalArgumentException("unsupported tensor type " + tensor.type() + " for " + tensor.name());
                }
            }
            if (matrices.containsKey("output.weight")) throw new IllegalArgumentException("the twin covers tied embeddings only");
            return new ExactTierCpuTwin(metadata, matrices, vectors, capacity);
        }
    }

    /** GgufLlamaCheckpoint.ordered: GGUF Llama Q/K rows are interleaved; NNJava splits the two rotary halves (whole rows). */
    static byte[] splitHalves(byte[] bytes, int rows, int heads) {
        int rowBytes = bytes.length / rows, half = HEAD_DIM / 2;
        byte[] out = new byte[bytes.length];
        for (int head = 0; head < heads; head++) {
            for (int part = 0; part < 2; part++) {
                for (int i = 0; i < half; i++) {
                    int source = (head * HEAD_DIM + 2 * i + part) * rowBytes, target = (head * HEAD_DIM + part * half + i) * rowBytes;
                    System.arraycopy(bytes, source, out, target, rowBytes);
                }
            }
        }
        return out;
    }

    void reset() {
        length = 0;
    }

    /** The prefill: logits of the prompt's last row. */
    float[] prefill(int[] prompt) {
        if (length != 0) throw new IllegalStateException("reset before prefill");
        return append(prompt);
    }

    /** One decode step: the logits of {@code token}. */
    float[] decode(int token) {
        if (length == 0) throw new IllegalStateException("prefill before decode");
        return append(new int[] {token});
    }

    private float[] append(int[] tokens) {
        int t = tokens.length, pos0 = length;
        if (pos0 + t > capacity) throw new IllegalArgumentException("capacity exceeded");
        boolean skinny = t <= SKINNY_MAX_M;   // QuantizedGemm.algorithm(shape, w) in reproducible mode
        float[] x = new float[t * width];
        for (int r = 0; r < t; r++) for (int c = 0; c < width; c++) x[r * width + c] = embedding.value(tokens[r], c);
        trace.accept("embedding", x);
        for (int i = 0; i < layers; i++) {
            x = block(i, blocks[i], x, t, pos0, skinny);
            trace.accept("block" + i, x);
        }
        // CausalLanguageModel: finalNorm, then the tied projection (all rows on the GPU; the rows are independent)
        float[] last = java.util.Arrays.copyOfRange(x, (t - 1) * width, t * width);
        float[] normalized = rmsNorm(last, 1, width, finalNorm, eps);
        trace.accept("finalNorm", normalized);
        float[] logits = gemm(half(normalized), 1, embedding, skinny);
        length = pos0 + t;
        return logits;
    }

    /** TransformerBlock.compute: residual = x + attention(norm(x)); x' = residual + ffn(norm(residual)). */
    private float[] block(int index, Layer w, float[] x, int t, int pos0, boolean skinny) {
        String p = "block" + index + ".";
        float[] normalized = rmsNorm(x, t, width, w.attentionNorm(), eps);
        trace.accept(p + "attentionNorm", normalized);
        float[] n16 = half(normalized);
        float[] q = gemm(n16, t, w.query(), skinny), k = gemm(n16, t, w.key(), skinny), v = gemm(n16, t, w.value(), skinny);
        trace.accept(p + "q", q);
        trace.accept(p + "k", k);
        trace.accept(p + "v", v);
        int kvWidth = kvHeads * HEAD_DIM;
        for (int r = 0; r < t; r++) {
            for (int h = 0; h < heads; h++) rope.apply(q, r * width + h * HEAD_DIM, pos0 + r);
            for (int h = 0; h < kvHeads; h++) rope.apply(k, r * kvWidth + h * HEAD_DIM, pos0 + r);
        }
        trace.accept(p + "rq", q);
        trace.accept(p + "rk", k);
        // GpuPagedAttention.attend: Q, K and V cast FP32 -> FP16; K and V written to the cache
        short[] q16 = new short[heads * t * HEAD_DIM];   // [head][row][c]
        for (int r = 0; r < t; r++) {
            for (int h = 0; h < heads; h++) {
                for (int c = 0; c < HEAD_DIM; c++) q16[(h * t + r) * HEAD_DIM + c] = Float.floatToFloat16(q[r * width + h * HEAD_DIM + c]);
            }
            for (int h = 0; h < kvHeads; h++) {
                for (int c = 0; c < HEAD_DIM; c++) {
                    keys[index][h][(pos0 + r) * HEAD_DIM + c] = Float.floatToFloat16(k[r * kvWidth + h * HEAD_DIM + c]);
                    values[index][h][(pos0 + r) * HEAD_DIM + c] = Float.floatToFloat16(v[r * kvWidth + h * HEAD_DIM + c]);
                }
            }
        }
        int keyCount = pos0 + t;
        float[] attended = t > SKINNY_MAX_M ? flash(q16, keys[index], values[index], heads, kvHeads, t, keyCount, scale)
                : decodeAttention(q16, keys[index], values[index], heads, kvHeads, t, keyCount, scale);
        // MultiHeadAttention: [heads][row][c] permuted and packed to [row][head * 64 + c]
        float[] merged = new float[t * width];
        for (int h = 0; h < heads; h++) {
            for (int r = 0; r < t; r++) System.arraycopy(attended, (h * t + r) * HEAD_DIM, merged, r * width + h * HEAD_DIM, HEAD_DIM);
        }
        trace.accept(p + "attention", merged);
        float[] projected = gemm(half(merged), t, w.output(), skinny);
        trace.accept(p + "attentionOutput", projected);
        float[] residual = new float[t * width];
        for (int i = 0; i < residual.length; i++) residual[i] = x[i] + projected[i];
        trace.accept(p + "residual", residual);
        float[] feedInput = rmsNorm(residual, t, width, w.feedForwardNorm(), eps);
        trace.accept(p + "feedForwardNorm", feedInput);
        // GatedFeedForward: down(silu(gate(x)) * up(x))
        float[] f16 = half(feedInput);
        float[] gate = gemm(f16, t, w.gate(), skinny), up = gemm(f16, t, w.up(), skinny);
        trace.accept(p + "gate", gate);
        trace.accept(p + "up", up);
        float[] gated = new float[gate.length];
        for (int i = 0; i < gated.length; i++) gated[i] = silu(gate[i]) * up[i];
        trace.accept(p + "gated", gated);
        float[] down = gemm(half(gated), t, w.down(), skinny);
        trace.accept(p + "down", down);
        float[] out = new float[t * width];
        for (int i = 0; i < out.length; i++) out[i] = residual[i] + down[i];
        return out;
    }

    /** GpuActivations.silu / Vectrix Activations.silu (scalar path): x * sigmoid(x), sigmoid = 1 / (1 + exp(-x)). */
    static float silu(float x) {
        return x * ReproducibleMath.sigmoid(x);
    }

    /** DynamisGPU Cast FP32 -> FP16 (cast.slang f32ToF16: integer round to nearest even), returned as FP32 values. */
    static float[] half(float[] x) {
        float[] out = new float[x.length];
        for (int i = 0; i < x.length; i++) out[i] = Float.float16ToFloat(Float.floatToFloat16(x[i]));
        return out;
    }

    /**
     * Norms.encode (RMS, FP32 in, FP32 out) in reproducible mode, norm_body.slang: 256 thread partials
     * {@code partial + v v} over j = t, t + 256, ..; the kit's width-halving tree; {@code var = sum * fl(1/n)} (the host's
     * invN); {@code inv = fixedRsqrt(var + eps)}; {@code y = (v - 0) inv w}. The order is InferenceConformance's
     * fastExactRmsNormEqualsItsTwin.
     */
    static float[] rmsNorm(float[] x, int rows, int n, float[] w, float eps) {
        float[] y = new float[rows * n];
        float invN = 1f / n;
        IntStream.range(0, rows).parallel().forEach(r -> {
            float[] red = new float[256];
            int off = r * n;
            for (int t = 0; t < 256; t++) {
                float partial = 0f;
                for (int j = t; j < n; j += 256) {
                    float v = x[off + j];
                    partial = partial + v * v;
                }
                red[t] = partial;
            }
            for (int width = 128; width > 0; width /= 2) for (int t = 0; t < width; t++) red[t] = red[t] + red[t + width];
            float inv = Norms.fixedRsqrt(red[0] * invN + eps);
            for (int j = 0; j < n; j++) y[off + j] = (x[off + j] - 0f) * inv * w[j];
        });
        return y;
    }

    /**
     * QuantizedGemm.reference for Q4_0 weights, FP16 A (given as its FP32 values), alpha 1, beta 0, no epilogue: per
     * unit (block) {@code s = sum a q} in order of k (exact products), the term {@code fl(d s)}; TILED adds the terms in
     * order, SKINNY (C2.1) deals unit u to accumulator u % 16 and combines them at strides 8, 4, 2, 1.
     */
    static float[] gemm(float[] a, int m, Q4 w, boolean skinny) {
        int n = w.rows, k = w.cols, units = w.units;
        float[] c = new float[m * n];
        int chunk = 64, chunks = Math.ceilDiv(n, chunk);
        byte[] codes = w.codes;
        float[] scales = w.scales;
        IntStream.range(0, m * chunks).parallel().forEach(task -> {
            int i = task / chunks, j0 = (task % chunks) * chunk, j1 = Math.min(n, j0 + chunk);
            int ai = i * k;
            float[] part = new float[ACCUMULATORS];
            for (int j = j0; j < j1; j++) {
                int cj = j * k, sj = j * units;
                if (skinny) {
                    java.util.Arrays.fill(part, 0f);
                    for (int u = 0; u < units; u++) {
                        float s = 0f;
                        int a0 = ai + u * 32, c0 = cj + u * 32;
                        for (int e = 0; e < 32; e++) s = s + a[a0 + e] * codes[c0 + e];
                        part[u % ACCUMULATORS] = part[u % ACCUMULATORS] + scales[sj + u] * s;
                    }
                    for (int wd = ACCUMULATORS / 2; wd > 0; wd /= 2) for (int t = 0; t < wd; t++) part[t] = part[t] + part[t + wd];
                    c[i * n + j] = part[0];
                } else {
                    float acc = 0f;
                    for (int u = 0; u < units; u++) {
                        float s = 0f;
                        int a0 = ai + u * 32, c0 = cj + u * 32;
                        for (int e = 0; e < 32; e++) s = s + a[a0 + e] * codes[c0 + e];
                        acc = acc + scales[sj + u] * s;
                    }
                    c[i * n + j] = acc;
                }
            }
        });
        return c;
    }

    /** attention_math.slang flashExp / AttentionF16.flashExp in reproducible mode: 0 below -70, else the kit's exp. */
    static float flashExp(float x) {
        return x < -70f ? 0f : ReproducibleMath.exp(x);
    }

    /**
     * AttentionF16's fused flash in reproducible mode (attn_flash_body.slang, AttentionF16.reproducibleReference) for
     * one key range, with the FP32-output kernel's store {@code O = acc fl(1 / l)} (attentionNormalize), not rounded to
     * FP16. Q is [heads][rows][64] FP16; K and V [kvHead][position * 64 + c]. Blocks of 32 keys from 0; each row stops
     * after the last block its group of 16 rows reaches (the kernel's kEnd); later blocks are no-ops in the reference.
     */
    static float[] flash(short[] q16, short[][] k16, short[][] v16, int heads, int kvHeads, int queries, int keyCount, float scale) {
        int hpk = heads / kvHeads, rowsKv = hpk * queries, offset = keyCount - queries;
        long groups = (long) Math.ceilDiv(rowsKv, 16) * kvHeads;
        int splits = groups >= 256 ? 1 : (int) Math.min(Math.ceilDiv(256, groups), Math.ceilDiv(keyCount, 256));
        if (Math.max(1, splits) != 1) throw new UnsupportedOperationException("the twin's flash covers one key range: " + splits + " splits");
        float[] out = new float[heads * queries * HEAD_DIM];
        IntStream.range(0, heads * queries).parallel().forEach(row -> {
            int head = row / queries, qi = row % queries, kvHead = head / hpk;
            int r = (head % hpk) * queries + qi, r0 = r / 16 * 16, rLast = Math.min(r0 + 16, rowsKv) - 1;
            int iMax = r0 / queries != rLast / queries ? queries - 1 : rLast % queries;
            int kEnd = Math.min(keyCount, iMax + offset + 1), limit = qi + offset + 1;
            float[] qf = new float[HEAD_DIM], acc = new float[HEAD_DIM], ss = new float[CHUNK], ps = new float[CHUNK];
            for (int c = 0; c < HEAD_DIM; c++) qf[c] = Float.float16ToFloat(q16[(head * queries + qi) * HEAD_DIM + c]);
            short[] kk = k16[kvHead], vv = v16[kvHead];
            float m = Float.NEGATIVE_INFINITY, l = 0f;
            for (int b = 0; b < kEnd; b += CHUNK) {
                for (int j = 0; j < CHUNK; j++) {
                    int key = b + j;
                    boolean visible = key < kEnd && key < limit;
                    float s = 0f;
                    if (visible) for (int c = 0; c < HEAD_DIM; c++) s = Math.fma(qf[c], Float.float16ToFloat(kk[key * HEAD_DIM + c]), s);
                    ss[j] = visible ? s * scale : Float.NEGATIVE_INFINITY;
                }
                float mb = Float.NEGATIVE_INFINITY;
                for (int j = 0; j < CHUNK; j++) mb = Math.max(mb, ss[j]);
                float mNew = Math.max(m, mb);
                float alpha = m == Float.NEGATIVE_INFINITY ? 0f : flashExp(m - mNew);
                for (int j = 0; j < CHUNK; j++) ps[j] = ss[j] == Float.NEGATIVE_INFINITY ? 0f : flashExp(ss[j] - mNew);
                m = mNew;
                l = l * alpha;
                for (int c = 0; c < HEAD_DIM; c++) acc[c] = acc[c] * alpha;
                for (int j = 0; j < CHUNK; j++) {
                    int key = b + j;
                    l = l + ps[j];
                    for (int c = 0; c < HEAD_DIM; c++) acc[c] = Math.fma(ps[j], key < kEnd ? Float.float16ToFloat(vv[key * HEAD_DIM + c]) : 0f, acc[c]);
                }
            }
            int o = (head * queries + qi) * HEAD_DIM;
            float inverse = 1f / l;
            for (int c = 0; c < HEAD_DIM; c++) out[o + c] = l == 0f ? 0f : acc[c] * inverse;
        });
        return out;
    }

    /**
     * GpuPagedAttention's C2.4 pass (at most 16 rows): {@link DecodeAttention#reference} per (head, row), row r
     * attending keys 0 .. keyCount - queries + r; the kernel's FP16 output, widened exactly to FP32 by Cast.
     */
    static float[] decodeAttention(short[] q16, short[][] k16, short[][] v16, int heads, int kvHeads, int queries, int keyCount, float scale) {
        int hpk = heads / kvHeads;
        float[] out = new float[heads * queries * HEAD_DIM];
        IntStream.range(0, heads * queries).parallel().forEach(row -> {
            int head = row / queries, qi = row % queries, kvHead = head / hpk;
            short[] q = java.util.Arrays.copyOfRange(q16, row * HEAD_DIM, (row + 1) * HEAD_DIM);
            short[] kk = k16[kvHead], vv = v16[kvHead];
            var kv = new DecodeAttention.KeyValues() {
                public short key(int position, int dim) { return kk[position * HEAD_DIM + dim]; }
                public short value(int position, int dim) { return vv[position * HEAD_DIM + dim]; }
            };
            float[] o = DecodeAttention.reference(q, kv, keyCount - queries + qi + 1, 0, scale);
            for (int c = 0; c < HEAD_DIM; c++) out[row * HEAD_DIM + c] = Float.float16ToFloat(Float.floatToFloat16(o[c]));
        });
        return out;
    }

    // --- the trajectory and its comparison ---------------------------------------------------------------------------

    /** The logits of the prefill's last row, then of {@code rows - 1} decode steps fed {@code generated[0 .. rows - 2]}. */
    float[][] trajectory(int[] prompt, int[] generated, int rows) {
        reset();
        float[][] out = new float[rows][];
        out[0] = prefill(prompt);
        for (int step = 1; step < rows; step++) out[step] = decode(generated[step - 1]);
        return out;
    }

    static float[][] readRows(Path file, int rows, int vocabulary) throws IOException {
        var buffer = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
        if (buffer.capacity() != (long) rows * vocabulary * 4) throw new IOException("expected " + rows + " rows of " + vocabulary + ": " + file);
        float[][] out = new float[rows][vocabulary];
        for (int r = 0; r < rows; r++) for (int i = 0; i < vocabulary; i++) out[r][i] = buffer.getFloat((r * vocabulary + i) * 4);
        return out;
    }

    static void writeRows(Path file, float[][] rows) throws IOException {
        var buffer = ByteBuffer.allocate(rows.length * rows[0].length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float[] row : rows) for (float v : row) buffer.putFloat(v);
        Files.write(file, buffer.array());
    }

    /** One row's comparison: bit-equal count, max |diff|, first differing index. */
    record RowDiff(int step, int differing, double maxAbs, int first, int twinArgmax, int gpuArgmax) {
        boolean identical() { return differing == 0; }
    }

    static RowDiff compare(int step, float[] twin, float[] gpu) {
        int differing = 0, first = -1;
        double max = 0;
        for (int i = 0; i < twin.length; i++) {
            if (Float.floatToRawIntBits(twin[i]) != Float.floatToRawIntBits(gpu[i])) {
                differing++;
                if (first < 0) first = i;
                max = Math.max(max, Math.abs((double) twin[i] - gpu[i]));
            }
        }
        return new RowDiff(step, differing, max, first, argmax(twin), argmax(gpu));
    }

    static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
        return best;
    }

    /**
     * {@code ExactTierCpuTwin FIXTURES GPU_LOGITS [TWIN_LOGITS_OUT] [--all-tokens]}: runs the twin over the exact tier's
     * trajectory (fixtures/exact-tier reference prompt and greedy ids, fp32-attention/model.gguf) and compares with the
     * GPU's rows ({@link ExactTierGpuLogits}); {@code --all-tokens} also decodes the last greedy id (41 rows).
     */
    public static void main(String[] args) throws Exception {
        var arguments = new java.util.ArrayList<>(java.util.List.of(args));
        boolean allTokens = arguments.remove("--all-tokens");
        args = arguments.toArray(String[]::new);
        Path fixtures = Path.of(args[0]), gpuFile = Path.of(args[1]);
        var reference = new BenchmarkReference(fixtures.resolve("smollm2-135m"), fixtures.resolve("exact-tier/exact-tier-reference.json"),
                fixtures.resolve("fp32-attention/model.gguf"), true);
        var test = reference.cases.getFirst();
        long started = System.nanoTime();
        int count = test.generated().length + (allTokens ? 1 : 0);
        var twin = load(fixtures.resolve("fp32-attention/model.gguf"), reference.capacity + (allTokens ? 1 : 0));
        long loaded = System.nanoTime();
        float[][] rows = twin.trajectory(test.prompt(), test.generated(), count);
        long finished = System.nanoTime();
        System.out.printf(java.util.Locale.ROOT, "twin: load %.1f s, trajectory %.1f s (%d processors)%n", (loaded - started) / 1e9,
                (finished - loaded) / 1e9, Runtime.getRuntime().availableProcessors());
        if (args.length > 2) writeRows(Path.of(args[2]), rows);
        float[][] gpu = readRows(gpuFile, rows.length, twin.vocabulary);
        int identical = 0;
        for (int step = 0; step < rows.length; step++) {
            var d = compare(step, rows[step], gpu[step]);
            if (d.identical()) identical++;
            System.out.printf(java.util.Locale.ROOT, "step %2d %s differing=%d max|diff|=%.3g first=%d argmax twin=%d gpu=%d expected=%d%n", step,
                    d.identical() ? "IDENTICAL" : "DIFFERS  ", d.differing(), d.maxAbs(), d.first(), d.twinArgmax(), d.gpuArgmax(),
                    step < test.generated().length ? test.generated()[step] : -1);
        }
        System.out.println("identical rows: " + identical + " / " + rows.length);
    }
}

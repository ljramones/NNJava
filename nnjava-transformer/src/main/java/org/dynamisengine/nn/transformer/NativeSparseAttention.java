package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.Parameter;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.nn.UnaryModule;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Native Sparse Attention (Yuan et al., "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse
 * Attention", DeepSeek, 2025), causal self-attention over [batch,time,features] as three gated branches,
 * {@code o_t = Σ_c g_t^c Attn(q_t, K̃_t^c, Ṽ_t^c)} for c in compression, selection and sliding window (Eq. 5), each with
 * its own keys and values (§3.2).
 *
 * <ul>
 * <li><b>Compression</b> (Eq. 7): each complete block of {@code block} keys becomes one key, {@code φ(k_block + P)}, where
 * P is a learned intra-block position embedding and φ a learned linear map of the flattened block. The paper specifies
 * φ only as "a learnable MLP with intra-block position encoding"; this is its single-layer form.</li>
 * <li><b>Selection</b> (Eqs. 8–12): blocks are ranked by the compression branch's attention probabilities summed over
 * the query heads of each KV group, and each query attends to the tokens of its group's {@code selected} best blocks,
 * which always include the first block and the two most recent ones (the paper's setup, §4.1). This class supports the
 * shared blocking the paper states exactly, compression block = stride = selection block, where the selection score is
 * the compression probability itself; Eq. 9's mapping for differing blocks is printed ambiguously and is not
 * implemented. Eq. 8 as printed omits the {@code 1/√d} scale; the scaled compression probabilities are used, which
 * rank identically when each group has one query head. Selection is not differentiable, as in the paper.</li>
 * <li><b>Sliding window</b>: the {@code window} most recent keys, the current one included.</li>
 * </ul>
 *
 * <p>Gates are {@code σ(W_g x + b)} per head and branch. This is the training and prefill form; there is no decoding
 * cache. Parameters and seeds: {@code query} (seed), keys and values for compression, selection and window (+1 to +6),
 * φ for keys and values (+7, +8), position embeddings (+9, +10), {@code gate} (+11, with bias) and {@code output} (+12).
 */
public final class NativeSparseAttention extends AbstractModule implements UnaryModule {
    public record Config(int features, int heads, int kvHeads, int headFeatures, int block, int selected, int window) {
        public Config {
            if (features <= 0 || heads <= 0 || kvHeads <= 0 || heads % kvHeads != 0 || headFeatures <= 0 || block <= 0
                    || selected < 3 || window <= 0) {
                throw new IllegalArgumentException("Invalid native sparse attention configuration (selected counts the 3 fixed blocks)");
            }
        }
    }

    private final Config config;
    private final Linear query, keyCompress, valueCompress, keySelect, valueSelect, keyWindow, valueWindow;
    private final Linear compressKeys, compressValues, gate, output;
    private final Parameter keyPosition, valuePosition;

    public NativeSparseAttention(ExecutionContext context, Config config, long seed) {
        this(context, config, seed, ParameterInitialization.DEFAULT);
    }

    public NativeSparseAttention(ExecutionContext context, Config config, long seed, ParameterInitialization initialization) {
        super(context);
        this.config = java.util.Objects.requireNonNull(config);
        int f = config.features(), dk = config.headFeatures();
        long q = (long) config.heads() * dk, kv = (long) config.kvHeads() * dk;
        try {
            query = register("query", new Linear(context, f, q, seed, false, initialization));
            keyCompress = register("keyCompress", new Linear(context, f, kv, seed + 1, false, initialization));
            valueCompress = register("valueCompress", new Linear(context, f, kv, seed + 2, false, initialization));
            keySelect = register("keySelect", new Linear(context, f, kv, seed + 3, false, initialization));
            valueSelect = register("valueSelect", new Linear(context, f, kv, seed + 4, false, initialization));
            keyWindow = register("keyWindow", new Linear(context, f, kv, seed + 5, false, initialization));
            valueWindow = register("valueWindow", new Linear(context, f, kv, seed + 6, false, initialization));
            compressKeys = register("compressKeys", new Linear(context, (long) config.block() * dk, dk, seed + 7, false, initialization));
            compressValues = register("compressValues", new Linear(context, (long) config.block() * dk, dk, seed + 8, false, initialization));
            try (Tensor a = initialization.normal(context, Shape.of(config.block(), dk), seed + 9, 0.02f);
                 Tensor b = initialization.normal(context, Shape.of(config.block(), dk), seed + 10, 0.02f)) {
                keyPosition = register("keyPosition", a);
                valuePosition = register("valuePosition", b);
            }
            gate = register("gate", new Linear(context, f, (long) config.heads() * 3, seed + 11, true, initialization));
            output = register("output", new Linear(context, q, f, seed + 12, false, initialization));
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    public Config config() {
        return config;
    }

    @Override
    public Tensor forward(Tensor input) {
        ensureOpen();
        context.requireContext(input);
        Shape shape = input.shape();
        if (shape.rank() != 3 || shape.dimension(2) != config.features() || shape.dimension(1) == 0) {
            throw new IllegalArgumentException("Input must be nonempty [batch,time," + config.features() + "]");
        }
        long batch = shape.dimension(0), time = shape.dimension(1);
        int heads = config.heads(), dk = config.headFeatures();
        try (Tensor q = heads(query, input, heads);
             Tensor compressed = compressionBranch(input, q, time);
             Tensor selected = selectionBranch(input, q, time);
             Tensor windowed = windowBranch(input, q, time);
             Tensor gateLogits = gate.forward(input); Tensor gates = Ops.sigmoid(gateLogits);
             Tensor split = Ops.reshape(gates, Shape.of(batch, time, heads, 3)); Tensor perHead = Ops.permute(split, 0, 2, 1, 3);
             Tensor g0 = Ops.slice(perHead, 3, 0, 1); Tensor g1 = Ops.slice(perHead, 3, 1, 2); Tensor g2 = Ops.slice(perHead, 3, 2, 3);
             Tensor a = Ops.multiply(compressed, g0); Tensor b = Ops.multiply(selected, g1); Tensor c = Ops.multiply(windowed, g2);
             Tensor ab = Ops.add(a, b); Tensor mixed = Ops.add(ab, c);
             Tensor tokenMajor = Ops.permute(mixed, 0, 2, 1, 3); Tensor dense = Ops.contiguous(tokenMajor);
             Tensor merged = Ops.reshape(dense, Shape.of(batch, time, (long) heads * dk))) {
            return output.forward(merged);
        }
    }

    /**
     * The blocks each query's KV group attends to in the selection branch, as block indices per
     * [batch][kvHead][query], computed from the current parameters.
     */
    public int[][][][] selectedBlocks(Tensor input) {
        ensureOpen();
        try (Tensor q = heads(query, input, config.heads()); Tensor keys = compressedKeys(input)) {
            return select(q, keys, input.shape().dimension(1));
        }
    }

    private Tensor compressionBranch(Tensor input, Tensor q, long time) {
        int blocks = Math.toIntExact(time / config.block());
        if (blocks == 0) {
            return context.full(q.shape(), 0f); // no complete block yet: the branch contributes nothing
        }
        try (Tensor keys = compressedKeys(input); Tensor values = compress(valueCompress, compressValues, valuePosition, input);
             Tensor allowed = Masks.compressed(context, Math.toIntExact(time), blocks, config.block())) {
            return Attention.scaledDotProduct(q, keys, values, allowed, false, 0, null);
        }
    }

    private Tensor selectionBranch(Tensor input, Tensor q, long time) {
        int[][][][] chosen;
        if (time / config.block() == 0) {
            chosen = null;
        } else {
            try (Tensor keys = compressedKeys(input)) {
                chosen = select(q, keys, time);
            }
        }
        long batch = input.shape().dimension(0);
        int heads = config.heads(), group = heads / config.kvHeads(), t = Math.toIntExact(time), block = config.block();
        boolean[] allowed = new boolean[Math.toIntExact(batch * heads * time * time)];
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < heads; h++) {
                for (int i = 0; i < t; i++) {
                    int base = ((b * heads + h) * t + i) * t;
                    for (int j : chosen == null ? fixedBlocks(i) : chosen[b][h / group][i]) {
                        for (int s = j * block; s < Math.min((j + 1) * block, i + 1); s++) allowed[base + s] = true;
                    }
                }
            }
        }
        try (Tensor keys = heads(keySelect, input, config.kvHeads()); Tensor values = heads(valueSelect, input, config.kvHeads());
             Tensor mask = context.tensor(allowed, Shape.of(batch, heads, time, time))) {
            return Attention.scaledDotProduct(q, keys, values, mask, false, 0, null);
        }
    }

    private Tensor windowBranch(Tensor input, Tensor q, long time) {
        try (Tensor keys = heads(keyWindow, input, config.kvHeads()); Tensor values = heads(valueWindow, input, config.kvHeads());
             Tensor mask = Masks.slidingWindow(context, Math.toIntExact(time), Math.toIntExact(time), 0, config.window())) {
            return Attention.scaledDotProduct(q, keys, values, mask, false, 0, null);
        }
    }

    /** The first block and the two most recent, always selected. */
    private int[] fixedBlocks(int position) {
        int current = position / config.block();
        return java.util.stream.IntStream.of(0, current - 1, current).filter(j -> j >= 0).distinct().toArray();
    }

    /** Top blocks per [batch][kvHead][query]: the fixed blocks, then complete blocks by group-summed probability. */
    private int[][][][] select(Tensor q, Tensor compressedKeys, long time) {
        Shape qs = q.shape();
        int batch = Math.toIntExact(qs.dimension(0)), heads = config.heads(), groups = config.kvHeads(), group = heads / groups;
        int t = Math.toIntExact(time), dk = config.headFeatures(), blocks = Math.toIntExact(compressedKeys.shape().dimension(2));
        float[] qv = q.toFloatArray(), kv = compressedKeys.toFloatArray();
        double scale = 1 / Math.sqrt(dk);
        int[][][][] chosen = new int[batch][groups][t][];
        for (int b = 0; b < batch; b++) {
            for (int g = 0; g < groups; g++) {
                for (int i = 0; i < t; i++) {
                    int visible = Math.min(blocks, (i + 1) / config.block()); // complete blocks ending at or before i
                    double[] importance = new double[visible];
                    for (int h = g * group; h < (g + 1) * group && visible > 0; h++) {
                        double[] scores = new double[visible];
                        double max = Double.NEGATIVE_INFINITY, total = 0;
                        for (int j = 0; j < visible; j++) {
                            for (int x = 0; x < dk; x++) {
                                scores[j] += (double) qv[((b * heads + h) * t + i) * dk + x] * kv[((b * groups + g) * blocks + j) * dk + x];
                            }
                            scores[j] *= scale;
                            max = Math.max(max, scores[j]);
                        }
                        for (int j = 0; j < visible; j++) total += scores[j] = Math.exp(scores[j] - max);
                        for (int j = 0; j < visible; j++) importance[j] += scores[j] / total;
                    }
                    int[] fixed = fixedBlocks(i);
                    var picked = new java.util.LinkedHashSet<Integer>();
                    for (int j : fixed) picked.add(j);
                    Integer[] order = new Integer[visible];
                    for (int j = 0; j < visible; j++) order[j] = j;
                    java.util.Arrays.sort(order, (x, y) -> importance[y] != importance[x] ? Double.compare(importance[y], importance[x]) : Integer.compare(x, y));
                    for (int j : order) {
                        if (picked.size() >= config.selected()) {
                            break;
                        }
                        picked.add(j);
                    }
                    chosen[b][g][i] = picked.stream().mapToInt(Integer::intValue).toArray();
                }
            }
        }
        return chosen;
    }

    private Tensor compressedKeys(Tensor input) {
        return compress(keyCompress, compressKeys, keyPosition, input);
    }

    /** φ over each complete block: [batch,kvHeads,blocks,headFeatures]. */
    private Tensor compress(Linear projection, Linear phi, Parameter position, Tensor input) {
        long batch = input.shape().dimension(0), time = input.shape().dimension(1);
        int blocks = Math.toIntExact(time / config.block()), dk = config.headFeatures(), kvHeads = config.kvHeads();
        try (Tensor keys = heads(projection, input, kvHeads); Tensor complete = Ops.slice(keys, 2, 0, (long) blocks * config.block());
             Tensor dense = Ops.contiguous(complete);
             Tensor grouped = Ops.reshape(dense, Shape.of(batch, kvHeads, blocks, config.block(), dk));
             Tensor p = position.value(); Tensor positioned = Ops.add(grouped, p);
             Tensor flat = Ops.reshape(positioned, Shape.of(batch, kvHeads, blocks, (long) config.block() * dk))) {
            return phi.forward(flat);
        }
    }

    /** A projection split into heads: [batch,heads,time,headFeatures]. */
    private Tensor heads(Linear projection, Tensor input, int count) {
        Shape shape = input.shape();
        try (Tensor projected = projection.forward(input);
             Tensor split = Ops.reshape(projected, Shape.of(shape.dimension(0), shape.dimension(1), count, config.headFeatures()));
             Tensor headMajor = Ops.permute(split, 0, 2, 1, 3)) {
            return Ops.contiguous(headMajor);
        }
    }
}

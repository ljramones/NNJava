package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Boolean attention masks use true for allowed positions.
 */
public final class Masks {
    private Masks() {
    }

    public static Tensor causal(ExecutionContext context, int queries, int keys, long queryOffset) {
        if (queries < 0 || keys < 0 || queryOffset < 0) {
            throw new IllegalArgumentException("Invalid causal mask dimensions");
        }
        Math.addExact(queryOffset, queries);
        boolean[] values = new boolean[Math.multiplyExact(queries, keys)];
        for (int q = 0; q < queries; q++) {
            for (int k = 0; k < keys; k++) {
                values[q * keys + k] = k <= queryOffset + q;
            }
        }
        return context.tensor(values, Shape.of(queries, keys));
    }

    /**
     * A band around each query's absolute position {@code queryOffset + q}: key {@code k} is allowed when
     * {@code position - before <= k <= position + after}. Returns [queries,keys]. Longformer's symmetric window is
     * {@code band(..., w, w)}; a causal sliding window is {@link #slidingWindow}.
     */
    public static Tensor band(ExecutionContext context, int queries, int keys, long queryOffset, int before, int after) {
        if (before < 0 || after < 0) {
            throw new IllegalArgumentException("Band extents must be nonnegative");
        }
        return build(context, queries, keys, queryOffset, (q, k) -> k >= q - before && k <= q + after);
    }

    /**
     * Causal sliding-window attention (as in Mistral and Longformer's causal form): each query sees itself and the
     * {@code window - 1} keys before it. Returns [queries,keys].
     */
    /**
     * StreamingLLM's pattern (Xiao, Tian, Chen, Han and Lewis, "Efficient Streaming Language Models with Attention
     * Sinks", 2024): each query sees the first {@code sinks} keys and its {@code window} most recent keys, itself
     * included, and nothing after it. Shape [1,1,queries,keys].
     */
    public static Tensor streaming(ExecutionContext context, int queries, int keys, long queryOffset, int sinks, int window) {
        if (sinks < 0 || window <= 0) {
            throw new IllegalArgumentException("Streaming attention needs sinks >= 0 and a positive window");
        }
        return build(context, queries, keys, queryOffset, (query, key) -> key <= query && (key < sinks || query - key < window));
    }

    /**
     * Visibility of compressed blocks: block j, covering keys {@code [j·block, (j+1)·block)}, is visible to query
     * position i once complete, {@code (j+1)·block − 1 <= i}. Shape [1,1,queries,blocks].
     */
    public static Tensor compressed(ExecutionContext context, int queries, int blocks, int block) {
        if (block <= 0) {
            throw new IllegalArgumentException("Block length must be positive");
        }
        return build(context, queries, blocks, 0, (query, key) -> (long) (key + 1) * block - 1 <= query);
    }

    public static Tensor slidingWindow(ExecutionContext context, int queries, int keys, long queryOffset, int window) {
        if (window <= 0) {
            throw new IllegalArgumentException("Sliding window must be positive");
        }
        return band(context, queries, keys, queryOffset, window - 1, 0);
    }

    /** The factorized patterns of the Sparse Transformer (Child, Gray, Radford and Sutskever, 2019, section 4.2). */
    public enum SparsePattern {
        /** A(1): the previous {@code stride} positions; A(2): every {@code stride}-th earlier position. */
        STRIDED,
        /** A(1): positions in the same block of {@code stride}; A(2): the last {@code summary} positions of each block. */
        FIXED
    }

    /**
     * A causal Sparse Transformer mask. {@code component} 1 or 2 selects A(1) or A(2), for heads or layers that
     * alternate between them; 0 gives their union, the paper's merged head. Returns [queries,keys].
     */
    public static Tensor sparseTransformer(ExecutionContext context, int queries, int keys, long queryOffset,
                                           SparsePattern pattern, int stride, int summary, int component) {
        if (pattern == null || stride <= 0 || component < 0 || component > 2
                || pattern == SparsePattern.FIXED && (summary <= 0 || summary > stride)) {
            throw new IllegalArgumentException("Invalid sparse attention pattern");
        }
        return build(context, queries, keys, queryOffset, (q, k) -> {
            if (k > q) {
                return false;
            }
            boolean first = pattern == SparsePattern.STRIDED ? q - k < stride : q / stride == k / stride;
            boolean second = pattern == SparsePattern.STRIDED ? (q - k) % stride == 0 : k % stride >= stride - summary;
            return component == 1 ? first : component == 2 ? second : first || second;
        });
    }

    /**
     * Longformer attention (Beltagy, Peters and Cohan, 2020): a band of {@code before} and {@code after} keys around
     * each query, plus symmetric global attention. A query at a global position sees every key, and every query sees
     * the keys at global positions. Positions are absolute. Combine with {@link #causal} for a decoder. Returns
     * [queries,keys].
     */
    public static Tensor longformer(ExecutionContext context, int queries, int keys, long queryOffset, int before,
                                    int after, int[] globalPositions) {
        if (before < 0 || after < 0 || globalPositions == null) {
            throw new IllegalArgumentException("Invalid Longformer mask");
        }
        var global = new java.util.BitSet();
        for (int position : globalPositions) {
            if (position < 0) {
                throw new IllegalArgumentException("Global positions must be nonnegative");
            }
            global.set(position);
        }
        return build(context, queries, keys, queryOffset,
                (q, k) -> k >= q - before && k <= q + after || q <= Integer.MAX_VALUE && global.get((int) q) || global.get(k));
    }

    /**
     * BigBird block-sparse attention (Zaheer et al., 2020), the ITC form. Keys and queries are grouped into blocks of
     * {@code block} positions. Each query block sees {@code windowBlocks} neighbouring blocks centred on itself (an odd
     * count), the first {@code globalBlocks} blocks, and {@code randomBlocks} further blocks drawn without replacement
     * from the rest. The global blocks also see everything. The random choice depends only on {@code seed} and the
     * query block, so masks are reproducible and agree across calls. Returns [queries,keys]; combine with
     * {@link #causal} for a decoder.
     */
    public static Tensor bigBird(ExecutionContext context, int queries, int keys, long queryOffset, int block,
                                 int windowBlocks, int globalBlocks, int randomBlocks, long seed) {
        if (block <= 0 || windowBlocks <= 0 || windowBlocks % 2 == 0 || globalBlocks < 0 || randomBlocks < 0) {
            throw new IllegalArgumentException("Invalid BigBird mask");
        }
        int keyBlocks = Math.max(1, (keys + block - 1) / block);
        var chosen = new java.util.HashMap<Long, java.util.BitSet>();
        return build(context, queries, keys, queryOffset, (q, k) -> {
            long queryBlock = q / block;
            int keyBlock = k / block;
            if (queryBlock < globalBlocks || keyBlock < globalBlocks || Math.abs(queryBlock - keyBlock) <= windowBlocks / 2) {
                return true;
            }
            return chosen.computeIfAbsent(queryBlock, b -> randomBlocks(b, keyBlocks, windowBlocks, globalBlocks,
                    randomBlocks, seed)).get(keyBlock);
        });
    }

    private static java.util.BitSet randomBlocks(long queryBlock, int keyBlocks, int windowBlocks, int globalBlocks,
                                                 int count, long seed) {
        var candidates = new java.util.ArrayList<Integer>();
        for (int b = globalBlocks; b < keyBlocks; b++) {
            if (Math.abs(queryBlock - b) > windowBlocks / 2) {
                candidates.add(b);
            }
        }
        var random = new java.util.SplittableRandom(seed ^ (queryBlock * 0x9E3779B97F4A7C15L));
        var result = new java.util.BitSet();
        for (int i = 0; i < count && !candidates.isEmpty(); i++) {
            result.set(candidates.remove(random.nextInt(candidates.size())));
        }
        return result;
    }

    /**
     * Reformer LSH attention buckets (Kitaev, Kaiser and Levskaya, 2020, section 2). {@code vectors} are the shared
     * query/key vectors, [batch,heads,time,features]. Each round draws a random rotation R [features, buckets/2] from
     * {@code seed}, per round and head, and hashes {@code h(x) = argmax([xR; -xR])}. A query sees the keys that share
     * its bucket in any round; with {@code causal}, only keys at or before it. A position sees itself only when it has
     * no other allowed key, as in the paper. Returns BOOL [batch,heads,time,time].
     *
     * <p>This is exact same-bucket attention; the paper's sorting into fixed-size chunks, which approximates it, is not
     * applied. Hashing is not differentiable and needs FP32 vectors.
     */
    public static Tensor lsh(Tensor vectors, int buckets, int rounds, long seed, boolean causal) {
        Shape shape = vectors.shape();
        if (shape.rank() != 4 || buckets < 2 || buckets % 2 != 0 || rounds <= 0 || vectors.dtype() != DType.FP32) {
            throw new IllegalArgumentException("LSH needs FP32 [batch,heads,time,features], an even bucket count and rounds");
        }
        int batch = Math.toIntExact(shape.dimension(0)), heads = Math.toIntExact(shape.dimension(1));
        int time = Math.toIntExact(shape.dimension(2)), features = Math.toIntExact(shape.dimension(3));
        float[] data = vectors.toFloatArray();
        int half = buckets / 2;
        int[][] hashes = new int[rounds][Math.multiplyExact(Math.multiplyExact(batch, heads), time)];
        for (int round = 0; round < rounds; round++) {
            for (int head = 0; head < heads; head++) {
                var random = new java.util.SplittableRandom(seed ^ (0x9E3779B97F4A7C15L * (round * 65_537L + head + 1)));
                double[] rotation = new double[features * half];
                for (int i = 0; i < rotation.length; i++) {
                    rotation[i] = random.nextGaussian();
                }
                for (int b = 0; b < batch; b++) {
                    for (int position = 0; position < time; position++) {
                        int row = (b * heads + head) * time + position;
                        int best = 0;
                        double bestValue = Double.NEGATIVE_INFINITY;
                        for (int j = 0; j < half; j++) {
                            double projected = 0;
                            for (int f = 0; f < features; f++) {
                                projected += data[row * features + f] * rotation[f * half + j];
                            }
                            if (projected > bestValue) {
                                bestValue = projected;
                                best = j;
                            }
                            if (-projected > bestValue) {
                                bestValue = -projected;
                                best = j + half;
                            }
                        }
                        hashes[round][row] = best;
                    }
                }
            }
        }
        boolean[] values = new boolean[Math.multiplyExact(Math.multiplyExact(batch, heads), Math.multiplyExact(time, time))];
        for (int row = 0; row < batch * heads; row++) {
            for (int q = 0; q < time; q++) {
                boolean any = false;
                for (int k = 0; k < time; k++) {
                    if (k == q || causal && k > q) {
                        continue;
                    }
                    for (int round = 0; round < rounds && !values[(row * time + q) * time + k]; round++) {
                        values[(row * time + q) * time + k] = hashes[round][row * time + q] == hashes[round][row * time + k];
                    }
                    any |= values[(row * time + q) * time + k];
                }
                values[(row * time + q) * time + q] = !any;
            }
        }
        return vectors.context().tensor(values, Shape.of(batch, heads, time, time));
    }

    /**
     * Each query's {@code k} highest-scoring keys, ties going to the earlier key: the token selection of DeepSeek
     * Sparse Attention, applied to {@link LightningIndexer} scores. {@code scores} are [batch,queries,keys]; the result
     * is BOOL [batch,1,queries,keys], broadcasting over heads. With {@code causal}, keys after the query's absolute
     * position {@code queryOffset + q} are never chosen, so a query with at most {@code k} earlier keys sees them all.
     */
    public static Tensor topK(Tensor scores, int k, boolean causal, long queryOffset) {
        Shape shape = scores.shape();
        if (shape.rank() != 3 || k <= 0 || queryOffset < 0) {
            throw new IllegalArgumentException("Top-k selection needs [batch,queries,keys] scores and positive k");
        }
        int batch = Math.toIntExact(shape.dimension(0)), queries = Math.toIntExact(shape.dimension(1));
        int keys = Math.toIntExact(shape.dimension(2));
        float[] data = scores.toFloatArray();
        boolean[] values = new boolean[data.length];
        Integer[] order = new Integer[keys];
        for (int row = 0; row < batch * queries; row++) {
            int base = row * keys;
            long limit = causal ? Math.min(keys - 1L, queryOffset + row % queries) : keys - 1L;
            int candidates = (int) (limit + 1);
            for (int i = 0; i < candidates; i++) {
                order[i] = i;
            }
            java.util.Arrays.sort(order, 0, candidates, (a, b) -> {
                int byScore = Float.compare(data[base + b], data[base + a]);
                return byScore != 0 ? byScore : Integer.compare(a, b);
            });
            for (int i = 0; i < Math.min(k, candidates); i++) {
                values[base + order[i]] = true;
            }
        }
        return scores.context().tensor(values, Shape.of(batch, 1, queries, keys));
    }

    private interface Rule {
        boolean allowed(long queryPosition, int key);
    }

    private static Tensor build(ExecutionContext context, int queries, int keys, long queryOffset, Rule rule) {
        if (queries < 0 || keys < 0 || queryOffset < 0) {
            throw new IllegalArgumentException("Invalid mask dimensions");
        }
        Math.addExact(queryOffset, queries);
        boolean[] values = new boolean[Math.multiplyExact(queries, keys)];
        for (int q = 0; q < queries; q++) {
            for (int k = 0; k < keys; k++) {
                values[q * keys + k] = rule.allowed(queryOffset + q, k);
            }
        }
        return context.tensor(values, Shape.of(queries, keys));
    }

    /**
     * lengths[B] produces [B,1,1,keys] for broadcasting over heads and queries.
     */
    public static Tensor padding(Tensor lengths, int keys) {
        if (lengths.dtype() != DType.INT32 || lengths.shape().rank() != 1 || keys < 0) {
            throw new IllegalArgumentException("Padding lengths must be an integer vector");
        }
        int[] rows = lengths.toIntArray();
        boolean[] values = new boolean[Math.multiplyExact(rows.length, keys)];
        for (int b = 0; b < rows.length; b++) {
            if (rows[b] < 0 || rows[b] > keys) {
                throw new IllegalArgumentException("Padding length outside key capacity");
            }
            for (int k = 0; k < keys; k++) {
                values[b * keys + k] = k < rows[b];
            }
        }
        return lengths.context().tensor(values, Shape.of(rows.length, 1, 1, keys));
    }
}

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

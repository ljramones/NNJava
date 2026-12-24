package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

import java.util.List;

/**
 * Exact attention computed block by block with an online softmax, so no full score matrix is formed.
 *
 * <ul>
 * <li>{@link #flash}: FlashAttention's tiling (Dao et al. 2022), in FlashAttention-2's arrangement (Dao 2023): query
 * blocks outside, key blocks inside, a running maximum and sum per query row, the division by the sum deferred to the
 * end, and causal key blocks entirely in a query block's future skipped.</li>
 * <li>{@link #ring}: ring attention (Liu, Zaharia and Abbeel 2023), emulated: the sequence is sharded across devices,
 * each device keeps its query shard and passes its key-value shard around the ring, merging each arriving shard with
 * the same online softmax. Device i at step s holds shard (i − s) mod P.</li>
 * </ul>
 *
 * <p>Both are CPU references built from differentiable operations, so they train, and give the same result as
 * {@link Attention#scaledDotProduct} up to rounding; they show the algorithms and fix their numerics for GPU kernels,
 * not their memory savings. FlashAttention-3's Hopper-specific asynchrony and FP8 paths have no CPU counterpart.
 * Queries, keys and values are [batch,heads,time,features] with equal head counts; causal attention needs as many
 * queries as keys.
 */
public final class TiledAttention {
    private TiledAttention() {
    }

    public static Tensor flash(Tensor query, Tensor key, Tensor value, boolean causal, int queryBlock, int keyBlock) {
        check(query, key, value, causal);
        if (queryBlock <= 0 || keyBlock <= 0) {
            throw new IllegalArgumentException("Block sizes must be positive");
        }
        long queries = query.shape().dimension(2), keys = key.shape().dimension(2);
        int blocks = Math.toIntExact((queries + queryBlock - 1) / queryBlock);
        Tensor[] outputs = new Tensor[blocks];
        try {
            for (int b = 0; b < blocks; b++) {
                long start = (long) b * queryBlock, end = Math.min(queries, start + queryBlock);
                try (Tensor q = Ops.slice(query, 2, start, end); var state = new OnlineSoftmax(q)) {
                    for (long keyStart = 0; keyStart < keys; keyStart += keyBlock) {
                        if (causal && keyStart > end - 1) {
                            break; // every later key block is in this query block's future
                        }
                        long keyEnd = Math.min(keys, keyStart + keyBlock);
                        try (Tensor k = Ops.slice(key, 2, keyStart, keyEnd); Tensor v = Ops.slice(value, 2, keyStart, keyEnd);
                             Tensor allowed = causal && keyEnd - 1 > start ? causalTile(query, start, end, keyStart, keyEnd) : null) {
                            state.merge(k, v, allowed);
                        }
                    }
                    outputs[b] = state.result();
                }
            }
            return outputs.length == 1 ? outputs[0].retain() : Ops.concat(2, outputs);
        } finally {
            for (Tensor output : outputs) {
                if (output != null) {
                    output.close();
                }
            }
        }
    }

    /** Emulated ring attention over P devices' shards, all [batch,heads,shardTime,features]; returns each device's output. */
    public static Tensor[] ring(List<Tensor> queries, List<Tensor> keys, List<Tensor> values, boolean causal) {
        int devices = queries.size();
        if (devices == 0 || keys.size() != devices || values.size() != devices) {
            throw new IllegalArgumentException("Ring attention needs one query, key and value shard per device");
        }
        long shard = queries.get(0).shape().dimension(2);
        for (int i = 0; i < devices; i++) {
            check(queries.get(i), keys.get(i), values.get(i), causal);
            if (queries.get(i).shape().dimension(2) != shard) {
                throw new IllegalArgumentException("Ring shards must be equal in length");
            }
        }
        OnlineSoftmax[] states = new OnlineSoftmax[devices];
        Tensor[] outputs = new Tensor[devices];
        try {
            for (int i = 0; i < devices; i++) states[i] = new OnlineSoftmax(queries.get(i));
            for (int step = 0; step < devices; step++) {
                for (int i = 0; i < devices; i++) {
                    int source = Math.floorMod(i - step, devices); // the shard device i holds at this step
                    if (causal && source > i) {
                        continue; // a later shard: wholly in the future, received but not used
                    }
                    try (Tensor allowed = causal && source == i ? Masks.causal(queries.get(i).context(), Math.toIntExact(shard), Math.toIntExact(shard), 0) : null) {
                        states[i].merge(keys.get(source), values.get(source), allowed);
                    }
                }
            }
            for (int i = 0; i < devices; i++) outputs[i] = states[i].result();
            Tensor[] result = outputs.clone();
            java.util.Arrays.fill(outputs, null);
            return result;
        } finally {
            for (OnlineSoftmax state : states) {
                if (state != null) {
                    state.close();
                }
            }
            for (Tensor output : outputs) {
                if (output != null) {
                    output.close();
                }
            }
        }
    }

    /** Key {@code keyStart + c} is visible to query {@code start + r} when it is not later; [1,1,rows,columns]. */
    private static Tensor causalTile(Tensor query, long start, long end, long keyStart, long keyEnd) {
        int rows = Math.toIntExact(end - start), columns = Math.toIntExact(keyEnd - keyStart);
        boolean[] values = new boolean[Math.multiplyExact(rows, columns)];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < columns; c++) values[r * columns + c] = keyStart + c <= start + r;
        }
        return query.context().tensor(values, Shape.of(1, 1, rows, columns));
    }

    private static void check(Tensor query, Tensor key, Tensor value, boolean causal) {
        var context = query.context();
        context.requireContext(key);
        context.requireContext(value);
        Shape q = query.shape(), k = key.shape(), v = value.shape();
        if (q.rank() != 4 || k.rank() != 4 || v.rank() != 4 || q.dimension(0) != k.dimension(0) || q.dimension(1) != k.dimension(1)
                || k.dimension(1) != v.dimension(1) || q.dimension(3) != k.dimension(3) || k.dimension(2) != v.dimension(2)
                || causal && q.dimension(2) != k.dimension(2)) {
            throw new IllegalArgumentException("Invalid tiled attention dimensions");
        }
    }

    /**
     * Running row maximum m, sum l and unnormalized output for one query block: each key block's scores s update
     * {@code m' = max(m, max s)}, {@code l' = e^{m−m'} l + Σ e^{s−m'}}, {@code o' = e^{m−m'} o + e^{s−m'} v}; the result
     * is {@code o / l}, zero for a row that saw no key.
     */
    private static final class OnlineSoftmax implements AutoCloseable {
        private final Tensor query;
        private final float scale;
        private Tensor maximum, sum, accumulator;

        OnlineSoftmax(Tensor query) {
            this.query = query.retain();
            scale = (float) (1 / Math.sqrt(query.shape().dimension(3)));
        }

        void merge(Tensor key, Tensor value, Tensor allowed) {
            var context = query.context();
            try (Tensor kT = Ops.transpose(key); Tensor product = Ops.matmul(query, kT); Tensor raw = Ops.scale(product, scale);
                 Tensor excluded = context.full(Shape.of(), Float.NEGATIVE_INFINITY);
                 Tensor scores = allowed == null ? raw.retain() : Ops.where(allowed, raw, excluded);
                 Tensor blockMax = Ops.max(scores, 3, true);
                 Tensor larger = maximum == null ? blockMax.retain() : larger(maximum, blockMax);
                 Tensor empty = Ops.equal(larger, excluded); Tensor zero = context.full(Shape.of(), 0f);
                 Tensor shift = Ops.where(empty, zero, larger); // a row with no key yet keeps exp() finite
                 Tensor centred = Ops.subtract(scores, shift); Tensor p = Ops.exp(centred);
                 Tensor rowSum = Ops.sum(p, 3, true); Tensor mixed = Ops.matmul(p, value)) {
                Tensor nextSum, nextAccumulator;
                if (maximum == null) {
                    nextSum = rowSum.retain();
                    nextAccumulator = mixed.retain();
                } else {
                    try (Tensor drop = Ops.subtract(maximum, shift); Tensor rescale = Ops.exp(drop);
                         Tensor keptSum = Ops.multiply(sum, rescale); Tensor keptAccumulator = Ops.multiply(accumulator, rescale)) {
                        nextSum = Ops.add(keptSum, rowSum);
                        try {
                            nextAccumulator = Ops.add(keptAccumulator, mixed);
                        } catch (RuntimeException | Error error) {
                            nextSum.close();
                            throw error;
                        }
                    }
                }
                releaseState();
                maximum = larger.retain();
                sum = nextSum;
                accumulator = nextAccumulator;
            }
        }

        private static Tensor larger(Tensor a, Tensor b) {
            try (Tensor greater = Ops.greater(a, b)) {
                return Ops.where(greater, a, b);
            }
        }

        Tensor result() {
            if (accumulator == null) {
                throw new IllegalStateException("No key block was merged");
            }
            var context = query.context();
            try (Tensor zero = context.full(Shape.of(), 0f); Tensor one = context.full(Shape.of(), 1f);
                 Tensor seen = Ops.greater(sum, zero); Tensor divisor = Ops.where(seen, sum, one)) {
                return Ops.divide(accumulator, divisor);
            }
        }

        private void releaseState() {
            try (Tensor a = maximum; Tensor b = sum; Tensor c = accumulator) {
                maximum = null;
                sum = null;
                accumulator = null;
            }
        }

        @Override
        public void close() {
            releaseState();
            query.close();
        }
    }
}

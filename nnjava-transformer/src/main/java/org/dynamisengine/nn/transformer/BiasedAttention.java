package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Scaled dot-product attention with an additive score bias and optional attention-sink logits:
 * {@code softmax([q kᵀ/√d + bias, s_h]) [v; 0]}, so each head's sink logit {@code s_h} takes probability mass without
 * contributing a value (the learned per-head sinks of OpenAI's gpt-oss, 2025, generalizing the "off-by-one" softmax).
 * Queries, keys and values are [batch,heads,time,features] with equal head counts. The bias broadcasts to the scores
 * [batch,heads,queries,keys]: {@link #alibi} builds ALiBi's (Press, Smith and Lewis, "Train Short, Test Long", 2022).
 * StreamingLLM's sink-plus-window cache pattern (Xiao et al. 2024) is {@link Masks#streaming}.
 */
public final class BiasedAttention {
    private BiasedAttention() {
    }

    /**
     * @param bias    additive scores broadcasting to [batch,heads,queries,keys], or null
     * @param allowed BOOL mask broadcasting to the scores, true where allowed, or null
     * @param sinks   one logit per head, [heads], or null for the ordinary softmax
     */
    public static Tensor attend(Tensor query, Tensor key, Tensor value, Tensor bias, Tensor allowed, Tensor sinks) {
        var context = query.context();
        context.requireContext(key);
        context.requireContext(value);
        Shape q = query.shape(), k = key.shape(), v = value.shape();
        if (q.rank() != 4 || k.rank() != 4 || v.rank() != 4 || q.dimension(0) != k.dimension(0) || q.dimension(1) != k.dimension(1)
                || k.dimension(1) != v.dimension(1) || q.dimension(3) != k.dimension(3) || k.dimension(2) != v.dimension(2)) {
            throw new IllegalArgumentException("Invalid biased attention dimensions");
        }
        long heads = q.dimension(1);
        if (sinks != null && (sinks.shape().rank() != 1 || sinks.shape().dimension(0) != heads)) {
            throw new IllegalArgumentException("Sinks need one logit per head");
        }
        Shape scoreShape = Shape.of(q.dimension(0), heads, q.dimension(2), k.dimension(2));
        try (Tensor kT = Ops.transpose(key); Tensor product = Ops.matmul(query, kT);
             Tensor scaled = Ops.scale(product, (float) (1 / Math.sqrt(q.dimension(3))));
             Tensor scores = bias == null ? scaled.retain() : Ops.add(scaled, requireBroadcast(bias, scoreShape))) {
            if (sinks == null) {
                try (Tensor weights = AttentionWeights.softmax(scores, allowed)) {
                    return Ops.matmul(weights, value);
                }
            }
            Shape sinkShape = Shape.of(q.dimension(0), heads, q.dimension(2), 1);
            try (Tensor excluded = context.full(Shape.of(), Float.NEGATIVE_INFINITY);
                 Tensor masked = allowed == null ? scores.retain() : Ops.where(requireMask(allowed, scoreShape), scores, excluded);
                 Tensor perHead = Ops.reshape(sinks, Shape.of(1, heads, 1, 1)); Tensor spread = Ops.broadcastTo(perHead, sinkShape);
                 Tensor column = Ops.contiguous(spread); Tensor extended = Ops.concat(3, masked, column);
                 Tensor weights = Ops.softmax(extended, -1); Tensor kept = Ops.slice(weights, 3, 0, k.dimension(2))) {
                return Ops.matmul(kept, value);
            }
        }
    }

    private static Tensor requireBroadcast(Tensor bias, Shape scores) {
        if (bias.dtype() != DType.FP32 || !Shape.broadcast(bias.shape(), scores).equals(scores)) {
            throw new IllegalArgumentException("Attention bias must be FP32 and broadcast to the scores");
        }
        return bias;
    }

    private static Tensor requireMask(Tensor allowed, Shape scores) {
        if (allowed.dtype() != DType.BOOL || !Shape.broadcast(allowed.shape(), scores).equals(scores)) {
            throw new IllegalArgumentException("Attention mask must broadcast to scores");
        }
        return allowed;
    }

    /**
     * ALiBi's head slopes: the geometric sequence {@code 2^(−8i/n)}, i = 1..n, for n heads when n is a power of two;
     * otherwise the slopes of the nearest lower power of two followed by every other slope of twice that, as in the
     * authors' code.
     */
    public static double[] alibiSlopes(int heads) {
        if (heads <= 0) {
            throw new IllegalArgumentException("ALiBi needs heads");
        }
        int power = Integer.highestOneBit(heads);
        double[] slopes = new double[heads];
        for (int i = 0; i < power; i++) slopes[i] = Math.pow(2, -8.0 * (i + 1) / power);
        for (int i = 0; i < heads - power; i++) slopes[power + i] = Math.pow(2, -8.0 * (2 * i + 1) / (2 * power));
        return slopes;
    }

    /**
     * ALiBi's bias {@code −m_h (i − j)} for query position {@code i = queryOffset + row} and key j, [1,heads,queries,keys].
     * Keys after the query get a positive bias; pair it with a causal mask, as ALiBi does.
     */
    public static Tensor alibi(ExecutionContext context, int heads, int queries, int keys, long queryOffset) {
        if (queries <= 0 || keys <= 0 || queryOffset < 0) {
            throw new IllegalArgumentException("Invalid ALiBi dimensions");
        }
        double[] slopes = alibiSlopes(heads);
        float[] values = new float[Math.multiplyExact(Math.multiplyExact(heads, queries), keys)];
        for (int h = 0; h < heads; h++) {
            for (int i = 0; i < queries; i++) {
                for (int j = 0; j < keys; j++) values[(h * queries + i) * keys + j] = (float) (-slopes[h] * (queryOffset + i - j));
            }
        }
        return context.tensor(values, Shape.of(1, heads, queries, keys));
    }
}

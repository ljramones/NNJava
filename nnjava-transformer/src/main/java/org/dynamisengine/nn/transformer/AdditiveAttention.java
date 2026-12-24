package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Additive attention (Bahdanau, Cho and Bengio, 2014): {@code score(q, k) = vᵀ tanh(W_q q + W_k k)}, a softmax over
 * the keys, then the weighted sum of the values.
 *
 * <p>Queries are [batch,queries,queryFeatures], keys [batch,keys,keyFeatures] and values [batch,keys,valueFeatures].
 * Masks are BOOL, true where allowed, and broadcast to [batch,queries,keys]. Scores take memory proportional to
 * batch × queries × keys × hidden.
 */
public final class AdditiveAttention extends AbstractModule {
    private final int queryFeatures, keyFeatures, hidden;
    private final Linear queryProjection, keyProjection, score;

    public AdditiveAttention(ExecutionContext context, int queryFeatures, int keyFeatures, int hidden, long seed) {
        this(context, queryFeatures, keyFeatures, hidden, seed, ParameterInitialization.DEFAULT);
    }

    public AdditiveAttention(ExecutionContext context, int queryFeatures, int keyFeatures, int hidden, long seed,
                             ParameterInitialization initialization) {
        super(context);
        if (queryFeatures <= 0 || keyFeatures <= 0 || hidden <= 0) {
            throw new IllegalArgumentException("Invalid additive attention dimensions");
        }
        this.queryFeatures = queryFeatures;
        this.keyFeatures = keyFeatures;
        this.hidden = hidden;
        try {
            queryProjection = register("query", new Linear(context, queryFeatures, hidden, seed, false, initialization));
            keyProjection = register("key", new Linear(context, keyFeatures, hidden, seed + 1, false, initialization));
            score = register("score", new Linear(context, hidden, 1, seed + 2, false, initialization));
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    /** The attention weights, [batch,queries,keys]. */
    public Tensor weights(Tensor query, Tensor keys, Tensor allowed) {
        ensureOpen();
        context.requireContext(query);
        context.requireContext(keys);
        AttentionWeights.requireSequence(query, queryFeatures, "Additive attention queries");
        AttentionWeights.requireSequence(keys, keyFeatures, "Additive attention keys");
        long batch = query.shape().dimension(0), queries = query.shape().dimension(1), keyCount = keys.shape().dimension(1);
        if (keys.shape().dimension(0) != batch) {
            throw new IllegalArgumentException("Queries and keys must share the batch size");
        }
        try (Tensor projectedQuery = queryProjection.forward(query);
             Tensor projectedKey = keyProjection.forward(keys);
             Tensor rowQuery = Ops.reshape(projectedQuery, Shape.of(batch, queries, 1, hidden));
             Tensor rowKey = Ops.reshape(projectedKey, Shape.of(batch, 1, keyCount, hidden));
             Tensor combined = Ops.add(rowQuery, rowKey);
             Tensor activated = Ops.tanh(combined);
             Tensor flat = Ops.reshape(activated, Shape.of(batch, queries * keyCount, hidden));
             Tensor raw = score.forward(flat);
             Tensor scores = Ops.reshape(raw, Shape.of(batch, queries, keyCount))) {
            return AttentionWeights.softmax(scores, allowed);
        }
    }

    /** The attended values, [batch,queries,valueFeatures]. */
    public Tensor forward(Tensor query, Tensor keys, Tensor values, Tensor allowed) {
        context.requireContext(values);
        if (values.shape().rank() != 3 || values.shape().dimension(0) != keys.shape().dimension(0)
                || values.shape().dimension(1) != keys.shape().dimension(1)) {
            throw new IllegalArgumentException("Values must be [batch,keys,valueFeatures] matching the keys");
        }
        try (Tensor weights = weights(query, keys, allowed)) {
            return Ops.matmul(weights, values);
        }
    }

    @Override
    protected java.util.Map<String, String> localConfiguration() {
        return java.util.Map.of("queryFeatures", Integer.toString(queryFeatures), "keyFeatures",
                Integer.toString(keyFeatures), "hidden", Integer.toString(hidden));
    }
}

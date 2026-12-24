package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Multiplicative attention (Luong, Pham and Manning, 2015). {@link Score#DOT} scores {@code qᵀk};
 * {@link Score#GENERAL} scores {@code qᵀ W k} with a learned W. With {@code scaled} the scores are divided by
 * {@code √queryFeatures}, which with DOT is single-head scaled dot-product attention. Luong's "concat" score is
 * {@link AdditiveAttention}; the attentional hidden state {@code tanh(W_c[c; h])} belongs to the decoder and is left to
 * the caller.
 *
 * <p>Queries are [batch,queries,queryFeatures], keys [batch,keys,keyFeatures] and values [batch,keys,valueFeatures].
 * Masks are BOOL, true where allowed, and broadcast to [batch,queries,keys].
 */
public final class MultiplicativeAttention extends AbstractModule {
    public enum Score { DOT, GENERAL }

    private final Score kind;
    private final int queryFeatures, keyFeatures;
    private final boolean scaled;
    private final Linear general;

    public MultiplicativeAttention(ExecutionContext context, Score kind, int queryFeatures, int keyFeatures,
                                   boolean scaled, long seed) {
        this(context, kind, queryFeatures, keyFeatures, scaled, seed, ParameterInitialization.DEFAULT);
    }

    public MultiplicativeAttention(ExecutionContext context, Score kind, int queryFeatures, int keyFeatures,
                                   boolean scaled, long seed, ParameterInitialization initialization) {
        super(context);
        if (kind == null || queryFeatures <= 0 || keyFeatures <= 0 || kind == Score.DOT && queryFeatures != keyFeatures) {
            throw new IllegalArgumentException("Invalid multiplicative attention configuration");
        }
        this.kind = kind;
        this.queryFeatures = queryFeatures;
        this.keyFeatures = keyFeatures;
        this.scaled = scaled;
        try {
            general = kind == Score.GENERAL
                    ? register("general", new Linear(context, keyFeatures, queryFeatures, seed, false, initialization)) : null;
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
        AttentionWeights.requireSequence(query, queryFeatures, "Multiplicative attention queries");
        AttentionWeights.requireSequence(keys, keyFeatures, "Multiplicative attention keys");
        if (keys.shape().dimension(0) != query.shape().dimension(0)) {
            throw new IllegalArgumentException("Queries and keys must share the batch size");
        }
        try (Tensor projected = general == null ? keys.retain() : general.forward(keys);
             Tensor transposed = Ops.transpose(projected);
             Tensor product = Ops.matmul(query, transposed);
             Tensor scores = scaled ? Ops.scale(product, (float) (1 / Math.sqrt(queryFeatures))) : product.retain()) {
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
        return java.util.Map.of("score", kind.name(), "queryFeatures", Integer.toString(queryFeatures),
                "keyFeatures", Integer.toString(keyFeatures), "scaled", Boolean.toString(scaled));
    }
}

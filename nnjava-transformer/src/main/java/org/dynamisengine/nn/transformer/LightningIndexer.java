package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * The lightning indexer of DeepSeek Sparse Attention (DeepSeek-AI, "DeepSeek-V3.2-Exp", 2025):
 * {@code I(t,s) = Σ_j w(t,j) · ReLU(q(t,j) · k(s))} over {@code heads} indexer heads of {@code dimension} features.
 * The query parts {@code q(t,j)} and weights {@code w(t,j)} come from the query token, the single key {@code k(s)} from
 * the key token. {@link Masks#topK} turns the scores into each query's selected keys for the main attention.
 *
 * <p>Scores are differentiable. DeepSeek trains the indexer towards the main attention's distribution (a KL term)
 * while the selection itself passes no gradient; that loss is left to the caller. Queries are [batch,queries,features],
 * keys [batch,keys,features]; scores are [batch,queries,keys].
 */
public final class LightningIndexer extends AbstractModule {
    private final int features, heads, dimension;
    private final Linear query, key, weight;

    public LightningIndexer(ExecutionContext context, int features, int heads, int dimension, long seed) {
        this(context, features, heads, dimension, seed, ParameterInitialization.DEFAULT);
    }

    public LightningIndexer(ExecutionContext context, int features, int heads, int dimension, long seed,
                            ParameterInitialization initialization) {
        super(context);
        if (features <= 0 || heads <= 0 || dimension <= 0) {
            throw new IllegalArgumentException("Invalid indexer dimensions");
        }
        this.features = features;
        this.heads = heads;
        this.dimension = dimension;
        try {
            query = register("query", new Linear(context, features, (long) heads * dimension, seed, false, initialization));
            key = register("key", new Linear(context, features, dimension, seed + 1, false, initialization));
            weight = register("weight", new Linear(context, features, heads, seed + 2, false, initialization));
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    public Tensor scores(Tensor queries, Tensor keys) {
        ensureOpen();
        context.requireContext(queries);
        context.requireContext(keys);
        AttentionWeights.requireSequence(queries, features, "Indexer queries");
        AttentionWeights.requireSequence(keys, features, "Indexer keys");
        long batch = queries.shape().dimension(0), time = queries.shape().dimension(1), keyCount = keys.shape().dimension(1);
        if (keys.shape().dimension(0) != batch) {
            throw new IllegalArgumentException("Queries and keys must share the batch size");
        }
        try (Tensor q = query.forward(queries);
             Tensor qShaped = Ops.reshape(q, Shape.of(batch, time, heads, dimension));
             Tensor qHeads = Ops.permute(qShaped, 0, 2, 1, 3);
             Tensor k = key.forward(keys);
             Tensor kShaped = Ops.reshape(k, Shape.of(batch, 1, keyCount, dimension));
             Tensor kHeads = Ops.broadcastTo(kShaped, Shape.of(batch, heads, keyCount, dimension));
             Tensor kDense = Ops.contiguous(kHeads);
             Tensor kTransposed = Ops.transpose(kDense);
             Tensor dots = Ops.matmul(qHeads, kTransposed);
             Tensor active = Ops.relu(dots);
             Tensor w = weight.forward(queries);
             Tensor wShaped = Ops.reshape(w, Shape.of(batch, time, heads, 1));
             Tensor wHeads = Ops.permute(wShaped, 0, 2, 1, 3);
             Tensor weighted = Ops.multiply(active, wHeads)) {
            return Ops.sum(weighted, 1, false);
        }
    }

    @Override
    protected java.util.Map<String, String> localConfiguration() {
        return java.util.Map.of("features", Integer.toString(features), "heads", Integer.toString(heads),
                "dimension", Integer.toString(dimension));
    }
}

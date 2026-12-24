package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.Parameter;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * The attention of hierarchical attention networks (Yang et al., "Hierarchical Attention Networks for Document
 * Classification", 2016): {@code u_t = tanh(W h_t + b)}, {@code α_t = softmax_t(u_tᵀ u_c)} with a learned context vector
 * u_c, and the pooled {@code s = Σ_t α_t h_t}. Applied to words it gives sentence vectors; applied again to those, a
 * document vector, which is the paper's hierarchy (its bidirectional GRU encoders are the caller's). Input
 * [batch,time,features] with an optional BOOL mask [batch,time]; output [batch,features]. Parameters:
 * {@code projection} (features → hidden, with bias, seed) and {@code context} [hidden] (seed + 1).
 */
public final class AttentionPooling extends AbstractModule {
    private final int features, hidden;
    private final Linear projection;
    private final Parameter contextVector;

    public AttentionPooling(ExecutionContext context, int features, int hidden, long seed) {
        super(context);
        if (features <= 0 || hidden <= 0) {
            throw new IllegalArgumentException("Invalid attention pooling dimensions");
        }
        this.features = features;
        this.hidden = hidden;
        try {
            projection = register("projection", new Linear(context, features, hidden, seed, true, ParameterInitialization.DEFAULT));
            try (Tensor initial = ParameterInitialization.DEFAULT.normal(context, Shape.of(hidden), seed + 1, (float) Math.sqrt(1.0 / hidden))) {
                contextVector = register("context", initial);
            }
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    /** The weights α, [batch,time]. */
    public Tensor weights(Tensor sequence, Tensor allowed) {
        ensureOpen();
        context.requireContext(sequence);
        Shape shape = sequence.shape();
        if (shape.rank() != 3 || shape.dimension(2) != features) {
            throw new IllegalArgumentException("Input must be [batch,time," + features + "]");
        }
        try (Tensor projected = projection.forward(sequence); Tensor u = Ops.tanh(projected); Tensor c = contextVector.value();
             Tensor row = Ops.reshape(c, Shape.of(1, 1, hidden)); Tensor product = Ops.multiply(u, row);
             Tensor scores = Ops.sum(product, 2, false)) {
            return AttentionWeights.softmax(scores, allowed);
        }
    }

    public Tensor forward(Tensor sequence, Tensor allowed) {
        Shape shape = sequence.shape();
        try (Tensor alpha = weights(sequence, allowed); Tensor column = Ops.reshape(alpha, Shape.of(shape.dimension(0), 1, shape.dimension(1)))) {
            try (Tensor pooled = Ops.matmul(column, sequence)) {
                return Ops.reshape(pooled, Shape.of(shape.dimension(0), features));
            }
        }
    }
}

package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.Dropout;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Linformer's low-rank attention (Wang, Li, Khabsa, Fang and Ma, "Linformer: Self-Attention with Linear Complexity",
 * 2020): learned projections {@code E, F ∈ R^{k×n}} compress the keys and values along the sequence axis, and
 * {@code softmax(Q (E K)ᵀ / √d) (F V)} costs O(nk). Queries, keys and values are [batch,heads,n,d] with n the fixed
 * sequence length the module was built for. The projections are shared across heads (the paper's headwise sharing);
 * with {@code shareKeyValue} one projection serves both (key-value sharing). Attention is not causal: each projected
 * row mixes the whole sequence.
 */
public final class LinformerAttention extends AbstractModule {
    private final int length;
    private final Linear keyProjection, valueProjection;

    public LinformerAttention(ExecutionContext context, int length, int projected, boolean shareKeyValue, long seed) {
        this(context, length, projected, shareKeyValue, seed, ParameterInitialization.DEFAULT);
    }

    /** Projections {@code key} (seed) and, unless shared, {@code value} (seed + 1), each [projected, length], no bias. */
    public LinformerAttention(ExecutionContext context, int length, int projected, boolean shareKeyValue, long seed,
                              ParameterInitialization initialization) {
        super(context);
        if (length <= 0 || projected <= 0) {
            throw new IllegalArgumentException("Invalid Linformer dimensions");
        }
        this.length = length;
        try {
            keyProjection = register("key", new Linear(context, length, projected, seed, false, initialization));
            valueProjection = shareKeyValue ? keyProjection
                    : register("value", new Linear(context, length, projected, seed + 1, false, initialization));
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    public Tensor attend(Tensor query, Tensor key, Tensor value, Dropout dropout) {
        ensureOpen();
        context.requireContext(query);
        context.requireContext(key);
        context.requireContext(value);
        if (key.shape().rank() != 4 || key.shape().dimension(2) != length || value.shape().rank() != 4
                || value.shape().dimension(2) != length) {
            throw new IllegalArgumentException("Linformer was built for sequences of " + length);
        }
        try (Tensor projectedKey = compress(keyProjection, key); Tensor projectedValue = compress(valueProjection, value)) {
            return Attention.scaledDotProduct(query, projectedKey, projectedValue, null, false, 0, dropout);
        }
    }

    /** {@code W X}: the projection acts on the sequence axis, so it is applied to {@code Xᵀ} and transposed back. */
    private static Tensor compress(Linear projection, Tensor x) {
        try (Tensor sequenceLast = Ops.transpose(x); Tensor projected = projection.forward(sequenceLast)) {
            return Ops.transpose(projected);
        }
    }
}

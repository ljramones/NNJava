package org.dynamisengine.nn.nn;

import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Integer lookup with summed gradients for repeated token IDs.
 */
public final class Embedding extends AbstractModule implements UnaryModule {
    private final Parameter weight;
    private org.dynamisengine.nn.runtime.QuantizedWeights frozen;

    /**
     * Retains a frozen table. The same allocation may also back a tied output projection.
     */
    public Embedding(ExecutionContext context, org.dynamisengine.nn.runtime.QuantizedWeights values) {
        super(context);
        if (values.executionContext() != context) {
            throw new IllegalArgumentException("Weight belongs to another context");
        }
        weight = null;
        frozen = values.retain();
        training(false);
    }

    public Embedding(ExecutionContext context, long vocabulary, long features, long seed) {
        this(context, vocabulary, features, seed, ParameterInitialization.DEFAULT);
    }

    public Embedding(ExecutionContext context, long vocabulary, long features, long seed, ParameterInitialization initialization) {
        super(context);
        if (vocabulary <= 0 || features <= 0) {
            throw new IllegalArgumentException("Positive embedding dimensions required");
        }
        try (Tensor initial = java.util.Objects.requireNonNull(initialization).normal(context, Shape.of(vocabulary, features), seed, .02f)) {
            weight = register("weight", initial);
        }
    }

    public Linear tiedProjection() {
        ensureOpen();
        return frozen == null ? new Linear(context, weight, false) : new Linear(context, frozen, false);
    }

    public Parameter weight() {
        ensureOpen();
        if (frozen != null) {
            throw new IllegalStateException("Frozen embedding has no trainable FP32 parameter");
        }
        return weight;
    }

    @Override
    public Tensor forward(Tensor indices) {
        ensureOpen();
        if (frozen != null) {
            if (isTraining()) {
                throw new IllegalStateException("Quantized embeddings require evaluation mode");
            }
            return frozen.gather(indices);
        }
        context.requireContext(indices);
        try (Tensor values = weight.value()) {
            return Ops.gather(values, 0, indices);
        }
    }

    @Override
    public void close() {
        try {
            super.close();
        } finally {
            if (frozen != null) {
                frozen.close();
            }
        }
    }

    @Override
    public boolean hasFrozenWeights() {
        ensureOpen();
        return frozen != null;
    }

    @Override
    protected java.util.Map<String, org.dynamisengine.nn.runtime.QuantizedWeights> localFrozenWeights() {
        return frozen == null ? java.util.Map.of() : java.util.Map.of("weight", frozen);
    }
}

package org.dynamisengine.nn.nn;

import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

import java.util.Map;

/**
 * W + (alpha/rank) BA; A is [rank,input], B is [output,rank]. Owned by its Linear.
 */
final class LoraAdapter extends AbstractModule implements UnaryModule {
    final Parameter down, up;
    private final Dropout dropout;
    private final int rank;
    private final float alpha, scale;

    LoraAdapter(ExecutionContext context, long inputs, long outputs, Lora.Definition definition, long seed, ParameterInitialization initialization) {
        super(context);
        rank = definition.rank();
        alpha = definition.alpha();
        scale = alpha / rank;
        try {
            try (var initial = initialization.normal(context, Shape.of(rank, inputs), seed, (float) Math.sqrt(1.0 / inputs))) {
                down = register("down", initial);
            }
            up = constantParameter("up", Shape.of(outputs, rank), 0);
            dropout = register("dropout", new Dropout(context, definition.dropout(), seed + 1));
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    @Override
    public Tensor forward(Tensor input) {
        ensureOpen();
        try (var dropped = dropout.forward(input); var a = down.value(); var b = up.value(); var at = Ops.transpose(a); var bt = Ops.transpose(b);
             var packed = Ops.contiguous(dropped); var matrix = Ops.reshape(packed, Shape.of(input.shape().elements() / a.shape().dimension(1), a.shape().dimension(1)));
             var low = Ops.matmul(matrix, at); var projected = Ops.matmul(low, bt); var scaled = Ops.scale(projected, scale)) {
            return Ops.reshape(scaled, input.shape().prefix(input.shape().rank() - 1).append(b.shape().dimension(0)));
        }
    }

    Tensor delta() {
        try (var a = down.value(); var b = up.value(); var product = Ops.matmul(b, a)) {
            return Ops.scale(product, scale);
        }
    }

    boolean evaluationMode() {
        return !isTraining() && !dropout.isTraining();
    }

    @Override
    protected Map<String, String> localConfiguration() {
        return Map.of("rank", Integer.toString(rank), "alpha", Float.toHexString(alpha));
    }
}

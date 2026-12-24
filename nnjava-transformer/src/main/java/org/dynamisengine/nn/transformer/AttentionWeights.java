package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Softmax over the last axis of attention scores, with an optional BOOL mask (true where allowed) that broadcasts to
 * the scores. A query with no allowed key gets all-zero weights, as in {@link Attention#scaledDotProduct}.
 */
final class AttentionWeights {
    private AttentionWeights() {
    }

    static Tensor softmax(Tensor scores, Tensor allowed) {
        if (allowed == null) {
            return Ops.softmax(scores, -1);
        }
        scores.context().requireContext(allowed);
        if (allowed.dtype() != DType.BOOL || !Shape.broadcast(allowed.shape(), scores.shape()).equals(scores.shape())) {
            throw new IllegalArgumentException("Attention mask must broadcast to scores");
        }
        try (Tensor excluded = scores.context().full(Shape.of(), Float.NEGATIVE_INFINITY);
             Tensor masked = Ops.where(allowed, scores, excluded)) {
            return Ops.softmax(masked, -1);
        }
    }

    static void requireSequence(Tensor tensor, long features, String name) {
        Shape shape = tensor.shape();
        if (shape.rank() != 3 || shape.dimension(1) == 0 || shape.dimension(2) != features) {
            throw new IllegalArgumentException(name + " must be nonempty [batch,time," + features + "]");
        }
    }
}

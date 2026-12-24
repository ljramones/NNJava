package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Squeeze-and-excitation channel attention (Hu, Shen and Sun, "Squeeze-and-Excitation Networks", 2018): each channel
 * is rescaled by {@code s = σ(W₂ ReLU(W₁ z))}, where z is the channel's mean over every position. Input is
 * [batch,channels,positions...] (for images [batch,channels,height,width]). Linears {@code reduce} (channels →
 * hidden, seed) and {@code expand} (hidden → channels, seed + 1) carry biases; the paper's reduction ratio r gives
 * {@code hidden = channels / r}.
 */
public final class SqueezeExcitation extends AbstractModule {
    private final int channels;
    private final Linear reduce, expand;

    public SqueezeExcitation(ExecutionContext context, int channels, int hidden, long seed) {
        this(context, channels, hidden, seed, ParameterInitialization.DEFAULT);
    }

    public SqueezeExcitation(ExecutionContext context, int channels, int hidden, long seed, ParameterInitialization initialization) {
        super(context);
        if (channels <= 0 || hidden <= 0) {
            throw new IllegalArgumentException("Invalid squeeze-and-excitation dimensions");
        }
        this.channels = channels;
        try {
            reduce = register("reduce", new Linear(context, channels, hidden, seed, true, initialization));
            expand = register("expand", new Linear(context, hidden, channels, seed + 1, true, initialization));
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    /** The channel weights s, [batch,channels]. */
    public Tensor weights(Tensor input) {
        ensureOpen();
        context.requireContext(input);
        Shape shape = input.shape();
        if (shape.rank() < 3 || shape.dimension(1) != channels) {
            throw new IllegalArgumentException("Input must be [batch," + channels + ",positions...]");
        }
        try (Tensor flat = Ops.reshape(input, Shape.of(shape.dimension(0), channels, shape.elements() / (shape.dimension(0) * channels)));
             Tensor squeezed = Ops.mean(flat, 2, false); Tensor hidden = reduce.forward(squeezed); Tensor activated = Ops.relu(hidden);
             Tensor logits = expand.forward(activated)) {
            return Ops.sigmoid(logits);
        }
    }

    public Tensor forward(Tensor input) {
        Shape shape = input.shape();
        long[] broadcast = new long[shape.rank()];
        java.util.Arrays.fill(broadcast, 1);
        broadcast[0] = shape.dimension(0);
        broadcast[1] = channels;
        try (Tensor scale = weights(input); Tensor column = Ops.reshape(scale, Shape.of(broadcast))) {
            return Ops.multiply(input, column);
        }
    }
}

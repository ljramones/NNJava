package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Explicit positions or a shared sequence offset, with half or interleaved feature pairing.
 */
public final class RotaryEmbedding extends AbstractModule {
    private final double base;
    private final double[] factors;
    private final boolean half;

    public RotaryEmbedding(ExecutionContext context, double base, boolean half) {
        this(context, base, null, half);
    }

    /**
     * Rotary embedding whose frequencies are divided by per-pair factors (Llama 3.1 scaling); {@code null} or empty
     * factors give the standard frequencies.
     */
    public RotaryEmbedding(ExecutionContext context, double base, double[] frequencyFactors, boolean half) {
        super(context);
        if (!Double.isFinite(base) || base <= 0) {
            throw new IllegalArgumentException("Invalid rotary base");
        }
        if (frequencyFactors != null && java.util.Arrays.stream(frequencyFactors).anyMatch(f -> !(f > 0) || !Double.isFinite(f))) {
            throw new IllegalArgumentException("Invalid rotary frequency factors");
        }
        this.base = base;
        this.factors = frequencyFactors == null || frequencyFactors.length == 0 ? null : frequencyFactors.clone();
        this.half = half;
    }

    public Tensor forward(Tensor input, long offset) {
        ensureOpen();
        context.requireContext(input);
        return factors == null ? Ops.rope(input, offset, base, half) : Ops.rope(input, offset, base, factors, half);
    }

    /**
     * Position IDs broadcast to all axes preceding the feature axis, e.g. [time] or [batch,1,time].
     */
    public Tensor forward(Tensor input, Tensor positions) {
        ensureOpen();
        context.requireContext(input);
        return factors == null ? Ops.rope(input, positions, base, half) : Ops.rope(input, positions, base, factors, half);
    }

    @Override
    protected java.util.Map<String, String> localConfiguration() {
        if (factors == null) {
            return java.util.Map.of("base", Double.toHexString(base), "half", Boolean.toString(half));
        }
        return java.util.Map.of("base", Double.toHexString(base), "half", Boolean.toString(half), "frequencyFactors",
                String.join(",", java.util.Arrays.stream(factors).mapToObj(Double::toHexString).toList()));
    }
}

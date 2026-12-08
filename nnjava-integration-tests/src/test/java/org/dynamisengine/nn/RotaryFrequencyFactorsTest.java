package org.dynamisengine.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Arrays;

import org.dynamisengine.nn.cpu.Rope;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.junit.jupiter.api.Test;

/** Llama 3.1 style per-pair rotary frequency factors through the public op. */
class RotaryFrequencyFactorsTest {
    private static final float[] X = {.2f, -.1f, .7f, .4f, .6f, -.2f, .3f, .8f, -.5f, .9f, .1f, -.3f, .25f, .45f, -.65f, .15f};

    @Test
    void unitFactorsEqualTheStandardRotationBitForBit() {
        try (var c = ExecutionContext.cpu(); var x = c.tensor(X, Shape.of(2, 8));
             var plain = Ops.rope(x, 4093, 500_000, true); var unit = Ops.rope(x, 4093, 500_000, new double[]{1, 1, 1, 1}, true)) {
            assertArrayEquals(plain.toFloatArray(), unit.toFloatArray());
        }
    }

    @Test
    void factorsRotateWithTheDividedFrequencies() {
        double[] factors = {1, 1.25, 8, 8};
        float[] expected = X.clone();
        var plan = Rope.plan(8, 500_000, factors, Rope.Layout.HALF);
        plan.apply(expected, 0, 4093);
        plan.apply(expected, 8, 4094);
        try (var c = ExecutionContext.cpu(); var x = c.tensor(X, Shape.of(2, 8));
             var y = Ops.rope(x, 4093, 500_000, factors, true); var plain = Ops.rope(x, 4093, 500_000, true)) {
            assertArrayEquals(expected, y.toFloatArray());
            assertFalse(Arrays.equals(plain.toFloatArray(), y.toFloatArray()));
        }
    }

    @Test
    void explicitPositionsAndGradientsUseTheFactors() {
        double[] factors = {1, 2, 4, 8};
        try (var c = ExecutionContext.cpu(); var positions = c.tensor(new int[]{4, 70_000}, Shape.of(2))) {
            GradientChecks.check(c, new float[][]{Arrays.copyOf(X, 16)}, new Shape[]{Shape.of(1, 2, 8)}, v -> {
                try (var y = Ops.rope(v.getFirst(), positions, 500_000, factors, true); var e = Ops.exp(y)) {
                    return Ops.sum(e);
                }
            });
        }
    }

    @Test
    void rejectsAFactorCountThatDiffersFromHalfTheFeatures() {
        try (var c = ExecutionContext.cpu(); var x = c.tensor(X, Shape.of(2, 8))) {
            assertThrows(IllegalArgumentException.class, () -> Ops.rope(x, 0, 10_000, new double[]{1, 1, 1}, true));
            assertThrows(IllegalArgumentException.class, () -> Ops.rope(x, 0, 10_000, new double[]{1, -1, 1, 1}, true));
        }
    }
}

package org.dynamisengine.nn.cpu;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class RopeFrequencyFactorsTest {
    @Test
    void factorsDivideTheStandardFrequencies() {
        double[] standard = Rope.plan(8, 500_000, Rope.Layout.HALF).inverseFrequencies();
        double[] factors = {1, 1.5, 4, 8};
        double[] scaled = Rope.plan(8, 500_000, factors, Rope.Layout.HALF).inverseFrequencies();
        for (int i = 0; i < 4; i++) {
            assertArrayEquals(new double[]{standard[i] / factors[i]}, new double[]{scaled[i]});
        }
        assertArrayEquals(standard, Rope.plan(8, 500_000, null, Rope.Layout.HALF).inverseFrequencies());
    }

    @Test
    void unitFactorsRotateExactlyLikeTheStandardPlan() {
        float[] a = {.3f, -.7f, 1.1f, .2f, -.4f, .9f, .05f, -1.3f}, b = a.clone();
        Rope.plan(8, 10_000, Rope.Layout.HALF).apply(a, 0, 4093);
        Rope.plan(8, 10_000, new double[]{1, 1, 1, 1}, Rope.Layout.HALF).apply(b, 0, 4093);
        assertArrayEquals(a, b);
    }

    @Test
    void rejectsInvalidFactors() {
        assertThrows(IllegalArgumentException.class, () -> Rope.plan(8, 10_000, new double[]{1, 1, 1}, Rope.Layout.HALF));
        assertThrows(IllegalArgumentException.class, () -> Rope.plan(8, 10_000, new double[]{1, 0, 1, 1}, Rope.Layout.HALF));
        assertThrows(IllegalArgumentException.class, () -> Rope.plan(8, 10_000, new double[]{1, Double.NaN, 1, 1}, Rope.Layout.HALF));
    }
}

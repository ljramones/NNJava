package org.dynamisengine.nn.gpu.primitives;

import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Algorithm;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Shape;

/**
 * The dense selector's cost model as of the 1.15 Step 5 baseline (f8fb938), copied verbatim from {@code GemmF16.Costs}
 * so a probe on a candidate revision can report which kernel the old estimator would pick for the same observation
 * (1.15 step 6, section 3: old and new estimator choices paired in one harness). Test-only; never used for dispatch.
 */
final class LegacyDenseCosts {
    private LegacyDenseCosts() { }
    static final int TILE = 64, SMALL_TILE = 16, SKINNY_COLUMNS_T = 16, SKINNY_COLUMNS_N = 64, SKINNY_MAX_M = 16;
    static long pad(long x, int to) { return Math.ceilDiv(x, to) * to; }
    static double fill(double groups, double full) { return Math.min(1, groups / full); }
    static double tiled(Shape s) {
        double groups = (double) Math.ceilDiv(s.m(), TILE) * Math.ceilDiv(s.n(), TILE) * s.batch();
        return 2.0 * pad(s.m(), TILE) * pad(s.n(), TILE) * s.k() * s.batch() / (5.5e6 * fill(groups, 100));
    }
    static double small(Shape s) {
        double groups = (double) Math.ceilDiv(s.m(), SMALL_TILE) * Math.ceilDiv(s.n(), SMALL_TILE) * s.batch();
        double t = 2.0 * pad(s.m(), SMALL_TILE) * pad(s.n(), SMALL_TILE) * s.k() * s.batch() / (2.15e6 * fill(groups, 190));
        return s.transposeB() && s.k() > 4096 ? t * (1 + (s.k() - 4096) / 16384.0) : t;
    }
    static double skinny(Shape s) {
        double groups = (double) Math.ceilDiv(s.n(), s.transposeB() ? SKINNY_COLUMNS_T : SKINNY_COLUMNS_N) * s.batch();
        if (s.transposeB()) {
            if (groups < 32) {
                double stream = s.bBytes() / 4e5 * (1 + 0.17 * (s.m() - 1));
                double latency = 1.2 + 1.5 * s.m() + 0.00064 * s.m() * s.k();
                return Math.max(stream, latency);
            }
            return s.bBytes() / (4e5 * fill(groups, 256)) * (1 + 0.17 * (s.m() - 1));
        }
        return s.bBytes() / (3e5 * fill(groups, 64)) * (1 + 0.40 * (s.m() - 1));
    }
    static boolean skinnyApplies(Shape s) {
        if (s.m() > SKINNY_MAX_M || s.transposeA() || s.k() < 256) return false;
        if (s.transposeB() || s.m() == 1) return true;
        return Math.ceilDiv(s.n(), SKINNY_COLUMNS_N) * (long) s.batch() >= 32;
    }
    static double simdgroup(Shape s) {
        if (s.m() >= 64) return tiled(s) * 0.5;
        if (!s.transposeA() && s.m() >= 8 && s.k() % 8 == 0) {
            double tiles = Math.ceilDiv(s.n(), TILE), full = s.n() / TILE;
            return tiled(s) * ((s.transposeB() ? 0.55 : 0.65) * full + 1.5 * (tiles - full)) / tiles;
        }
        return tiled(s) * (s.transposeB() && s.m() <= 16 ? 0.75 : 1.5);
    }

    /** The old estimator's pick: the supported algorithm with the lowest estimate, in the registry's order on ties. */
    static Algorithm pick(GpuDevice device, Shape s) {
        Algorithm best = Algorithm.TILED;
        double bestCost = Double.MAX_VALUE;
        for (var alg : new Algorithm[] {Algorithm.TILED, Algorithm.SIMDGROUP_MATRIX, Algorithm.SKINNY, Algorithm.SMALL}) {
            if (!GemmF16.supports(device, alg)) continue;
            if (alg == Algorithm.SKINNY && !skinnyApplies(s)) continue;
            double c = switch (alg) {
                case TILED -> tiled(s);
                case SIMDGROUP_MATRIX -> simdgroup(s);
                case SKINNY -> skinny(s);
                case SMALL -> small(s);
            };
            if (c < bestCost) { bestCost = c; best = alg; }
        }
        return best;
    }
}

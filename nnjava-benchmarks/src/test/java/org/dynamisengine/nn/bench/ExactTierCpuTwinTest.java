package org.dynamisengine.nn.bench;

import java.util.SplittableRandom;
import org.dynamisengine.nn.gpu.primitives.AttentionF16;
import org.dynamisengine.nn.gpu.primitives.GemmF16;
import org.dynamisengine.nn.gpu.primitives.GgufBlocks;
import org.dynamisengine.nn.gpu.primitives.QuantizedGemm;
import org.dynamisengine.nn.gpu.primitives.QuantizedMatrix;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/**
 * The exact tier's CPU twin ({@link ExactTierCpuTwin}): these tests hold its fast loops to the DynamisMLKernels twins they
 * stand for. The gate and the negative controls, which need fixtures and GPU dumps, are {@link ExactTierTwinDumps}.
 */
class ExactTierCpuTwinTest {
    private static float[] halves(int n, SplittableRandom random, double scale) {
        float[] x = new float[n];
        for (int i = 0; i < n; i++) x[i] = Float.float16ToFloat(Float.floatToFloat16((float) (random.nextGaussian() * scale)));
        return x;
    }

    private static short[] bits(float[] x) {
        short[] out = new short[x.length];
        for (int i = 0; i < x.length; i++) out[i] = Float.floatToFloat16(x[i]);
        return out;
    }

    @Test void fastQ4LoopsAreQuantizedGemmReference() {
        var random = new SplittableRandom(20261212);
        for (int[] nk : new int[][] {{40, 576}, {24, 1536}}) {
            int n = nk[0], k = nk[1];
            var matrix = new QuantizedMatrix(QuantizedMatrix.Format.Q4, 32, n, k);
            float[] weights = new float[n * k];
            for (int i = 0; i < weights.length; i++) weights[i] = (float) random.nextGaussian() * .05f;
            byte[] packed = matrix.quantize(weights);
            var q4 = new ExactTierCpuTwin.Q4(n, k, GgufBlocks.toGgml(matrix, packed));
            for (int r = 0; r < n; r++) {
                for (int c = 0; c < k; c++) assertEquals(Float.floatToRawIntBits(matrix.value(packed, r, c)), Float.floatToRawIntBits(q4.value(r, c)));
            }
            for (int m : new int[] {1, 5, 16, 17, 40}) {
                float[] a = halves(m * k, random, 2);
                var shape = new GemmF16.Shape(m, n, k, k, k, n, 1f, 0f, true, 1, 0, 0, 0);
                for (var algorithm : m <= QuantizedGemm.SKINNY_MAX_M ? new QuantizedGemm.Algorithm[] {QuantizedGemm.Algorithm.SKINNY, QuantizedGemm.Algorithm.TILED}
                        : new QuantizedGemm.Algorithm[] {QuantizedGemm.Algorithm.TILED}) {
                    float[] expected = new float[m * n];
                    QuantizedGemm.reference(algorithm, GemmF16.Elements.fp16(bits(a)), matrix, packed, expected, shape, GemmF16.Epilogue.NONE, null, null, null);
                    float[] actual = ExactTierCpuTwin.gemm(a, m, q4, algorithm == QuantizedGemm.Algorithm.SKINNY);
                    for (int i = 0; i < expected.length; i++) {
                        assertEquals(Float.floatToRawIntBits(expected[i]), Float.floatToRawIntBits(actual[i]), algorithm + " m=" + m + " k=" + k + " element " + i);
                    }
                }
            }
        }
    }

    @Test void flashIsReproducibleReferenceBeforeItsHalfRounding() {
        var random = new SplittableRandom(512);
        int heads = 9, kvHeads = 3, d = ExactTierCpuTwin.HEAD_DIM;
        float scale = (float) (1 / Math.sqrt(d));
        // one key range; then 5 ranges with a causal offset (an append pass after 1100 keys) and 2 ranges (a 300-token prompt)
        for (int[] qk : new int[][] {{40, 40}, {33, 70}, {17, 1117}, {300, 300}}) {
            int queries = qk[0], keys = qk[1];
            short[] q = bits(halves(heads * queries * d, random, 1)), k = bits(halves(kvHeads * keys * d, random, 1)), v = bits(halves(kvHeads * keys * d, random, 1));
            short[][] k16 = new short[kvHeads][], v16 = new short[kvHeads][];
            for (int h = 0; h < kvHeads; h++) {
                k16[h] = java.util.Arrays.copyOfRange(k, h * keys * d, (h + 1) * keys * d);
                v16[h] = java.util.Arrays.copyOfRange(v, h * keys * d, (h + 1) * keys * d);
            }
            assertEquals(queries == 17 ? 5 : queries == 300 ? 2 : 1, ExactTierCpuTwin.flashSplit(heads, kvHeads, queries, keys)[0]);
            short[] expected = AttentionF16.reproducibleReference(q, k, v, new AttentionF16.Shape(heads, queries, keys, d, scale, true, kvHeads, keys));
            float[] actual = ExactTierCpuTwin.flash(q, k16, v16, heads, kvHeads, queries, keys, scale);
            for (int i = 0; i < expected.length; i++) assertEquals(expected[i], Float.floatToFloat16(actual[i]), queries + "x" + keys + " element " + i);
        }
    }
}

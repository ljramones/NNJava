package org.dynamisengine.nn.bench;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.stream.Stream;
import org.dynamisengine.nn.formats.Gguf;
import org.dynamisengine.nn.gpu.primitives.AttentionF16;
import org.dynamisengine.nn.gpu.primitives.GemmF16;
import org.dynamisengine.nn.gpu.primitives.GgufBlocks;
import org.dynamisengine.nn.gpu.primitives.QuantizedGemm;
import org.dynamisengine.nn.gpu.primitives.QuantizedMatrix;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import static org.junit.jupiter.api.Assertions.*;

/**
 * The exact tier's CPU twin ({@link ExactTierCpuTwin}). The first two tests hold its fast loops to the DynamisMLKernels
 * twins they stand for. The gate: for every GPU trajectory, the GPU took the routes the twin computes (from its dispatch
 * labels) and the twin's logits equal the GPU's bit for bit at every step. The negative controls: each broken variant of
 * the twin must not match the 512-token trajectory.
 * <p>
 * The gate and the controls need the fixtures and GPU runs: {@code -Dnnjava.twin.fixtures=FIXTURES} (the Q4-FP16-LONG v2
 * fixtures) and {@code -Dnnjava.twin.gpuDumps=DIR[,DIR...]}, written by {@link ExactTierGpuLogits} (with
 * {@code -Ddynamisgpu.reproducible=true}, under the GPU lock), for example {@code 512:40,16:16,17:16,48:16,49:16,2040:24}.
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
        for (int[] qk : new int[][] {{40, 40}, {33, 70}}) {
            int queries = qk[0], keys = qk[1];
            short[] q = bits(halves(heads * queries * d, random, 1)), k = bits(halves(kvHeads * keys * d, random, 1)), v = bits(halves(kvHeads * keys * d, random, 1));
            short[][] k16 = new short[kvHeads][], v16 = new short[kvHeads][];
            for (int h = 0; h < kvHeads; h++) {
                k16[h] = java.util.Arrays.copyOfRange(k, h * keys * d, (h + 1) * keys * d);
                v16[h] = java.util.Arrays.copyOfRange(v, h * keys * d, (h + 1) * keys * d);
            }
            short[] expected = AttentionF16.reproducibleReference(q, k, v, new AttentionF16.Shape(heads, queries, keys, d, scale, true, kvHeads, keys));
            float[] actual = ExactTierCpuTwin.flash(q, k16, v16, heads, kvHeads, queries, keys, scale);
            for (int i = 0; i < expected.length; i++) assertEquals(expected[i], Float.floatToFloat16(actual[i]), queries + "x" + keys + " element " + i);
        }
    }

    private static Path gguf() {
        return Path.of(System.getProperty("nnjava.twin.fixtures").replaceFirst("^~", System.getProperty("user.home"))).resolve("fp32-attention/model.gguf");
    }

    private static List<ExactTierTrajectory> dumps() throws Exception {
        var out = new ArrayList<ExactTierTrajectory>();
        for (String directory : System.getProperty("nnjava.twin.gpuDumps").split(",")) {
            out.addAll(ExactTierTrajectory.readAll(Path.of(directory.replaceFirst("^~", System.getProperty("user.home")))));
        }
        assertFalse(out.isEmpty(), "no GPU trajectories in " + System.getProperty("nnjava.twin.gpuDumps"));
        return out;
    }

    private static long count(Map<String, Object> labels, String label) {
        return labels.get(label) instanceof Number n ? n.longValue() : 0;
    }

    /**
     * The routes the twin computes, checked against the GPU's dispatch labels: a pass of at most 16 rows runs C2.4
     * attention (its plan's stream dispatches, then the merge) and C2.1 SKINNY projections; a longer pass runs
     * AttentionF16's portable flash in one key range and TILED projections. Seven projections per layer and the head.
     */
    private static String routes(ExactTierTrajectory gpu, int layers) {
        @SuppressWarnings("unchecked") var plans = (List<List<String>>) gpu.metadata().get("c24_plan");
        var summary = new StringBuilder();
        String previous = null;
        for (int step = 0; step < gpu.rows().length; step++) {
            var labels = gpu.labels().get(step);
            int rows = step == 0 ? gpu.prompt().length : 1;
            String where = gpu.name() + " step " + step + " " + labels;
            if (rows <= ExactTierCpuTwin.SKINNY_MAX_M) {
                assertEquals((long) layers * plans.get(step).size(), count(labels, "attention.decode.v2"), where);
                assertEquals(layers, count(labels, "attention.combine.v2"), where);
                assertEquals(7L * layers + 1, count(labels, "qgemm.skinny"), where);
                assertEquals(0, count(labels, "qgemm.tiled") + count(labels, "attention.flash"), where);
            } else {
                assertEquals(layers, count(labels, "attention.flash"), where);
                assertEquals(7L * layers + 1, count(labels, "qgemm.tiled"), where);
                assertEquals(0, count(labels, "qgemm.skinny") + count(labels, "attention.decode.v2") + count(labels, "attention.combine"), where);
            }
            assertTrue(labels.keySet().stream().noneMatch(key -> key.endsWith(".simdgroup")), where);
            // one line per change of route or C2.4 plan (the plan's key count aside), with its first step's keys
            String route = rows <= ExactTierCpuTwin.SKINNY_MAX_M ? "C2.4+SKINNY " + plans.get(step).stream().map(d -> d.replaceFirst("^keys=\\d+ ", "")).toList()
                    : "flash+TILED";
            if (!route.equals(previous)) {
                summary.append("  step ").append(step).append(" (").append(gpu.prompt().length + Math.max(0, step)).append(" keys): ").append(route).append('\n');
            }
            previous = route;
        }
        return summary.toString();
    }

    @TestFactory @EnabledIfSystemProperty(named = "nnjava.twin.gpuDumps", matches = ".+")
    Stream<DynamicTest> everyGpuRowIsTheTwinsBitForBit() throws Exception {
        int layers;
        try (var file = Gguf.open(gguf())) {
            layers = ((Number) file.metadata().get("llama.block_count")).intValue();
        }
        return dumps().stream().map(gpu -> DynamicTest.dynamicTest(gpu.name(), () -> {
            String routes = routes(gpu, layers);
            var result = ExactTierCpuTwin.run(gguf(), gpu, ExactTierCpuTwin.Variant.EXACT);
            System.out.printf(java.util.Locale.ROOT, "%s (%s, C2.4 %s): %d / %d rows identical; twin %.1f s; lowest SiLU input %.3f, gap inputs %d%n%s",
                    gpu.name(), gpu.metadata().get("device"), gpu.metadata().get("c24_kernels"), result.identical(), result.rows().size(),
                    result.seconds(), result.lowestSiluInput(), result.siluGapInputs(), routes);
            var first = result.firstDifference();
            assertNull(first, () -> gpu.name() + ": first difference " + first + (result.siluGapInputs() > 0
                    ? " (SiLU inputs in the documented subnormal gap: " + result.siluGapInputs() + ")" : ""));
            for (int step = 0; step < gpu.fed().length; step++) assertEquals(gpu.fed()[step], result.rows().get(step).twinArgmax(), "greedy id at step " + step);
            assertNotEquals(Boolean.FALSE, gpu.metadata().get("gpu_ids_equal_reference_ids"), "the 512-token prompt's GPU ids differ from the reference's");
        }));
    }

    /** Each broken twin must not match the 512-token trajectory (the Q4-FP16-LONG prompt) of the first dump holding one. */
    @TestFactory @EnabledIfSystemProperty(named = "nnjava.twin.gpuDumps", matches = ".+")
    Stream<DynamicTest> negativeControlsDoNotMatch() throws Exception {
        var gpu = dumps().stream().filter(t -> t.prompt().length == 512).findFirst().orElseThrow(() -> new AssertionError("no 512-token trajectory"));
        return Stream.of(ExactTierCpuTwin.Variant.values()).filter(v -> v != ExactTierCpuTwin.Variant.EXACT)
                .map(variant -> DynamicTest.dynamicTest(variant + " vs " + gpu.name(), () -> {
                    var result = ExactTierCpuTwin.run(gguf(), gpu, variant);
                    System.out.printf(java.util.Locale.ROOT, "control %s vs %s: %d / %d rows identical; first difference %s%n", variant, gpu.name(),
                            result.identical(), result.rows().size(), result.firstDifference());
                    assertTrue(result.identical() < result.rows().size(), variant + " matched every row: the gate cannot see it");
                }));
    }
}

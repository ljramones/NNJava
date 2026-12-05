package org.dynamisengine.nn.gpu.primitives;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.SplittableRandom;
import java.util.function.Consumer;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCapabilities;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Algorithm;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Epilogue;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Input;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Shape;

/** Step 7 selector probes. Both read a frozen CSV and time the public entry alongside the legal forced kernels. */
final class SelectorBoundaryProbe {
    private final PerfProbeConformance probe;

    SelectorBoundaryProbe(PerfProbeConformance probe) { this.probe = probe; }

    private record Case(String section, Shape shape, Input input, Precision output, Epilogue epilogue) {
        static Case parse(String row, boolean quantized) {
            var f = row.split(",", -1);
            if (f.length != 9) throw new IllegalArgumentException("Bad grid row: " + row);
            int m = Integer.parseInt(f[1]), n = Integer.parseInt(f[2]), k = Integer.parseInt(f[3]), batch = Integer.parseInt(f[5]);
            Shape s = switch (f[4]) {
                case "B" -> Shape.of(m, n, k, 1, 0);
                case "B^T" -> Shape.ofTransposedB(m, n, k, 1, 0);
                default -> throw new IllegalArgumentException("Bad layout: " + row);
            };
            if (batch > 1) s = quantized ? s.withBatch(batch, (long) m * k, 0, (long) m * n) : s.batched(batch);
            Epilogue epilogue = switch (f[8]) {
                case "NONE" -> Epilogue.NONE;
                case "RESIDUAL" -> Epilogue.NONE.withResidual();
                default -> throw new IllegalArgumentException("Unsupported grid epilogue: " + row);
            };
            return new Case(f[0], s, Input.valueOf(f[6]), Precision.valueOf(f[7]), epilogue);
        }

        String epiName() { return epilogue.residual() ? "RESIDUAL" : "NONE"; }
        long seed() { return 0x57e7L + 13L * shape.n() + 97L * shape.k() + 31L * shape.m() + shape.batch(); }
    }

    void run(boolean quantized) {
        List<String> lines;
        try { lines = Files.readAllLines(Path.of(System.getProperty("perf.gridFile"))); }
        catch (IOException e) { throw new UncheckedIOException(e); }
        int done = 0;
        probe.sentinel("s7-start");
        for (String line : lines) {
            if (line.isBlank() || line.startsWith("#") || line.startsWith("section,")) continue;
            Case c = Case.parse(line, quantized);
            if (quantized) quantized(c); else dense(c);
            if (++done % 20 == 0) probe.sentinel("s7-" + done);
        }
        probe.sentinel("s7-end");
        System.out.println("s7-grid-done|" + (quantized ? "qboundary" : "sealed") + "|" + done);
    }

    private record Arm(String name, String selected, Consumer<GpuCommandEncoder> body) { }

    /** Whole-buffer download after poison + one invocation, including the final padded word. */
    private byte[] checkedOutput(GpuBuffer out, Case c, Consumer<GpuCommandEncoder> encode) {
        probe.run(e -> e.fill(out, c.output() == Precision.FP16 ? 0x7E007E00 : 0x7FC00000));
        probe.run(encode);
        try (var encoder = probe.device.encoder()) {
            var download = encoder.download(out);
            try (var submission = probe.device.queue().submit(encoder)) {
                assertTrue(submission.await(PerfProbeConformance.WAIT));
            }
            var data = download.bytes();
            var bb = ByteBuffer.wrap(data).order(ByteOrder.nativeOrder());
            for (int i = 0; i < c.shape().cElements(); i++) {
                if (!Float.isFinite(element(bb, c.output(), i))) throw new AssertionError("Unwritten or non-finite C[" + i + "] for " + c);
            }
            return data;
        }
    }

    private static float element(ByteBuffer data, Precision output, int i) {
        return output == Precision.FP16 ? Float.float16ToFloat(data.getShort(2 * i)) : data.getFloat(4 * i);
    }

    private void timed(Case c, List<Arm> arms, String format, int block, String oldPick, double[] checks) {
        var s = c.shape();
        var bodies = arms.stream().map(Arm::body).toList();
        var times = GpuBenchmark.counterbalanced(probe.device, bodies, PerfProbeConformance.ROUNDS, true);
        System.out.printf(Locale.ROOT, "s7-selection|%s|%d|%d|%d|%d|%s|%s|%s|%s|old=%s|candidate=%s%n",
                c.section(), s.m(), s.n(), s.k(), s.batch(), s.transposeB() ? "B^T" : "B", c.input(), c.output(), c.epiName(),
                oldPick, arms.getFirst().selected());
        var raw = new StringBuilder();
        for (int i = 0; i < arms.size(); i++) {
            Arm a = arms.get(i);
            PerfProbeConformance.print(c.section(), a.name(), s, c.input() + ">" + c.output(), a.selected(), GpuBenchmark.Stats.of(times.get(i)), checks[i]);
        }
        for (int round = 0; round < PerfProbeConformance.ROUNDS; round++) {
            var order = GpuBenchmark.lastOrders[round];
            for (int pos = 0; pos < order.length; pos++) {
                int i = order[pos];
                var a = arms.get(i);
                probe.rawProduct(raw, c.section(), c.seed(), round, pos, a.name(), GpuBenchmark.lastReps, a.selected(),
                        format, block, s, c.input().name(), c.output().name(), c.epiName(), times.get(i).get(round));
            }
        }
        BenchRaw.flush(raw);
    }

    private void dense(Case c) {
        var s = c.shape();
        var rng = new SplittableRandom(c.seed());
        var a = GemmF16Conformance.data(c.input(), (int) (GemmF16Conformance.pad4(s.aBytes(c.input())) / c.input().bytes()), rng);
        var b = GemmF16Conformance.data(c.input(), (int) (GemmF16Conformance.pad4(s.bBytes(c.input())) / c.input().bytes()), rng);
        long cbytes = GemmF16Conformance.pad4(s.cBytes(c.output()));
        var residual = c.epilogue().residual() ? GemmF16Conformance.data(Input.valueOf(c.output().name()), (int) (cbytes / c.output().bytes()), rng) : null;
        var kernels = new ArrayList<GemmF16>();
        try (var ga = probe.buffer(a.bytes().length); var gb = probe.buffer(b.bytes().length); var gc = probe.buffer(cbytes);
             var gr = residual == null ? null : probe.buffer(cbytes)) {
            probe.run(e -> {
                e.upload(ga, a.bytes()).upload(gb, b.bytes());
                if (residual != null) e.upload(gr, residual.bytes());
            });
            kernels.add(GemmF16.create(probe.device, c.input(), c.output()));
            for (Algorithm alg : Algorithm.values()) {
                if (GemmF16.supports(probe.device, alg, c.input()) && (alg != Algorithm.SKINNY || s.m() <= GemmF16.SKINNY_MAX_M))
                    kernels.add(GemmF16.create(probe.device, alg, c.input(), c.output()));
                else System.out.println("s7-unsupported|" + c + "|" + alg);
            }
            var arms = new ArrayList<Arm>();
            byte[] autoResult = null;
            double[] checks = new double[kernels.size()];
            for (var g : kernels) {
                Algorithm selected = g.algorithm(s);
                String name = arms.isEmpty() ? "AUTO" : selected.name();
                Consumer<GpuCommandEncoder> body = e -> g.encode(e, ga, gb, gc, s, c.epilogue(), null, null, gr);
                byte[] got = checkedOutput(gc, c, body);
                checks[arms.size()] = denseAccuracy(c, a, b, residual, got, selected);
                if (arms.isEmpty()) autoResult = got;
                else if (selected.name().equals(arms.getFirst().selected())) assertArrayEquals(autoResult, got, "AUTO vs forced " + selected + " " + c);
                arms.add(new Arm(name, selected.name(), body));
            }
            // LegacyDenseCosts orders candidates exactly as the production registry. Its Step 6 pick() assumes FP16.
            Algorithm old = Algorithm.TILED;
            double lowest = Double.MAX_VALUE;
            for (Algorithm alg : List.of(Algorithm.TILED, Algorithm.SIMDGROUP_MATRIX, Algorithm.SKINNY, Algorithm.SMALL)) {
                if (!GemmF16.supports(probe.device, alg, c.input()) || (alg == Algorithm.SIMDGROUP_MATRIX && c.input() == Input.FP32)
                        || (alg == Algorithm.SKINNY && !LegacyDenseCosts.skinnyApplies(s))) continue;
                double cost = switch (alg) {
                    case TILED -> LegacyDenseCosts.tiled(s);
                    case SIMDGROUP_MATRIX -> LegacyDenseCosts.simdgroup(s);
                    case SKINNY -> LegacyDenseCosts.skinny(s);
                    case SMALL -> LegacyDenseCosts.small(s);
                };
                if (cost < lowest) { lowest = cost; old = alg; }
            }
            timed(c, arms, c.input().name(), 0, old.name(), checks);
        } finally { kernels.forEach(GemmF16::close); }
    }

    /** Check every batch's corners and 64 seeded samples against the kernel-specific order or its documented bound. */
    private double denseAccuracy(Case c, GemmF16Conformance.Data a, GemmF16Conformance.Data b, GemmF16Conformance.Data residual,
            byte[] got, Algorithm selected) {
        var s = c.shape();
        var scalar = s.transposeB() ? Shape.ofTransposedB(1, 1, s.k(), 1, 0) : Shape.of(1, 1, s.k(), 1, 0);
        var bb = ByteBuffer.wrap(got).order(ByteOrder.nativeOrder());
        var r = new SplittableRandom(c.seed());
        boolean exact = selected != Algorithm.SIMDGROUP_MATRIX && (c.input().exactProducts() ||
                probe.device.capabilities().shaderFeatures().contains(GpuCapabilities.FUSED_FMA));
        double worst = 0;
        for (int z = 0; z < s.batch(); z++) {
            final int batch = z;
            for (int t = 0; t < 68; t++) {
                int i = t < 4 ? (t < 2 ? 0 : s.m() - 1) : r.nextInt(s.m());
                int j = t < 4 ? (t % 2 == 0 ? 0 : s.n() - 1) : r.nextInt(s.n());
                int idx = (int) s.cIndex(batch, i, j);
                GemmF16.Elements av = q -> a.at(s.aIndex(batch, i, (int) q));
                GemmF16.Elements bv = q -> b.at(s.bIndex(batch, (int) q, j));
                float add = residual == null ? 0 : residual.at(idx);
                float actual = element(bb, c.output(), idx);
                if (exact) {
                    // The CPU reference's lane grouping depends on B's orientation, which scalar preserves.
                    float[] ref = {0};
                    GemmF16.reference(selected, av, bv, ref, scalar, c.epilogue(), null, null, residual == null ? null : new float[]{add});
                    float expected = c.output() == Precision.FP16 ? Float.float16ToFloat(Float.floatToFloat16(ref[0])) : ref[0];
                    assertEquals(Float.floatToRawIntBits(expected), Float.floatToRawIntBits(actual), () -> c + " " + selected + " C[" + idx + "]");
                } else {
                    double sum = 0, mag = 0;
                    for (int q = 0; q < s.k(); q++) { double p = (double) av.at(q) * bv.at(q); sum += p; mag += Math.abs(p); }
                    double value = sum + add;
                    double bound = s.k() * 0x1p-24 * mag + Float.MIN_NORMAL;
                    if (residual != null) bound += 0x1p-24 * (Math.abs(value) + bound) + Float.MIN_NORMAL;
                    if (c.output() == Precision.FP16) bound += 0x1p-11 * (Math.abs(value) + bound) + 0x1p-25;
                    double ratio = Math.abs(actual - value) / bound;
                    assertTrue(ratio <= 1, () -> c + " " + selected + " C[" + idx + "] error/bound=" + ratio);
                    worst = Math.max(worst, ratio);
                }
            }
        }
        return worst;
    }

    private void quantized(Case c) {
        var s = c.shape();
        var w = new QuantizedMatrix(QuantizedMatrix.Format.Q6K, 256, s.n(), s.k());
        byte[] packed = quantize(w, new SplittableRandom(0x6b0L + s.n() + s.k()));
        var a = GemmF16Conformance.data(c.input(), (int) s.aElements(), new SplittableRandom(c.seed()));
        var weights = probe.rotating(packed, w.bytes());
        try (var ga = probe.buffer(a.bytes().length); var gc = probe.buffer(GemmF16Conformance.pad4(s.cBytes(c.output())));
             var auto = QuantizedGemm.create(probe.device, c.input(), c.output());
             var skinny = QuantizedGemm.create(probe.device, QuantizedGemm.Algorithm.SKINNY, c.input(), c.output());
             var tiled = QuantizedGemm.create(probe.device, QuantizedGemm.Algorithm.TILED, c.input(), c.output())) {
            probe.run(e -> e.upload(ga, a.bytes()));
            var arms = new ArrayList<Arm>();
            byte[] autoResult = null;
            for (var kernel : List.of(auto, skinny, tiled)) {
                var algo = kernel.algorithm(s, w);
                String name = kernel == auto ? "AUTO" : algo.name();
                byte[] got = checkedOutput(gc, c, e -> kernel.encode(e, ga, w, weights.getFirst(), gc, s));
                if (kernel == auto) autoResult = got;
                else {
                    if (algo == auto.algorithm(s, w)) assertArrayEquals(autoResult, got, "AUTO / forced selection mismatch " + c);
                    quantizedAccuracy(c, a, got, w, packed, algo);
                }
                int[] seq = {0};
                arms.add(new Arm(name, algo.name(), e -> kernel.encode(e, ga, w, weights.get(seq[0]++ % weights.size()), gc, s)));
            }
            timed(c, arms, "Q6K", 256, s.m() <= 13 ? "SKINNY" : "TILED", new double[arms.size()]);
        } finally { weights.forEach(GpuBuffer::close); }
    }

    private static byte[] quantize(QuantizedMatrix w, SplittableRandom rng) {
        float[] data = new float[w.rows() * w.cols()];
        for (int i = 0; i < data.length; i++) data[i] = (float) (0.04 * (rng.nextDouble() - 0.5));
        return w.quantize(data);
    }

    /** Full width for first, middle and last activation row of each batch, using actual packed bytes. */
    private static void quantizedAccuracy(Case c, GemmF16Conformance.Data a, byte[] got, QuantizedMatrix w, byte[] packed,
            QuantizedGemm.Algorithm algo) {
        var s = c.shape();
        var row = Shape.ofTransposedB(1, s.n(), s.k(), 1, 0);
        var bb = ByteBuffer.wrap(got).order(ByteOrder.nativeOrder());
        for (int z = 0; z < s.batch(); z++) {
            for (int i : new int[]{0, s.m() / 2, s.m() - 1}) {
                long base = s.aIndex(z, i, 0);
                GemmF16.Elements av = q -> a.at(base + q);
                int start = (int) s.cIndex(z, i, 0);
                if (c.output() == Precision.FP16) {
                    short[] ref = new short[s.n()];
                    QuantizedGemm.referenceF16(algo, av, w, packed, ref, row, Epilogue.NONE, null, null, null);
                    for (int j = 0; j < ref.length; j++)
                        if (ref[j] != bb.getShort(2 * (start + j))) throw new AssertionError(c + " " + algo + " at C[" + (start + j) + "]");
                } else {
                    float[] ref = new float[s.n()];
                    QuantizedGemm.reference(algo, av, w, packed, ref, row, Epilogue.NONE, null, null, null);
                    for (int j = 0; j < ref.length; j++)
                        if (Float.floatToRawIntBits(ref[j]) != bb.getInt(4 * (start + j))) throw new AssertionError(c + " " + algo + " at C[" + (start + j) + "]");
                }
            }
        }
    }
}

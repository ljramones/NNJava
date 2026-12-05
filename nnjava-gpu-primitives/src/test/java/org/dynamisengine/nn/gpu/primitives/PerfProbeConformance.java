package org.dynamisengine.nn.gpu.primitives;

import org.dynamisengine.gpu.kernels.Cast;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.time.Duration;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.SplittableRandom;
import java.util.function.Consumer;
import org.dynamisengine.gpu.api.compute.BufferDescriptor;
import org.dynamisengine.gpu.api.compute.BufferUsage;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.gpu.api.compute.Placement;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Algorithm;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Epilogue;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Shape;
import org.dynamisengine.nn.gpu.primitives.QuantizedMatrix.Format;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/**
 * -Dperf.probe=true (1.15 plan, Phase 0): the decisive GEMM cases on seeded inputs, with checked outputs and paired
 * timings. Each line is {@code perf|section|variant|m|n|k|batch|layout|input|selected|n|gpuMedian|gpuMin|gpuP10|gpuP90|
 * wallMedian|encodeMedian|check}, times in microseconds per product; {@code check} is the worst sampled error over a
 * loose sanity bound (4 k 2^-24 sum |a b|), which a wrong kernel or garbage input exceeds by orders of magnitude.
 * -Dperf.rounds sets the rounds per case (default 10).
 */
abstract class PerfProbeConformance {
    protected abstract GpuProvider provider();
    protected GpuDevice device;
    static final Duration WAIT = Duration.ofSeconds(120);
    static final int ROUNDS = Integer.getInteger("perf.rounds", 10);

    @BeforeEach void open() { device = provider().adapters().getFirst().open(); }
    @AfterEach void close() { device.close(); }

    GpuBuffer buffer(long bytes) {
        return device.allocate(new BufferDescriptor(Math.max(16, bytes), EnumSet.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_SOURCE,
                BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE));
    }

    void run(Consumer<GpuCommandEncoder> body) {
        try (var e = device.encoder()) {
            body.accept(e);
            try (var sub = device.queue().submit(e)) { assertTrue(sub.await(WAIT)); }
        }
    }

    float[] download(GpuBuffer b) {
        try (var e = device.encoder()) {
            var r = e.download(b);
            try (var sub = device.queue().submit(e)) { assertTrue(sub.await(WAIT)); }
            var bb = java.nio.ByteBuffer.wrap(r.bytes()).order(java.nio.ByteOrder.nativeOrder());
            float[] f = new float[r.bytes().length / 4];
            for (int i = 0; i < f.length; i++) f[i] = bb.getFloat(4 * i);
            return f;
        }
    }

    static void print(String section, String variant, Shape s, String input, String selected, GpuBenchmark.Stats t, double check) {
        System.out.printf(Locale.ROOT, "perf|%s|%s|%d|%d|%d|%d|%s|%s|%s|%d|%.3f|%.3f|%.3f|%.3f|%.3f|%.3f|%.3g%n", section, variant, s.m(), s.n(), s.k(),
                s.batch(), s.transposeB() ? "B^T" : "B", input, selected, t.n(), t.gpuMedian(), t.gpuMin(), t.gpuP10(), t.gpuP90(),
                t.wallMedian(), t.encodeMedian(), check);
    }

    /** One raw product record (1.15 step 5): times in microseconds per product, normalized by the repetitions. */
    void rawProduct(StringBuilder out, String section, long seed, int round, int order, String arm, int reps, String algorithm,
            String format, int block, Shape s, String input, String output, String epilogue, GpuBenchmark.Timing x) {
        BenchRaw.header("product", "backend|device|section|seed|round|order|arm|reps|algorithm|format|block|m|n|k|batch|layout|input|output"
                + "|epilogue|gpu_us|encode_us|wall_us");
        BenchRaw.line(out, "product", device.adapter().backend(), device.adapter().name(), section, seed, round, order, arm, reps, algorithm,
                format, block, s.m(), s.n(), s.k(), s.batch(), s.transposeB() ? "B^T" : "B", input, output, epilogue,
                x.gpuMicros(), x.encodeMicros(), x.wallMicros());
    }

    /** Worst |C - exact| / (4 k 2^-24 sum |a b|) over sampled elements of C = A B (or A B^T). */
    static double checkGemm(float[] c, GemmF16.Elements a, GemmF16.Elements b, Shape s, SplittableRandom r) {
        double worst = 0;
        for (int t = 0; t < 64; t++) {
            int i = r.nextInt(s.m()), j = r.nextInt(s.n());
            double exact = 0, mag = 0;
            for (int l = 0; l < s.k(); l++) {
                double x = a.at((long) i * s.lda() + l);
                double y = s.transposeB() ? b.at((long) j * s.ldb() + l) : b.at((long) l * s.ldb() + j);
                exact += x * y; mag += Math.abs(x * y);
            }
            double bound = 4.0 * s.k() * 0x1p-24 * mag + 1e-30;
            worst = Math.max(worst, Math.abs(c[i * s.ldc() + j] - exact) / bound);
        }
        return worst;
    }

    @Test void probe() {
        Assumptions.assumeTrue(Boolean.getBoolean("perf.probe"), "set -Dperf.probe=true");
        System.out.println("perf-device|" + device.adapter().name() + "|" + device.adapter().backend() + "|rounds=" + ROUNDS);
        String only = System.getProperty("perf.only", "gemm,selector,quant");
        if (only.contains("prefill")) prefillDequant();
        if (only.contains("gate")) prefillGate();
        if (only.contains("pad")) padExperiment();
        if (only.contains("kernelab")) kernelAb();
        if (only.contains("sentinel")) sentinel("standalone");
        if (only.contains("grid")) grid();
        if (only.equals("sealed") || only.equals("qboundary")) new SelectorBoundaryProbe(this).run(only.equals("qboundary"));
        if (only.contains("qskinny")) qskinny();
        if (only.contains("decode1")) decodeOne();
        if (only.contains("down7")) DownProjectionProbe.run(this);
        if (only.contains("route")) route();
        if (only.contains("bridge")) routeBridge();
        if (only.contains("heldout")) heldout();
        if (only.contains("gemm")) squareGemm();
        if (only.contains("selector")) selectorMisses();
        if (only.contains("quant")) quantized();
    }

    /**
     * Times AUTO and every supported forced algorithm on one shape, on seeded inputs, alternating in the same rounds
     * (so drift lands on all of them alike), after checking each one's C.
     */
    private void gemmCase(String section, Shape s, GemmF16.Input input, List<Algorithm> forced) {
        var r = new SplittableRandom(0x5eed ^ s.m() * 31L ^ s.n() * 17L ^ s.k());
        var a = GemmF16Conformance.data(input, (int) (GemmF16Conformance.pad4(s.aBytes(input)) / input.bytes()), r);
        var b = GemmF16Conformance.data(input, (int) (GemmF16Conformance.pad4(s.bBytes(input)) / input.bytes()), r);
        var kernels = new ArrayList<GemmF16>();
        try (var ga = buffer(a.bytes().length); var gb = buffer(b.bytes().length); var gc = buffer(s.cBytes())) {
            run(e -> e.upload(ga, a.bytes()).upload(gb, b.bytes()));
            var names = new ArrayList<String>();
            var selected = new ArrayList<String>();
            var auto = GemmF16.create(device, input, Precision.FP32);
            kernels.add(auto); names.add("AUTO"); selected.add(auto.algorithm(s).name());
            // 1.15 step 6: the Step 5 baseline estimator's pick for the same observation (test-only copy of its costs)
            System.out.printf(Locale.ROOT, "perf-legacy|%s|%d|%d|%d|%d|%s|%s|%s%n", section, s.m(), s.n(), s.k(), s.batch(),
                    s.transposeB() ? "B^T" : "B", LegacyDenseCosts.pick(device, s).name(), auto.algorithm(s).name());
            for (var alg : forced) {
                if (!GemmF16.supports(device, alg, input)) continue;
                if (alg == Algorithm.SKINNY && s.m() > GemmF16.SKINNY_MAX_M) continue;
                kernels.add(GemmF16.create(device, alg, input, Precision.FP32)); names.add(alg.name()); selected.add(alg.name());
            }
            var bodies = new ArrayList<Consumer<GpuCommandEncoder>>();
            double[] checks = new double[kernels.size()];
            for (int i = 0; i < kernels.size(); i++) {
                var g = kernels.get(i);
                Consumer<GpuCommandEncoder> body = e -> g.encode(e, ga, gb, gc, s);
                bodies.add(body);
                run(e -> e.fill(gc, 0x7FC00000));   // NaN, so a kernel that skips elements fails the check
                run(body);
                // 1.15 step 6: batched outputs are checked too (sampled matrices, rows and columns)
                checks[i] = s.batch() == 1 ? checkGemm(download(gc), a.elements(), b.elements(), s, new SplittableRandom(7))
                        : checkGemmBatched(download(gc), a.elements(), b.elements(), s, new SplittableRandom(7));
                assertTrue(checks[i] <= 1, section + " " + names.get(i) + " " + s + ": sampled error " + checks[i] + " of the bound");
            }
            var t = GpuBenchmark.alternating(device, bodies, ROUNDS);
            for (int i = 0; i < kernels.size(); i++)
                print(section, names.get(i), s, input.name(), selected.get(i), GpuBenchmark.Stats.of(t.get(i)), checks[i]);
            var raw = new StringBuilder();
            long seed = 0x5eed ^ s.m() * 31L ^ s.n() * 17L ^ s.k();
            for (int i = 0; i < kernels.size(); i++)
                for (int round = 0; round < ROUNDS; round++) {
                    var x = t.get(i).get(round);
                    // alternating: round r runs workload (r + j) mod size at position j
                    int order = Math.floorMod(i - round, kernels.size());
                    rawProduct(raw, section, seed, round, order, names.get(i), GpuBenchmark.lastReps, selected.get(i), "FP16", 0, s,
                            input.name(), "FP32", "NONE", x);
                }
            BenchRaw.flush(raw);
        } finally {
            kernels.forEach(GemmF16::close);
        }
    }

    /** As {@link #checkGemm} for a batch: 96 samples over the matrices (the first and last always), rows and columns. */
    static double checkGemmBatched(float[] c, GemmF16.Elements a, GemmF16.Elements b, Shape s, SplittableRandom r) {
        double worst = 0;
        for (int t = 0; t < 96; t++) {
            int z = t == 0 ? 0 : t == 1 ? s.batch() - 1 : r.nextInt(s.batch());
            int i = r.nextInt(s.m()), j = r.nextInt(s.n());
            double exact = 0, mag = 0;
            for (int l = 0; l < s.k(); l++) {
                double x = a.at(s.aIndex(z, i, l)), y = b.at(s.bIndex(z, l, j));
                exact += x * y; mag += Math.abs(x * y);
            }
            double bound = 4.0 * s.k() * 0x1p-24 * mag + 1e-30;
            double err = Math.abs(c[(int) s.cIndex(z, i, j)] - exact) / bound;
            worst = Double.isNaN(err) ? Double.POSITIVE_INFINITY : Math.max(worst, err);
        }
        return worst;
    }

    // ---- 1.15 step 6 -------------------------------------------------------------------------------------------

    private int sentinelSeq;

    /**
     * The fixed reference workload (1.15 step 6): forced TILED on 1024 x 1024 x 1024 FP16 with B transposed (compute),
     * and forced SKINNY on 1 x 4096 x 4096 FP16 B^T (a 32 MiB weight stream), FP32 C, seeded inputs, 10 alternating
     * rounds of at least 20 ms each. One raw-sentinel record per kernel: its median, p10 and p90 GPU time and median
     * wall time per product, with the bytes it reads and writes. Comparing readings across blocks shows drift
     * independently of the selector.
     */
    void sentinel(String label) {
        var r = new SplittableRandom(0x5e17);
        var compute = Shape.ofTransposedB(1024, 1024, 1024, 1, 0);
        var stream = Shape.ofTransposedB(1, 4096, 4096, 1, 0);
        short[] ah = GemmF16Conformance.halves(1024 * 1024, r), bh = GemmF16Conformance.halves(1024 * 1024, r);
        short[] xh = GemmF16Conformance.halves(4096, r), wh = GemmF16Conformance.halves(4096 * 4096, r);
        try (var tiled = GemmF16.create(device, Algorithm.TILED, GemmF16.Input.FP16, Precision.FP32);
             var skinny = GemmF16.create(device, Algorithm.SKINNY, GemmF16.Input.FP16, Precision.FP32);
             var ga = buffer(2L * ah.length); var gb = buffer(2L * bh.length); var gc = buffer(compute.cBytes());
             var gx = buffer(2L * xh.length); var gw = buffer(2L * wh.length); var gy = buffer(stream.cBytes())) {
            run(e -> e.upload(ga, GemmF16Conformance.bytes(ah)).upload(gb, GemmF16Conformance.bytes(bh))
                    .upload(gx, GemmF16Conformance.bytes(xh)).upload(gw, GemmF16Conformance.bytes(wh)));
            List<Consumer<GpuCommandEncoder>> arms = List.of(e -> tiled.encode(e, ga, gb, gc, compute), e -> skinny.encode(e, gx, gw, gy, stream));
            for (var arm : arms) run(arm);
            var t = GpuBenchmark.alternating(device, arms, 10);
            int seq = sentinelSeq++;
            BenchRaw.header("sentinel", "backend|device|label|seq|utc|kernel|shape|dtype|bytes|reps|gpu_median_us|gpu_p10_us|gpu_p90_us|wall_median_us");
            var raw = new StringBuilder();
            String[] kernels = {"TILED", "SKINNY"};
            Shape[] shapes = {compute, stream};
            for (int i = 0; i < 2; i++) {
                var st = GpuBenchmark.Stats.of(t.get(i));
                var s = shapes[i];
                BenchRaw.line(raw, "sentinel", device.adapter().backend(), device.adapter().name(), label, seq, java.time.Instant.now(), kernels[i],
                        s.m() + "x" + s.n() + "x" + s.k() + " B^T", "FP16>FP32", s.aBytes() + s.bBytes() + s.cBytes(), GpuBenchmark.lastReps,
                        st.gpuMedian(), st.gpuP10(), st.gpuP90(), st.wallMedian());
            }
            BenchRaw.flush(raw);
        }
    }

    /**
     * A dense GEMM grid from a file (1.15 step 6, section 3): {@code -Dperf.gridFile}, one case per line
     * {@code section,m,n,k,layout,batch} (layout B or B^T; '#' comments), each timed as {@link #gemmCase} (AUTO and every
     * eligible forced kernel, alternating, outputs checked first). The fixed reference workload runs at the start,
     * every {@code -Dperf.sentinelEvery} cases (default 24) and at the end. Duplicate shapes in different sections are
     * separate observations.
     */
    private void grid() {
        var path = java.nio.file.Path.of(System.getProperty("perf.gridFile"));
        List<String> lines;
        try { lines = java.nio.file.Files.readAllLines(path); } catch (java.io.IOException e) { throw new java.io.UncheckedIOException(e); }
        int every = Integer.getInteger("perf.sentinelEvery", 24), done = 0;
        var all = List.of(Algorithm.values());
        sentinel("grid-start");
        for (String line : lines) {
            line = line.strip();
            if (line.isEmpty() || line.startsWith("#") || line.startsWith("section,")) continue;
            String[] f = line.split(",");
            int m = Integer.parseInt(f[1]), n = Integer.parseInt(f[2]), k = Integer.parseInt(f[3]), batch = Integer.parseInt(f[5]);
            var s = "B^T".equals(f[4]) ? Shape.ofTransposedB(m, n, k, 1, 0) : Shape.of(m, n, k, 1, 0);
            gemmCase(f[0], batch > 1 ? s.batched(batch) : s, GemmF16.Input.FP16, all);
            if (++done % every == 0) sentinel("grid-" + done);
        }
        sentinel("grid-end");
        System.out.println("perf-grid-done|" + done);
    }

    /** One timed way to compute a logical product: its name, the kernel chain it runs, its dispatches and its body. */
    record Arm(String name, String chain, int dispatches, String family, WeightBody body) { }

    /**
     * Short-prompt exact-weight alternatives (1.15 step 6, section 4): logical products of m rows assembled from the
     * existing quantized SKINNY kernel (one batched dispatch with the packed weights shared, packed-B stride 0, or a
     * batch plus a tail dispatch on aligned buffer slices, in one encoder and submission), against public quantized
     * AUTO, forced TILED, forced SKINNY (m <= 16) and direct (unpackF16 into a scratch, then dense AUTO), FP16
     * activations and FP16 C with the role's epilogues. Weights either reused (one copy) or rotated over more than
     * 256 MiB of copies, the same rotation for every arm. Before timing, every arm's whole C (all logical rows, tail
     * boundaries) is compared bit for bit with the CPU reference of its kernel (QuantizedGemm.referenceF16 for SKINNY and
     * TILED; for direct, the scratch must equal Float.floatToFloat16 of every reconstructed weight, and C the dense
     * reference over those rounded weights where the dense kernel has one, else the sampled bound against them); guards
     * before and after C must stay NaN. The gated SiLU epilogue uses the device's exp, so it is held to the sampled bound.
     * Properties: perf.qsCases (FORMAT/block:role,...), perf.qsM, perf.qsWeights (reuse,rotate), perf.qsSeed,
     * perf.qsSection. Lines: qs-arm|... per arm, perf|qskinny|..., then raw-product rows (section qskinny:role:weights).
     */
    private void qskinny() {
        long seed = Long.getLong("perf.qsSeed", 1616);
        var cases = List.of(System.getProperty("perf.qsCases", "Q4K/256:kv,Q4/32:qo,Q8/32:qo,Q6K/256:kv,Q6K/256:qo").split(","));
        int[] ms = intList("perf.qsM", "14,15,16,17,24,31,32,33");
        var modes = List.of(System.getProperty("perf.qsWeights", "reuse,rotate").split(","));
        String section = System.getProperty("perf.qsSection", "qskinny");
        try (var auto = QuantizedGemm.create(device, GemmF16.Input.FP16, Precision.FP16);
             var skinny = QuantizedGemm.create(device, QuantizedGemm.Algorithm.SKINNY, GemmF16.Input.FP16, Precision.FP16);
             var tiled = QuantizedGemm.create(device, QuantizedGemm.Algorithm.TILED, GemmF16.Input.FP16, Precision.FP16);
             var gemm = GemmF16.create(device, GemmF16.Input.FP16, Precision.FP16); var unpack = Quantize.create(device)) {
            for (String c : cases) {
                String fb = c.split(":")[0], role = c.split(":")[1];
                Object[] spec = role(role);
                int n = (int) spec[0], k = (int) spec[1];
                String[] epis = System.getProperty("perf.qsEpilogues") != null ? System.getProperty("perf.qsEpilogues").split(",") : (String[]) spec[2];
                String[] fp = fb.split("/");
                var w = new QuantizedMatrix(Format.valueOf(fp[0]), Integer.parseInt(fp[1]), n, k);
                var r = new SplittableRandom(seed ^ role.hashCode() ^ (long) fb.hashCode() << 16);
                float[] values = new float[n * k];
                for (int i = 0; i < values.length; i++) values[i] = (float) (r.nextGaussian() * 0.02);
                byte[] packed = w.quantize(values);
                byte[] up = packed.length % 4 == 0 ? packed : java.util.Arrays.copyOf(packed, (packed.length + 3) & ~3);
                short[] w16ref = new short[n * k];
                java.util.stream.IntStream.range(0, n).parallel().forEach(j -> {
                    for (int l = 0; l < k; l++) w16ref[j * k + l] = Float.floatToFloat16(w.value(packed, j, l));
                });
                var refs = new java.util.HashMap<String, short[]>();
                try (var w16 = buffer(2L * n * k)) {
                    for (String mode : modes) {
                        var copies = "rotate".equals(mode) ? rotating(up, w.bytes()) : List.of(buffer(up.length));
                        if (!"rotate".equals(mode)) run(e -> e.upload(copies.get(0), up));
                        try {
                            boolean scratchChecked = false;
                            for (int m : ms) {
                                scratchChecked |= qsCase(section + ":" + role + ":" + mode, seed, fb, role, epis, w, packed, w16ref, copies, w16, m, n, k,
                                        auto, skinny, tiled, gemm, unpack, refs, scratchChecked);
                            }
                        } finally {
                            copies.forEach(GpuBuffer::close);
                        }
                    }
                }
            }
        }
    }

    /** The SKINNY dispatches that make a logical product of m > 16 rows: q groups of 16 batched, plus an r-row tail. */
    static List<int[]> splitPlan(int m) {
        int q = m / 16, t = m % 16;
        var plan = new ArrayList<int[]>();
        if (q > 0) plan.add(new int[] {0, 16, q});      // {first row, rows per matrix, matrices}
        if (t > 0) plan.add(new int[] {16 * q, t, 1});
        return plan;
    }

    /** c equal matrices of m / c rows in one batched dispatch, c = ceil(m / 16), when m divides evenly. */
    static List<int[]> evenPlan(int m) {
        int c = Math.ceilDiv(m, 16);
        if (c < 2 || m % c != 0) return List.of();
        return List.of(new int[] {0, m / c, c});
    }

    static String planName(List<int[]> plan) {
        var b = new StringBuilder();
        for (int[] p : plan) b.append(b.isEmpty() ? "" : "+").append(p[2] > 1 ? p[2] + "x" + p[1] : String.valueOf(p[1]));
        return b.toString();
    }

    /** Records the dispatches of a plan: each part on slices of A, C and the epilogue operands starting at its first row. */
    void encodePlan(GpuCommandEncoder e, QuantizedGemm skinny, List<int[]> plan, GpuBuffer ga, QuantizedMatrix w, GpuBuffer wb, GpuBuffer cAll,
            long cBase, GpuBuffer gate, GpuBuffer res, Epilogue epi, int n, int k) {
        for (int[] p : plan) {
            int first = p[0], rows = p[1], count = p[2];
            var part = Shape.ofTransposedB(rows, n, k, 1, 0);
            if (count > 1) part = part.withBatch(count, (long) rows * k, 0, (long) rows * n);
            long aOff = 2L * first * k, cOff = 2L * first * n, aLen = 2L * rows * count * k, cLen = 2L * rows * count * n;
            // every slice is taken from a whole buffer (C from its guarded allocation), at offsets that are multiples of 32 bytes
            GpuBuffer a = first == 0 ? ga : ga.slice(aOff, aLen), c = cAll.slice(cBase + cOff, cLen);
            GpuBuffer g = gate == null ? null : first == 0 ? gate : gate.slice(cOff, cLen);
            GpuBuffer rr = res == null ? null : first == 0 ? res : res.slice(cOff, cLen);
            skinny.encode(e, a, w, wb, c, part, epi, null, g, rr);
        }
    }

    private boolean qsCase(String section, long seed, String fb, String role, String[] epis, QuantizedMatrix w, byte[] packed, short[] w16ref,
            List<GpuBuffer> copies, GpuBuffer w16, int m, int n, int k, QuantizedGemm auto, QuantizedGemm skinny, QuantizedGemm tiled, GemmF16 gemm,
            Quantize unpack, java.util.Map<String, short[]> refs, boolean scratchChecked) {
        var s = Shape.ofTransposedB(m, n, k, 1, 0);
        var r = new SplittableRandom(seed ^ m * 1000003L ^ role.hashCode());   // the same A, gate and residual in both weight modes
        short[] ah = GemmF16Conformance.halves(m * k + (m * k & 1), r);
        short[] gh = GemmF16Conformance.halves(m * n + (m * n & 1), r), rh = GemmF16Conformance.halves(m * n + (m * n & 1), r);
        var aEl = GemmF16.Elements.fp16(ah);
        long logical = (long) m * n;
        long allHalves = 2L * GUARD + logical;
        boolean checkedScratch = false;
        try (var ga = buffer(2L * ah.length); var gg = buffer(2L * gh.length); var gres = buffer(2L * rh.length);
             var gcAll = buffer((2 * allHalves + 3) & ~3L)) {
            var gc = gcAll.slice(2L * GUARD, 2L * logical);
            run(e -> e.upload(ga, GemmF16Conformance.bytes(ah)).upload(gg, GemmF16Conformance.bytes(gh)).upload(gres, GemmF16Conformance.bytes(rh)));
            for (String epiName : epis) {
                var epi = epilogue(epiName);
                GpuBuffer gate = epi.gated() ? gg : null, res = epi.residual() ? gres : null;
                var arms = new ArrayList<Arm>();
                var autoAlg = auto.algorithm(s, w);
                arms.add(new Arm("AUTO", autoAlg.name(), 1, autoAlg.name(), (e, wb) -> auto.encode(e, ga, w, wb, gc, s, epi, null, gate, res)));
                arms.add(new Arm("TILED", "TILED", 1, "TILED", (e, wb) -> tiled.encode(e, ga, w, wb, gc, s, epi, null, gate, res)));
                if (m <= QuantizedGemm.SKINNY_MAX_M) {
                    arms.add(new Arm("SKINNY", "SKINNY", 1, "SKINNY", (e, wb) -> skinny.encode(e, ga, w, wb, gc, s, epi, null, gate, res)));
                } else {
                    var split = splitPlan(m);
                    arms.add(new Arm("SKINNY " + planName(split), "SKINNY[" + planName(split) + "]", split.size(), "SKINNY",
                            (e, wb) -> encodePlan(e, skinny, split, ga, w, wb, gcAll, 2L * GUARD, gate, res, epi, n, k)));
                    var even = evenPlan(m);
                    if (!even.isEmpty() && !planName(even).equals(planName(split)))
                        arms.add(new Arm("SKINNY " + planName(even), "SKINNY[" + planName(even) + "]", 1, "SKINNY",
                                (e, wb) -> encodePlan(e, skinny, even, ga, w, wb, gcAll, 2L * GUARD, gate, res, epi, n, k)));
                }
                var denseAlg = gemm.algorithm(s);
                arms.add(new Arm("direct", "UNPACK16+" + denseAlg.name(), 2, "direct", (e, wb) -> {
                    unpack.unpackF16(e, w, wb, w16);
                    gemm.encode(e, ga, w16, gc, s, epi, null, gate, res);
                }));
                // checks: whole C against the kernel's reference, guards before and after C
                for (var arm : arms) {
                    run(e -> e.fill(gcAll, 0x7E007E00));
                    run(e -> arm.body().accept(e, copies.get(0)));
                    short[] all = halves16(gcAll);
                    String what = section + " " + fb + " " + role + ":" + epiName + " " + arm.name() + " m=" + m;
                    for (int g = 0; g < GUARD; g++) {
                        assertEquals(NAN16, all[g], what + ": guard before C written at " + g);
                        assertEquals(NAN16, all[(int) (GUARD + logical) + g], what + ": guard after C written at " + g);
                    }
                    short[] c = java.util.Arrays.copyOfRange(all, GUARD, (int) (GUARD + logical));
                    String how;
                    if (arm.family().equals("direct")) {
                        if (!scratchChecked && !checkedScratch) {
                            short[] got = halves16(w16);
                            for (int x = 0; x < w16ref.length; x++)
                                if (got[x] != w16ref[x]) throw new AssertionError(what + ": scratch half " + x + " is " + got[x] + ", Float.floatToFloat16 gives " + w16ref[x]);
                            checkedScratch = true;
                        }
                        boolean exactDense = epi.exact() && (denseAlg == Algorithm.TILED || denseAlg == Algorithm.SMALL || denseAlg == Algorithm.SKINNY);
                        if (exactDense) {
                            short[] ref = refs.computeIfAbsent("dense/" + denseAlg + "/" + m + "/" + epiName, x -> denseRef(denseAlg, ah, w16ref, rh, gh, s, epi));
                            how = "dense " + denseAlg + " reference over the rounded weights, bit for bit: " + diff(c, ref, what);
                        } else {
                            double err = checkHalfRounded(c, aEl, w16ref, s, epi, gh, rh, new SplittableRandom(seed + m));
                            assertTrue(err <= 1, what + ": sampled error " + err + " of the bound over the rounded weights");
                            how = "sampled bound over the rounded weights " + String.format(Locale.ROOT, "%.3g", err);
                        }
                    } else {
                        var alg = arm.family().equals("TILED") ? QuantizedGemm.Algorithm.TILED : QuantizedGemm.Algorithm.SKINNY;
                        if (epi.exact()) {
                            short[] ref = refs.computeIfAbsent(alg + "/" + m + "/" + epiName, x -> quantRef(alg, ah, w, packed, rh, gh, s, epi));
                            how = alg + " reference, bit for bit: " + diff(c, ref, what);
                        } else {
                            double err = checkHalf(c, aEl, w, packed, s, epi, gh, rh, new SplittableRandom(seed + m));
                            assertTrue(err <= 1, what + ": sampled error " + err + " of the bound");
                            how = "sampled bound " + String.format(Locale.ROOT, "%.3g", err);
                        }
                    }
                    System.out.printf(Locale.ROOT, "qs-arm|%s|%s|%s|%s|%d|%s|%s|%d|%s%n", section, fb, role, epiName, m, arm.name(), arm.chain(),
                            arm.dispatches(), how);
                }
                var counters = new int[arms.size()];
                var bodies = new ArrayList<Consumer<GpuCommandEncoder>>();
                for (int i = 0; i < arms.size(); i++) {
                    int idx = i;
                    bodies.add(e -> arms.get(idx).body().accept(e, copies.get(counters[idx]++ % copies.size())));
                }
                var t = GpuBenchmark.counterbalanced(device, bodies, ROUNDS, true);
                String variant = fb + " " + role + ":" + epiName + " ";
                for (int i = 0; i < arms.size(); i++)
                    print(section, variant + arms.get(i).name(), s, "FP16>FP16", arms.get(i).chain(), GpuBenchmark.Stats.of(t.get(i)), 0);
                var raw = new StringBuilder();
                String[] fp = fb.split("/");
                for (int round = 0; round < ROUNDS; round++) {
                    int[] order = GpuBenchmark.lastOrders[round];
                    for (int pos = 0; pos < order.length; pos++) {
                        int i = order[pos];
                        rawProduct(raw, section, seed, round, pos, arms.get(i).name(), GpuBenchmark.lastReps, arms.get(i).chain(), fp[0],
                                Integer.parseInt(fp[1]), s, "FP16", "FP16", epiName, t.get(i).get(round));
                    }
                }
                BenchRaw.flush(raw);
            }
        }
        return checkedScratch;
    }

    /** "0 of N differ", or an AssertionError naming the first differing element. */
    static String diff(short[] got, short[] want, String what) {
        for (int x = 0; x < want.length; x++)
            if (got[x] != want[x]) throw new AssertionError(what + ": C half " + x + " is " + got[x] + ", the reference gives " + want[x]);
        return "0 of " + want.length + " differ";
    }

    /** QuantizedGemm.referenceF16, row by row in parallel (each row depends only on its row of A and of the operands). */
    static short[] quantRef(QuantizedGemm.Algorithm alg, short[] ah, QuantizedMatrix w, byte[] packed, short[] rh, short[] gh, Shape s, Epilogue epi) {
        int m = s.m(), n = s.n(), k = s.k();
        short[] out = new short[m * n];
        java.util.stream.IntStream.range(0, m).parallel().forEach(i -> {
            var row = Shape.ofTransposedB(1, n, k, 1, 0);
            short[] c = new short[n];
            short[] a = java.util.Arrays.copyOfRange(ah, i * k, i * k + k);
            QuantizedGemm.referenceF16(alg, GemmF16.Elements.fp16(a), w, packed, c, row, epi, null,
                    epi.gated() ? java.util.Arrays.copyOfRange(gh, i * n, i * n + n) : null, epi.residual() ? java.util.Arrays.copyOfRange(rh, i * n, i * n + n) : null);
            System.arraycopy(c, 0, out, i * n, n);
        });
        return out;
    }

    /** GemmF16.referenceF16 over the rounded weights, row by row in parallel. */
    static short[] denseRef(Algorithm alg, short[] ah, short[] w16, short[] rh, short[] gh, Shape s, Epilogue epi) {
        int m = s.m(), n = s.n(), k = s.k();
        short[] out = new short[m * n];
        var b = GemmF16.Elements.fp16(w16);
        java.util.stream.IntStream.range(0, m).parallel().forEach(i -> {
            var row = Shape.ofTransposedB(1, n, k, 1, 0);
            short[] c = new short[n];
            short[] a = java.util.Arrays.copyOfRange(ah, i * k, i * k + k);
            GemmF16.referenceF16(alg, GemmF16.Elements.fp16(a), b, c, row, epi, null,
                    epi.gated() ? java.util.Arrays.copyOfRange(gh, i * n, i * n + n) : null, epi.residual() ? java.util.Arrays.copyOfRange(rh, i * n, i * n + n) : null);
            System.arraycopy(c, 0, out, i * n, n);
        });
        return out;
    }

    /** As {@link #checkHalf}, against the FP16-rounded reconstructed weights (the direct path's contract). */
    static double checkHalfRounded(short[] c, GemmF16.Elements a, short[] w16, Shape s, Epilogue epi, short[] gate, short[] residual, SplittableRandom r) {
        int m = s.m(), n = s.n(), k = s.k();
        double worst = 0;
        for (int t = 0; t < 64; t++) {
            int i, j;
            if (t < 4) { i = (t & 1) == 0 ? 0 : m - 1; j = (t & 2) == 0 ? 0 : n - 1; }
            else if (t < 16) { i = t % 2 == 0 ? 0 : m - 1; j = r.nextInt(n); }
            else if (t < 28) { i = r.nextInt(m); j = t % 2 == 0 ? 0 : n - 1; }
            else { i = r.nextInt(m); j = r.nextInt(n); }
            double acc = 0, mag = 0;
            for (int l = 0; l < k; l++) {
                double x = a.at((long) i * k + l), y = Float.float16ToFloat(w16[j * k + l]);
                acc += x * y; mag += Math.abs(x * y);
            }
            double v = acc, b = 4.0 * k * 0x1p-24 * mag;
            if (epi.activation() == Epilogue.Activation.SILU) { v = v / (1 + Math.exp(-v)); b = 1.1 * b + 1e-6 * Math.abs(v); }
            if (epi.gated()) { double g = Float.float16ToFloat(gate[i * n + j]); v *= g; b *= Math.abs(g); }
            if (epi.residual()) v += Float.float16ToFloat(residual[i * n + j]);
            b += Math.abs(v) * 0x1p-11 + 0x1p-25 + 1e-30;
            double err = Math.abs(Float.float16ToFloat(c[i * n + j]) - v) / b;
            worst = Double.isNaN(err) ? Double.POSITIVE_INFINITY : Math.max(worst, err);
        }
        return worst;
    }

    /**
     * The single-token projection probe (1.15 step 6, section 5): Q4K/256 at m = 1 on the stack's four projection
     * shapes (Q/O 4096 x 4096, K/V 1024 x 4096, up/gate 14336 x 4096, down 4096 x 14336) with packed weights rotated
     * over more than 256 MiB, FP16 C with the role's epilogue, against three controls over the same rotation: a copy of
     * the packed bytes (pure streaming, read and write), the dense FP16 SKINNY GEMV over a weight matrix of the same
     * byte count (streaming plus FP16 arithmetic, no unpack), and unpackF16 of the packed bytes alone (unpack
     * arithmetic plus the FP16 write). Counterbalanced, 12 rounds. Lines: perf|decode1|..., raw-product rows, and
     * decode1|role|arm|bytes_read|bytes_written|gpu_us|GB/s.
     */
    private void decodeOne() {
        var r = new SplittableRandom(4095);
        String[] roles = {"qo", "kv", "upgate", "down"};
        try (var auto = QuantizedGemm.create(device, GemmF16.Input.FP16, Precision.FP16);
             var dense = GemmF16.create(device, Algorithm.SKINNY, GemmF16.Input.FP16, Precision.FP16); var unpack = Quantize.create(device)) {
            for (String role : roles) {
                Object[] spec = role(role);
                int n = (int) spec[0], k = (int) spec[1];
                String epiName = ((String[]) spec[2])[((String[]) spec[2]).length - 1];
                var epi = epilogue(epiName);
                var w = new QuantizedMatrix(Format.Q4K, 256, n, k);
                float[] values = new float[n * k];
                for (int i = 0; i < values.length; i++) values[i] = (float) (r.nextGaussian() * 0.02);
                byte[] packed = w.quantize(values);
                byte[] up = packed.length % 4 == 0 ? packed : java.util.Arrays.copyOf(packed, (packed.length + 3) & ~3);
                var s = Shape.ofTransposedB(1, n, k, 1, 0);
                int nEq = (int) Math.max(16, (w.bytes() / (2L * k)) / 16 * 16);   // dense rows with the packed matrix's bytes
                var sd = Shape.ofTransposedB(1, nEq, k, 1, 0);
                short[] wd = GemmF16Conformance.halves(nEq * k, r);
                var qc = rotating(up, w.bytes());
                var dc = rotating(GemmF16Conformance.bytes(wd), 2L * nEq * k);
                short[] xh = GemmF16Conformance.halves(k, r), gh = GemmF16Conformance.halves(n, r), rh = GemmF16Conformance.halves(n, r);
                try (var gx = buffer(2L * k); var gg = buffer(2L * n); var gres = buffer(2L * n); var gc = buffer(2L * n + 4); var gd = buffer(2L * nEq + 4);
                     var sink = buffer(w.bytes()); var w16 = buffer(2L * n * k)) {
                    run(e -> e.upload(gx, GemmF16Conformance.bytes(xh)).upload(gg, GemmF16Conformance.bytes(gh)).upload(gres, GemmF16Conformance.bytes(rh)));
                    GpuBuffer gate = epi.gated() ? gg : null, res = epi.residual() ? gres : null;
                    int[] ctr = new int[4];
                    List<Consumer<GpuCommandEncoder>> arms = List.of(
                            e -> auto.encode(e, gx, w, qc.get(ctr[0]++ % qc.size()), gc, s, epi, null, gate, res),
                            e -> e.copy(qc.get(ctr[1]++ % qc.size()), sink),
                            e -> dense.encode(e, gx, dc.get(ctr[2]++ % dc.size()), gd, sd),
                            e -> unpack.unpackF16(e, w, qc.get(ctr[3]++ % qc.size()), w16));
                    String[] names = {"Q4K AUTO m=1", "copy packed", "FP16 SKINNY same bytes", "unpackF16 only"};
                    String[] chain = {auto.algorithm(s, w).name(), "COPY", "SKINNY(FP16 " + nEq + "x" + k + ")", "UNPACK16"};
                    long[] read = {w.bytes(), w.bytes(), 2L * nEq * k, w.bytes()};
                    long[] written = {2L * n, w.bytes(), 2L * nEq, 2L * n * k};
                    // check the projection once outside timing
                    run(e -> e.fill(gc, 0x7E007E00));
                    run(e -> auto.encode(e, gx, w, qc.get(0), gc, s, epi, null, gate, res));
                    double err = checkHalf(java.util.Arrays.copyOf(halves16(gc), n), GemmF16.Elements.fp16(xh), w, packed, s, epi, gh, rh, new SplittableRandom(5));
                    assertTrue(err <= 1, "decode1 " + role + ": sampled error " + err);
                    var t = GpuBenchmark.counterbalanced(device, arms, 12, true);
                    var raw = new StringBuilder();
                    for (int i = 0; i < 4; i++) {
                        var st = GpuBenchmark.Stats.of(t.get(i));
                        print("decode1", role + ":" + epiName + " " + names[i], i == 2 ? sd : s, "FP16>FP16", chain[i], st, i == 0 ? err : 0);
                        System.out.printf(Locale.ROOT, "decode1|%s|%s|%s|%d|%d|%.3f|%.3f|%.1f%n", role, names[i], chain[i], read[i], written[i], st.gpuMedian(),
                                st.wallMedian(), (read[i] + written[i]) / (st.gpuMedian() * 1e3));
                    }
                    for (int round = 0; round < 12; round++) {
                        int[] order = GpuBenchmark.lastOrders[round];
                        for (int pos = 0; pos < 4; pos++) {
                            int i = order[pos];
                            rawProduct(raw, "decode1:" + role, 4095, round, pos, names[i], GpuBenchmark.lastReps, chain[i], "Q4K", 256, i == 2 ? sd : s, "FP16",
                                    "FP16", i == 2 ? "NONE" : epiName, t.get(i).get(round));
                        }
                    }
                    BenchRaw.flush(raw);
                } finally {
                    qc.forEach(GpuBuffer::close); dc.forEach(GpuBuffer::close);
                }
            }
        }
    }

    private void squareGemm() {
        var all = List.of(Algorithm.values());
        for (int n : new int[] {2048, 4096}) {
            for (var input : new GemmF16.Input[] {GemmF16.Input.FP16, GemmF16.Input.FP32, GemmF16.Input.BF16}) {
                gemmCase("gemm-square", Shape.of(n, n, n, 1, 0), input, all);
                gemmCase("gemm-square", Shape.ofTransposedB(n, n, n, 1, 0), input, all);
            }
        }
    }

    /** The two suspected selector misses and their neighbours, FP16. */
    private void selectorMisses() {
        var all = List.of(Algorithm.values());
        var shapes = new ArrayList<Shape>();
        for (int m : new int[] {4, 8, 16})
            for (int n : new int[] {8, 16, 32})
                for (int k : new int[] {2048, 4096, 8192}) {
                    shapes.add(Shape.ofTransposedB(m, n, k, 1, 0));
                    shapes.add(Shape.of(m, n, k, 1, 0));
                }
        for (int n : new int[] {512, 1024, 2048})
            for (int k : new int[] {512, 1024, 2048}) {
                shapes.add(Shape.of(1, n, k, 1, 0));
                shapes.add(Shape.ofTransposedB(1, n, k, 1, 0));
            }
        // the 1.8.0 shape sweep, to catch regressions elsewhere
        int[][] sweep = {{1, 4096, 4096, 1}, {16, 4096, 4096, 1}, {32, 4096, 4096, 1}, {64, 4096, 4096, 1}, {128, 128, 128, 1},
                {512, 512, 512, 1}, {2048, 2048, 128, 1}, {8, 8, 4096, 1}, {16, 16, 16, 4096}, {32, 32, 32, 4096}, {16, 16, 256, 512},
                {32, 32, 128, 1024}, {8, 32, 64, 2048}, {64, 64, 64, 512}, {48, 48, 48, 1024}, {32, 64, 64, 512}, {8, 300, 200, 1},
                {1, 1024, 1024, 1}, {4, 2048, 512, 1}, {16, 1024, 1024, 1}, {256, 256, 256, 1}, {96, 160, 96, 1}};
        if (!Boolean.getBoolean("perf.selectorOnlyNew")) {
            for (int[] m : sweep)
                for (boolean t : new boolean[] {false, true}) {
                    var shape = t ? Shape.ofTransposedB(m[0], m[1], m[2], 1, 0) : Shape.of(m[0], m[1], m[2], 1, 0);
                    gemmCase("sweep", m[3] > 1 ? shape.batched(m[3]) : shape, GemmF16.Input.FP16, all);
                }
        }
        // three- and five-row projections, absent from the decode grid that refitted SKINNY's ordinary-B row penalty
        for (int m : new int[] {3, 5, 6})
            for (int[] nk : new int[][] {{3456, 4096}, {4096, 4096}, {11008, 4096}})
                for (boolean t : new boolean[] {false, true})
                    gemmCase("rows-check", t ? Shape.ofTransposedB(m, nk[0], nk[1], 1, 0) : Shape.of(m, nk[0], nk[1], 1, 0), GemmF16.Input.FP16, all);
        if (Boolean.getBoolean("perf.rowsCheckOnly")) return;
        // the established large-projection decode grid (1.14.1's -Dgemm.decode=true shapes)
        for (int[] nk : new int[][] {{4096, 4096}, {11008, 4096}, {4096, 11008}})
            for (int m : new int[] {1, 2, 4, 8, 16})
                for (boolean t : new boolean[] {true, false})
                    gemmCase("decode-grid", t ? Shape.ofTransposedB(m, nk[0], nk[1], 1, 0) : Shape.of(m, nk[0], nk[1], 1, 0), GemmF16.Input.FP16, all);
        for (var s : shapes) gemmCase("selector", s, GemmF16.Input.FP16, all);
    }

    /**
     * A fair quantized comparison on one 4096 x 4096 projection: representative weights (normal values, quantized once),
     * FP16 and quantized weights both rotating through more than 256 MiB of copies, FP16 AUTO at every m, and
     * SKINNY and TILED forced at the same m for every format.
     */
    private void quantized() {
        int n = Integer.getInteger("perf.quantN", 4096), k = Integer.getInteger("perf.quantK", 4096);
        var r = new SplittableRandom(4096);
        float[] values = new float[n * k];
        for (int i = 0; i < values.length; i++) values[i] = (float) (r.nextGaussian() * 0.02);
        short[] wh = new short[n * k];
        for (int i = 0; i < wh.length; i++) wh[i] = Float.floatToFloat16(values[i]);
        var fp16W = GemmF16Conformance.bytes(wh);
        int[] ms = java.util.Arrays.stream(System.getProperty("perf.quantM", "1,2,4,8,16,32,64,512").split(",")).mapToInt(Integer::parseInt).toArray();
        var formats = List.of(System.getProperty("perf.quantFormats", "FP16,Q8,Q4,Q4M,Q4K,Q5K,Q6K").split(","));
        var acts = new java.util.HashMap<Integer, short[]>();
        for (int m : ms) acts.put(m, GemmF16Conformance.halves(m * k + (m * k & 1), r));
        // FP16 weights: AUTO at every m, over rotating copies
        var copies = formats.contains("FP16") ? rotating(fp16W, fp16W.length) : List.<GpuBuffer>of();
        try (var auto = GemmF16.create(device, GemmF16.Input.FP16, Precision.FP32)) {
            for (int m : formats.contains("FP16") ? ms : new int[0]) {
                var s = Shape.ofTransposedB(m, n, k, 1, 0);
                var aEl = GemmF16.Elements.fp16(acts.get(m));
                try (var ga = buffer(2L * acts.get(m).length); var gc = buffer(s.cBytes())) {
                    run(e -> e.upload(ga, GemmF16Conformance.bytes(acts.get(m))));
                    quantMeasure("quant-fair", "FP16 AUTO", s, auto.algorithm(s).name(), copies,
                            (e, w) -> auto.encode(e, ga, w, gc, s), gc, c -> checkGemm(c, aEl, GemmF16.Elements.fp16(wh), s, new SplittableRandom(3)));
                }
            }
        } finally { copies.forEach(GpuBuffer::close); }
        for (var w : new QuantizedMatrix[] {new QuantizedMatrix(Format.Q8, 32, n, k), new QuantizedMatrix(Format.Q4, 32, n, k),
                new QuantizedMatrix(Format.Q4M, 32, n, k), new QuantizedMatrix(Format.Q4K, 256, n, k),
                new QuantizedMatrix(Format.Q5K, 256, n, k), new QuantizedMatrix(Format.Q6K, 256, n, k)}) {
            if (!formats.contains(w.format().name())) continue;
            byte[] packed = w.quantize(values);
            var qc = rotating(packed, w.bytes());
            try (var skinny = QuantizedGemm.create(device, QuantizedGemm.Algorithm.SKINNY, GemmF16.Input.FP16, Precision.FP32);
                 var tiled = QuantizedGemm.create(device, QuantizedGemm.Algorithm.TILED, GemmF16.Input.FP16, Precision.FP32);
                 var auto = QuantizedGemm.create(device, GemmF16.Input.FP16, Precision.FP32)) {
                for (int m : ms) {
                    var s = Shape.ofTransposedB(m, n, k, 1, 0);
                    var aEl = GemmF16.Elements.fp16(acts.get(m));
                    try (var ga = buffer(2L * acts.get(m).length); var gc = buffer(s.cBytes())) {
                        run(e -> e.upload(ga, GemmF16Conformance.bytes(acts.get(m))));
                        if (m <= QuantizedGemm.SKINNY_MAX_M)
                            quantMeasure("quant-fair", w.format() + " SKINNY", s, "SKINNY", qc, (e, buf) -> skinny.encode(e, ga, w, buf, gc, s), gc,
                                    c -> checkQuant(c, aEl, w, packed, s));
                        quantMeasure("quant-fair", w.format() + " TILED", s, "TILED", qc, (e, buf) -> tiled.encode(e, ga, w, buf, gc, s), gc,
                                c -> checkQuant(c, aEl, w, packed, s));
                        quantMeasure("quant-fair", w.format() + " AUTO", s, auto.algorithm(s, w).name(), qc, (e, buf) -> auto.encode(e, ga, w, buf, gc, s), gc,
                                c -> checkQuant(c, aEl, w, packed, s));
                    }
                }
            } finally { qc.forEach(GpuBuffer::close); }
        }
    }

    /** Copies of {@code data} totalling over 256 MiB, so the system cache cannot serve repeated reads of one copy. */
    List<GpuBuffer> rotating(byte[] data, long bytes) {
        int count = (int) Math.max(2, (256L << 20) / bytes + 1);
        var out = new ArrayList<GpuBuffer>(count);
        for (int i = 0; i < count; i++) out.add(buffer(bytes));
        byte[] upload = data.length % 4 == 0 ? data : java.util.Arrays.copyOf(data, (data.length + 3) & ~3);
        for (var b : out) run(e -> e.upload(b, upload));
        return out;
    }

    /**
     * Quantized prefill through existing kernels (1.15 plan, Phase 2 experiment): unpack the packed weights to FP32
     * ({@link Quantize#unpack}), cast them to FP16 ({@link Cast}), then the FP16 GEMM with AUTO selection, timed as
     * one sequence against the current quantized TILED kernel and against the FP16 GEMM alone on the unpacked weights.
     * The FP16 rounding of each weight is a different contract from the quantized kernels'; the check is against the
     * exact dequantized weights with the loose bound.
     */
    private void prefillDequant() {
        var r = new SplittableRandom(512);
        int[][] nks = {{4096, 4096}, {14336, 4096}, {4096, 14336}};
        int[] ms = java.util.Arrays.stream(System.getProperty("perf.prefillM", "64,512,2048").split(",")).mapToInt(Integer::parseInt).toArray();
        var formats = List.of(System.getProperty("perf.prefillFormats", "Q4K,Q4,Q8,Q6K").split(","));
        try (var tiled = QuantizedGemm.create(device, QuantizedGemm.Algorithm.TILED, GemmF16.Input.FP16, Precision.FP32);
             var gemm = GemmF16.create(device, GemmF16.Input.FP16, Precision.FP32); var unpack = Quantize.create(device); var cast = Cast.create(device)) {
            for (int[] nk : nks) {
                int n = nk[0], k = nk[1];
                float[] values = new float[n * k];
                for (int i = 0; i < values.length; i++) values[i] = (float) (r.nextGaussian() * 0.02);
                try (var w32 = buffer(4L * n * k); var w16 = buffer(2L * n * k)) {
                    for (String fname : formats) {
                        var w = new QuantizedMatrix(Format.valueOf(fname), Format.valueOf(fname).kQuant() ? 256 : 32, n, k);
                        byte[] packed = w.quantize(values);
                        byte[] up = packed.length % 4 == 0 ? packed : java.util.Arrays.copyOf(packed, (packed.length + 3) & ~3);
                        try (var gw = buffer(w.bytes())) {
                            run(e -> e.upload(gw, up));
                            var view = org.dynamisengine.gpu.api.compute.kit.StridedView.contiguous((long) n * k);
                            Consumer<GpuCommandEncoder> toFp16 = e -> {
                                unpack.unpack(e, w, gw, w32);
                                cast.cast(e, Cast.Type.FP32, Cast.Type.FP16, w32, view, w16, view);
                            };
                            for (int m : ms) {
                                var s = Shape.ofTransposedB(m, n, k, 1, 0);
                                short[] ah = GemmF16Conformance.halves(m * k, r);
                                var aEl = GemmF16.Elements.fp16(ah);
                                try (var ga = buffer(2L * ah.length); var gc = buffer(s.cBytes())) {
                                    run(e -> e.upload(ga, GemmF16Conformance.bytes(ah)));
                                    var one = List.of(gw);
                                    quantMeasure("prefill-dequant", fname + " TILED", s, "TILED", one, (e, b) -> tiled.encode(e, ga, w, b, gc, s), gc,
                                            c -> checkQuant(c, aEl, w, packed, s));
                                    quantMeasure("prefill-dequant", fname + " unpack+cast+GEMM", s, "UNPACK+" + gemm.algorithm(s).name(), one,
                                            (e, b) -> { toFp16.accept(e); gemm.encode(e, ga, w16, gc, s); }, gc, c -> checkQuant(c, aEl, w, packed, s));
                                    quantMeasure("prefill-dequant", fname + " unpackF16+GEMM", s, "UNPACK16+" + gemm.algorithm(s).name(), one,
                                            (e, b) -> { unpack.unpackF16(e, w, gw, w16); gemm.encode(e, ga, w16, gc, s); }, gc, c -> checkQuant(c, aEl, w, packed, s));
                                    run(toFp16);
                                    quantMeasure("prefill-dequant", fname + " GEMM only", s, gemm.algorithm(s).name(), one,
                                            (e, b) -> gemm.encode(e, ga, w16, gc, s), gc, c -> checkQuant(c, aEl, w, packed, s));
                                    if (m == ms[0]) {
                                        quantMeasure("prefill-dequant", fname + " unpack+cast only", s, "UNPACK", one, (e, b) -> toFp16.accept(e), gc, c -> 0);
                                        quantMeasure("prefill-dequant", fname + " unpackF16 only", s, "UNPACK16", one, (e, b) -> unpack.unpackF16(e, w, gw, w16), gc, c -> 0);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /**
     * The quantized-prefill performance gate (1.15): quantized TILED, the two-pass path (unpack to FP32, cast, FP16
     * GEMM) and the direct path (unpackF16, FP16 GEMM), alternating in the same rounds so drift lands on all three,
     * around the tile boundaries. Each path's output is checked first. Lines: {@code perf|gate|<format> <path>|...}.
     */
    private void prefillGate() {
        var r = new SplittableRandom(64);
        int[][] nks = {{4096, 4096}, {14336, 4096}, {4096, 14336}};
        int[] ms = java.util.Arrays.stream(System.getProperty("perf.gateM", "17,32,48,64,96,128,256,512,2048").split(",")).mapToInt(Integer::parseInt).toArray();
        var formats = List.of(System.getProperty("perf.gateFormats", "Q4K,Q4,Q8,Q6K").split(","));
        try (var tiled = QuantizedGemm.create(device, QuantizedGemm.Algorithm.TILED, GemmF16.Input.FP16, Precision.FP32);
             var gemm = GemmF16.create(device, GemmF16.Input.FP16, Precision.FP32); var unpack = Quantize.create(device); var cast = Cast.create(device)) {
            for (int[] nk : nks) {
                int n = nk[0], k = nk[1];
                float[] values = new float[n * k];
                for (int i = 0; i < values.length; i++) values[i] = (float) (r.nextGaussian() * 0.02);
                try (var w32 = buffer(4L * n * k); var w16 = buffer(2L * n * k)) {
                    for (String fname : formats) {
                        var format = Format.valueOf(fname);
                        var w = new QuantizedMatrix(format, format.kQuant() ? 256 : 32, n, k);
                        byte[] packed = w.quantize(values);
                        byte[] up = packed.length % 4 == 0 ? packed : java.util.Arrays.copyOf(packed, (packed.length + 3) & ~3);
                        try (var gw = buffer(w.bytes())) {
                            run(e -> e.upload(gw, up));
                            var view = org.dynamisengine.gpu.api.compute.kit.StridedView.contiguous((long) n * k);
                            for (int m : ms) {
                                var s = Shape.ofTransposedB(m, n, k, 1, 0);
                                short[] ah = GemmF16Conformance.halves(m * k + (m * k & 1), r);
                                var aEl = GemmF16.Elements.fp16(ah);
                                try (var ga = buffer(2L * ah.length); var gc = buffer(s.cBytes())) {
                                    run(e -> e.upload(ga, GemmF16Conformance.bytes(ah)));
                                    List<Consumer<GpuCommandEncoder>> paths = List.of(
                                            e -> tiled.encode(e, ga, w, gw, gc, s),
                                            e -> { unpack.unpack(e, w, gw, w32); cast.cast(e, Cast.Type.FP32, Cast.Type.FP16, w32, view, w16, view); gemm.encode(e, ga, w16, gc, s); },
                                            e -> { unpack.unpackF16(e, w, gw, w16); gemm.encode(e, ga, w16, gc, s); });
                                    String[] names = {"TILED", "two-pass", "direct"};
                                    double[] checks = new double[3];
                                    for (int i = 0; i < 3; i++) {
                                        var body = paths.get(i);
                                        run(e -> e.fill(gc, 0x7FC00000));
                                        run(body);
                                        checks[i] = checkQuant(download(gc), aEl, w, packed, s);
                                        assertTrue(checks[i] <= 1, "gate " + fname + " " + names[i] + " " + s + ": " + checks[i]);
                                    }
                                    var t = GpuBenchmark.alternating(device, paths, ROUNDS);
                                    String sel = gemm.algorithm(s).name();
                                    for (int i = 0; i < 3; i++)
                                        print("gate", fname + " " + names[i], s, "FP16", i == 0 ? "TILED" : (i == 1 ? "UNPACK+CAST+" : "UNPACK16+") + sel,
                                                GpuBenchmark.Stats.of(t.get(i)), checks[i]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /**
     * The partial-row-tile experiment (1.15 step 3 review, item 1): how much the matrix kernel's interior path is worth
     * at m that is not a multiple of its 64-row tile. FP16 A and resident FP16 W (n x k, B transposed), FP32 C. Four
     * arms alternate in the same rounds: the matrix kernel at m rows; the same product physically padded to the next
     * multiple of 64 (zero rows in A), product only; the padded product including copying A in and C's m rows out; and
     * dense AUTO at m. Before timing, each arm's logical C is checked on sampled elements and the guard words after
     * C's m rows must be untouched. Lines: {@code perf|pad|<arm>|...}.
     */
    private void padExperiment() {
        var r = new SplittableRandom(127);
        int[][] nks = {{4096, 4096}, {14336, 4096}, {4096, 14336}};
        int[] ms = java.util.Arrays.stream(System.getProperty("perf.padM", "17,32,48,63,65,96,112,127").split(",")).mapToInt(Integer::parseInt).toArray();
        int guard = 64;
        try (var matrix = GemmF16.create(device, Algorithm.SIMDGROUP_MATRIX, GemmF16.Input.FP16, Precision.FP32);
             var auto = GemmF16.create(device, GemmF16.Input.FP16, Precision.FP32); var cast = Cast.create(device)) {
            for (int[] nk : nks) {
                int n = nk[0], k = nk[1];
                short[] wh = GemmF16Conformance.halves(n * k, r);
                var wEl = GemmF16.Elements.fp16(wh);
                try (var gw = buffer(2L * n * k)) {
                    run(e -> e.upload(gw, GemmF16Conformance.bytes(wh)));
                    for (int m : ms) {
                        int mp = Math.ceilDiv(m, 64) * 64;
                        var s = Shape.ofTransposedB(m, n, k, 1, 0);
                        var sp = Shape.ofTransposedB(mp, n, k, 1, 0);
                        short[] ah = GemmF16Conformance.halves(m * k, r);
                        short[] apad = java.util.Arrays.copyOf(ah, mp * k);   // the added rows are zero
                        var aEl = GemmF16.Elements.fp16(ah);
                        try (var ga = buffer(2L * m * k); var gap = buffer(2L * mp * k); var gc = buffer(4L * (m * n + guard));
                             var gcp = buffer(4L * mp * n)) {
                            run(e -> e.upload(ga, GemmF16Conformance.bytes(ah)).upload(gap, GemmF16Conformance.bytes(apad)));
                            var aView = org.dynamisengine.gpu.api.compute.kit.StridedView.contiguous((long) m * k);
                            var cView = org.dynamisengine.gpu.api.compute.kit.StridedView.contiguous((long) m * n);
                            List<Consumer<GpuCommandEncoder>> arms = List.of(
                                    e -> matrix.encode(e, ga, gw, gc, s),
                                    e -> matrix.encode(e, gap, gw, gcp, sp),
                                    e -> {
                                        cast.cast(e, Cast.Type.FP16, Cast.Type.FP16, ga, aView, gap, aView);
                                        matrix.encode(e, gap, gw, gcp, sp);
                                        cast.cast(e, Cast.Type.FP32, Cast.Type.FP32, gcp, cView, gc, cView);
                                    },
                                    e -> auto.encode(e, ga, gw, gc, s));
                            String[] names = {"matrix at m", "padded product", "padded with copies", "dense AUTO"};
                            double[] checks = new double[4];
                            for (int i = 0; i < 4; i++) {
                                var arm = arms.get(i);
                                run(e -> e.fill(gc, 0x7FC00000).fill(gcp, 0x7FC00000));
                                run(arm);
                                float[] out = download(i == 1 ? gcp : gc);
                                checks[i] = checkGemm(out, aEl, wEl, s, new SplittableRandom(9));
                                assertTrue(checks[i] <= 1, "pad " + names[i] + " " + s + ": sampled error " + checks[i]);
                                if (i != 1) for (int g = 0; g < guard; g++)
                                    assertTrue(Float.isNaN(out[m * n + g]), "pad " + names[i] + " " + s + ": guard word " + g + " written");
                            }
                            var t = GpuBenchmark.alternating(device, arms, ROUNDS);
                            for (int i = 0; i < 4; i++)
                                print("pad", names[i], s, "FP16", i == 3 ? auto.algorithm(s).name() : "SIMDGROUP_MATRIX", GpuBenchmark.Stats.of(t.get(i)), checks[i]);
                        }
                    }
                }
            }
        }
    }

    /**
     * Two versions of the matrix kernel's source ({@code -Dperf.kernelA}, {@code -Dperf.kernelB}: MSL files), timed in the
     * same alternating rounds on the projection shapes, after checking that their C is bit for bit the same.
     */
    private void kernelAb() {
        var paths = List.of(System.getProperty("perf.kernelA"), System.getProperty("perf.kernelB"));
        int[] ms = java.util.Arrays.stream(System.getProperty("perf.abM", "32,64,127,128,512").split(",")).mapToInt(Integer::parseInt).toArray();
        int[][] nks = {{4096, 4096}, {14336, 4096}, {4096, 14336}};
        var kernels = new ArrayList<GemmF16>();
        var names = new ArrayList<String>();
        try {
            for (int i = 0; i < 2; i++) {
                var path = java.nio.file.Path.of(paths.get(i));
                byte[] source;
                try { source = java.nio.file.Files.readAllBytes(path); } catch (java.io.IOException e) { throw new java.io.UncheckedIOException(e); }
                kernels.add(GemmF16.createSimdgroup(device, source, "ab" + i, GemmF16.Input.FP16, Precision.FP32));
                names.add(path.getFileName().toString().replace(".metal", ""));
            }
            var r = new SplittableRandom(131);
            for (int[] nk : nks) {
                int n = nk[0], k = nk[1];
                short[] wh = GemmF16Conformance.halves(n * k, r);
                try (var gw = buffer(2L * n * k)) {
                    run(e -> e.upload(gw, GemmF16Conformance.bytes(wh)));
                    for (int m : ms) {
                        short[] ah = GemmF16Conformance.halves(m * k, r);
                        for (boolean transB : new boolean[] {true, false}) {
                            var s = transB ? Shape.ofTransposedB(m, n, k, 1, 0) : Shape.of(m, n, k, 1, 0);
                            try (var ga = buffer(2L * m * k); var c0 = buffer(4L * m * n); var c1 = buffer(4L * m * n)) {
                                run(e -> e.upload(ga, GemmF16Conformance.bytes(ah)));
                                var cs = List.of(c0, c1);
                                List<Consumer<GpuCommandEncoder>> arms = new ArrayList<>();
                                for (int i = 0; i < 2; i++) {
                                    var g = kernels.get(i); var c = cs.get(i);
                                    arms.add(e -> g.encode(e, ga, gw, c, s));
                                }
                                run(e -> e.fill(c0, 0x7FC00000).fill(c1, 0x7FC00000));
                                run(arms.get(0)); run(arms.get(1));
                                float[] x = download(c0), y = download(c1);
                                int differ = 0;
                                for (int j = 0; j < x.length; j++) if (Float.floatToRawIntBits(x[j]) != Float.floatToRawIntBits(y[j])) differ++;
                                assertEquals(0, differ, "kernel A/B " + s + ": elements that differ");
                                var t = GpuBenchmark.alternating(device, arms, ROUNDS);
                                for (int i = 0; i < 2; i++)
                                    print("kernel-ab", names.get(i), s, "FP16", "SIMDGROUP_MATRIX", GpuBenchmark.Stats.of(t.get(i)), 0);
                            }
                        }
                    }
                }
            }
        } finally {
            kernels.forEach(GemmF16::close);
        }
    }

    static int[] intList(String property, String fallback) {
        return java.util.Arrays.stream(System.getProperty(property, fallback).split(",")).mapToInt(Integer::parseInt).toArray();
    }

    short[] halves16(GpuBuffer b) {
        try (var e = device.encoder()) {
            var r = e.download(b);
            try (var sub = device.queue().submit(e)) { assertTrue(sub.await(WAIT)); }
            var bb = java.nio.ByteBuffer.wrap(r.bytes()).order(java.nio.ByteOrder.nativeOrder());
            short[] h = new short[r.bytes().length / 2];
            for (int i = 0; i < h.length; i++) h[i] = bb.getShort(2 * i);
            return h;
        }
    }

    static final int GUARD = 64;   // halves after C that a product must not write
    static final short NAN16 = 0x7E00;

    /**
     * Worst sampled error of an FP16 C = epilogue(A W^T) against the exact dequantized W, over a sanity bound: the loose
     * accumulation bound 4 k 2^-24 sum |a w| (which also covers rounding W to FP16 for k >= 512), carried through SiLU
     * (Lipschitz 1.1) and the gate, plus the final rounding to FP16. The corners and the first and last rows and columns
     * are always sampled. Infinite for a NaN.
     */
    static double checkHalf(short[] c, GemmF16.Elements a, QuantizedMatrix w, byte[] packed, Shape s, Epilogue epi, short[] gate,
            short[] residual, SplittableRandom r) {
        int m = s.m(), n = s.n(), k = s.k();
        double worst = 0;
        for (int t = 0; t < 40; t++) {
            int i, j;
            if (t < 4) { i = (t & 1) == 0 ? 0 : m - 1; j = (t & 2) == 0 ? 0 : n - 1; }
            else if (t < 12) { i = t % 2 == 0 ? 0 : m - 1; j = r.nextInt(n); }
            else if (t < 20) { i = r.nextInt(m); j = t % 2 == 0 ? 0 : n - 1; }
            else { i = r.nextInt(m); j = r.nextInt(n); }
            double acc = 0, mag = 0;
            for (int l = 0; l < k; l++) {
                double x = a.at((long) i * k + l), y = w.value(packed, j, l);
                acc += x * y; mag += Math.abs(x * y);
            }
            double v = acc, b = 4.0 * k * 0x1p-24 * mag;
            if (epi.activation() == Epilogue.Activation.SILU) { v = v / (1 + Math.exp(-v)); b = 1.1 * b + 1e-6 * Math.abs(v); }
            if (epi.gated()) { double g = Float.float16ToFloat(gate[i * n + j]); v *= g; b *= Math.abs(g); }
            if (epi.residual()) v += Float.float16ToFloat(residual[i * n + j]);
            b += Math.abs(v) * 0x1p-11 + 0x1p-25 + 1e-30;
            double got = Float.float16ToFloat(c[i * n + j]);
            double err = Math.abs(got - v) / b;
            worst = Double.isNaN(err) ? Double.POSITIVE_INFINITY : Math.max(worst, err);
        }
        return worst;
    }

    static Epilogue epilogue(String name) {
        return switch (name) {
            case "NONE" -> Epilogue.NONE;
            case "RESIDUAL" -> Epilogue.NONE.withResidual();
            case "SILU_GATE" -> Epilogue.NONE.withActivation(Epilogue.Activation.SILU).withGate();
            default -> throw new IllegalArgumentException(name);
        };
    }

    /** The production projection roles: n, k and their epilogues (1.15 step 5 plan, section 4). */
    static Object[] role(String role) {
        return switch (role) {
            case "qo" -> new Object[] {4096, 4096, new String[] {"NONE", "RESIDUAL"}};
            case "kv" -> new Object[] {1024, 4096, new String[] {"NONE"}};
            case "upgate" -> new Object[] {14336, 4096, new String[] {"NONE", "SILU_GATE"}};
            case "down" -> new Object[] {4096, 14336, new String[] {"RESIDUAL"}};
            default -> throw new IllegalArgumentException("role " + role);
        };
    }

    /**
     * Routing discovery (1.15 step 5): the current public QuantizedGemm AUTO against the direct path (unpackF16 into a
     * preallocated FP16 scratch, then GemmF16 AUTO), FP16 activations and FP16 C with the stack's epilogues, on the
     * production projection shapes; at m <= 16 forced SKINNY and TILED too. Every arm is checked (sampled elements
     * including the corners and edges, and the guard after C) before the arms run counterbalanced in the same rounds,
     * on identical packed bytes. The direct path is a test-harness candidate, not public API.
     * Properties: perf.routeFormats (FORMAT/block), perf.routeM, perf.routeRoles (qo, kv, upgate, down), perf.routeSeed,
     * perf.routeSection. Lines: perf|route|FORMAT/block role:epilogue arm|..., input FP16>FP16, then raw-product rows.
     */
    private void route() {
        long seed = Long.getLong("perf.routeSeed", 1515);
        var formats = List.of(System.getProperty("perf.routeFormats", "Q4K/256,Q4M/32,Q4M/128,Q5K/256,Q6K/256,Q4/32,Q8/32").split(","));
        int[] ms = intList("perf.routeM", "16,17,32,63,64,65,127,128");
        var roles = List.of(System.getProperty("perf.routeRoles", "qo,kv,upgate,down").split(","));
        String section = System.getProperty("perf.routeSection", "route");
        try (var auto = QuantizedGemm.create(device, GemmF16.Input.FP16, Precision.FP16);
             var skinny = QuantizedGemm.create(device, QuantizedGemm.Algorithm.SKINNY, GemmF16.Input.FP16, Precision.FP16);
             var tiled = QuantizedGemm.create(device, QuantizedGemm.Algorithm.TILED, GemmF16.Input.FP16, Precision.FP16);
             var gemm = GemmF16.create(device, GemmF16.Input.FP16, Precision.FP16); var unpack = Quantize.create(device)) {
            for (String role : roles) {
                Object[] spec = role(role);
                int n = (int) spec[0], k = (int) spec[1];
                String[] epis = (String[]) spec[2];
                var r = new SplittableRandom(seed ^ role.hashCode());
                float[] values = new float[n * k];
                for (int i = 0; i < values.length; i++) values[i] = (float) (r.nextGaussian() * 0.02);
                try (var w16 = buffer(2L * n * k)) {
                    for (String fb : formats) {
                        String[] fp = fb.split("/");
                        var format = Format.valueOf(fp[0]);
                        int block = Integer.parseInt(fp[1]);
                        QuantizedMatrix w;
                        byte[] packed;
                        try {
                            w = new QuantizedMatrix(format, block, n, k);
                            packed = w.quantize(values);
                        } catch (RuntimeException ex) {
                            System.out.println("perf-unsupported|" + section + "|" + fb + "|" + role + "|all|" + ex.getMessage());
                            continue;
                        }
                        byte[] up = packed.length % 4 == 0 ? packed : java.util.Arrays.copyOf(packed, (packed.length + 3) & ~3);
                        try (var gw = buffer(up.length)) {
                            run(e -> e.upload(gw, up));
                            for (int m : ms) routeCase(section, seed, fb, role, epis, w, packed, gw, w16, m, n, k, r, auto, skinny, tiled, gemm, unpack);
                        }
                    }
                }
            }
        }
    }

    private void routeCase(String section, long seed, String fb, String role, String[] epis, QuantizedMatrix w, byte[] packed, GpuBuffer gw,
            GpuBuffer w16, int m, int n, int k, SplittableRandom r, QuantizedGemm auto, QuantizedGemm skinny, QuantizedGemm tiled, GemmF16 gemm,
            Quantize unpack) {
        var s = Shape.ofTransposedB(m, n, k, 1, 0);
        short[] ah = GemmF16Conformance.halves(m * k + (m * k & 1), r);
        short[] gh = GemmF16Conformance.halves(m * n + (m * n & 1), r), rh = GemmF16Conformance.halves(m * n + (m * n & 1), r);
        var aEl = GemmF16.Elements.fp16(ah);
        long cHalves = (long) m * n + GUARD;
        try (var ga = buffer(2L * ah.length); var gg = buffer(2L * gh.length); var gres = buffer(2L * rh.length);
             var gc = buffer((2 * cHalves + 3) & ~3L)) {
            run(e -> e.upload(ga, GemmF16Conformance.bytes(ah)).upload(gg, GemmF16Conformance.bytes(gh)).upload(gres, GemmF16Conformance.bytes(rh)));
            for (String epiName : epis) {
                var epi = epilogue(epiName);
                GpuBuffer gate = epi.gated() ? gg : null, res = epi.residual() ? gres : null;
                var names = new ArrayList<String>();
                var selected = new ArrayList<String>();
                var bodies = new ArrayList<Consumer<GpuCommandEncoder>>();
                names.add("AUTO"); selected.add(auto.algorithm(s, w).name());
                bodies.add(e -> auto.encode(e, ga, w, gw, gc, s, epi, null, gate, res));
                names.add("direct"); selected.add("UNPACK16+" + gemm.algorithm(s).name());
                bodies.add(e -> { unpack.unpackF16(e, w, gw, w16); gemm.encode(e, ga, w16, gc, s, epi, null, gate, res); });
                if (m <= GemmF16.SKINNY_MAX_M) {
                    names.add("SKINNY"); selected.add("SKINNY");
                    bodies.add(e -> skinny.encode(e, ga, w, gw, gc, s, epi, null, gate, res));
                    names.add("TILED"); selected.add("TILED");
                    bodies.add(e -> tiled.encode(e, ga, w, gw, gc, s, epi, null, gate, res));
                }
                double[] checks = new double[bodies.size()];
                for (int i = 0; i < bodies.size(); i++) {
                    var body = bodies.get(i);
                    run(e -> e.fill(gc, 0x7E007E00));   // FP16 NaNs: a skipped element fails the check
                    run(body);
                    short[] c = halves16(gc);
                    checks[i] = checkHalf(c, aEl, w, packed, s, epi, gh, rh, new SplittableRandom(seed + m));
                    String what = section + " " + fb + " " + role + ":" + epiName + " " + names.get(i) + " m=" + m;
                    assertTrue(checks[i] <= 1, what + ": sampled error " + checks[i] + " of the bound");
                    for (long g = (long) m * n; g < cHalves; g++) assertEquals(NAN16, c[(int) g], what + ": guard half " + g + " written");
                }
                var t = GpuBenchmark.counterbalanced(device, bodies, ROUNDS, true);
                String variant = fb + " " + role + ":" + epiName + " ";
                for (int i = 0; i < bodies.size(); i++)
                    print(section, variant + names.get(i), s, "FP16>FP16", selected.get(i), GpuBenchmark.Stats.of(t.get(i)), checks[i]);
                var raw = new StringBuilder();
                String[] fp = fb.split("/");
                for (int round = 0; round < ROUNDS; round++) {
                    int[] order = GpuBenchmark.lastOrders[round];
                    for (int pos = 0; pos < order.length; pos++) {
                        int i = order[pos];
                        rawProduct(raw, section + ":" + role, seed, round, pos, names.get(i), GpuBenchmark.lastReps, selected.get(i), fp[0],
                                Integer.parseInt(fp[1]), s, "FP16", "FP16", epiName, t.get(i).get(round));
                    }
                }
                BenchRaw.flush(raw);
            }
        }
    }

    /**
     * The bridge to step 4's gate (1.15 step 5): FP32 C, no epilogue, quantized AUTO against direct, counterbalanced, on
     * the gate's three shapes. Lines: perf|route-bridge|FORMAT/block shape arm|...
     */
    private void routeBridge() {
        long seed = Long.getLong("perf.routeSeed", 1515);
        var formats = List.of(System.getProperty("perf.bridgeFormats", "Q4K/256,Q4/32").split(","));
        int[] ms = intList("perf.bridgeM", "17,64,127");
        int[][] nks = {{4096, 4096}, {14336, 4096}, {4096, 14336}};
        try (var auto = QuantizedGemm.create(device, GemmF16.Input.FP16, Precision.FP32);
             var gemm = GemmF16.create(device, GemmF16.Input.FP16, Precision.FP32); var unpack = Quantize.create(device)) {
            for (int[] nk : nks) {
                int n = nk[0], k = nk[1];
                var r = new SplittableRandom(seed ^ n * 31L ^ k);
                float[] values = new float[n * k];
                for (int i = 0; i < values.length; i++) values[i] = (float) (r.nextGaussian() * 0.02);
                try (var w16 = buffer(2L * n * k)) {
                    for (String fb : formats) {
                        String[] fp = fb.split("/");
                        var w = new QuantizedMatrix(Format.valueOf(fp[0]), Integer.parseInt(fp[1]), n, k);
                        byte[] packed = w.quantize(values);
                        byte[] up = packed.length % 4 == 0 ? packed : java.util.Arrays.copyOf(packed, (packed.length + 3) & ~3);
                        try (var gw = buffer(up.length)) {
                            run(e -> e.upload(gw, up));
                            for (int m : ms) {
                                var s = Shape.ofTransposedB(m, n, k, 1, 0);
                                short[] ah = GemmF16Conformance.halves(m * k + (m * k & 1), r);
                                var aEl = GemmF16.Elements.fp16(ah);
                                try (var ga = buffer(2L * ah.length); var gc = buffer(s.cBytes())) {
                                    run(e -> e.upload(ga, GemmF16Conformance.bytes(ah)));
                                    List<Consumer<GpuCommandEncoder>> bodies = List.of(e -> auto.encode(e, ga, w, gw, gc, s),
                                            e -> { unpack.unpackF16(e, w, gw, w16); gemm.encode(e, ga, w16, gc, s); });
                                    String[] names = {"AUTO", "direct"};
                                    String[] selected = {auto.algorithm(s, w).name(), "UNPACK16+" + gemm.algorithm(s).name()};
                                    double[] checks = new double[2];
                                    for (int i = 0; i < 2; i++) {
                                        var body = bodies.get(i);
                                        run(e -> e.fill(gc, 0x7FC00000));
                                        run(body);
                                        checks[i] = checkQuant(download(gc), aEl, w, packed, s);
                                        assertTrue(checks[i] <= 1, "bridge " + fb + " " + names[i] + " " + s + ": " + checks[i]);
                                    }
                                    var t = GpuBenchmark.counterbalanced(device, bodies, ROUNDS, true);
                                    var raw = new StringBuilder();
                                    for (int i = 0; i < 2; i++) print("route-bridge", fb + " " + n + "x" + k + " " + names[i], s, "FP16>FP32", selected[i],
                                            GpuBenchmark.Stats.of(t.get(i)), checks[i]);
                                    for (int round = 0; round < ROUNDS; round++) {
                                        int[] order = GpuBenchmark.lastOrders[round];
                                        for (int pos = 0; pos < 2; pos++)
                                            rawProduct(raw, "route-bridge", seed, round, pos, names[order[pos]], GpuBenchmark.lastReps, selected[order[pos]],
                                                    fp[0], Integer.parseInt(fp[1]), s, "FP16", "FP32", "NONE", t.get(order[pos]).get(round));
                                    }
                                    BenchRaw.flush(raw);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /**
     * The dense selector's held-out generalization set (1.15 step 5): 31, 32 and 33 column groups (N = 496, 512, 528
     * with B^T; 1984, 2048, 2112 with B), M = 1, 3, 8, 16, two long K. Not used for fitting. Lines: perf|heldout|...
     */
    private void heldout() {
        var all = List.of(Algorithm.values());
        int[] ms = intList("perf.heldoutM", "1,3,8,16");
        int[] ks = intList("perf.heldoutK", "4096,14336");
        for (int k : ks)
            for (int m : ms) {
                for (int n : new int[] {496, 512, 528}) gemmCase("heldout", Shape.ofTransposedB(m, n, k, 1, 0), GemmF16.Input.FP16, all);
                for (int n : new int[] {1984, 2048, 2112}) gemmCase("heldout", Shape.of(m, n, k, 1, 0), GemmF16.Input.FP16, all);
            }
    }

    interface WeightBody { void accept(GpuCommandEncoder e, GpuBuffer w); }

    private void quantMeasure(String section, String variant, Shape s, String selected, List<GpuBuffer> weights, WeightBody body, GpuBuffer gc,
            java.util.function.ToDoubleFunction<float[]> check) {
        run(e -> e.fill(gc, 0x7FC00000));
        run(e -> body.accept(e, weights.get(0)));
        double err = check.applyAsDouble(download(gc));
        assertTrue(err <= 1, section + " " + variant + " " + s + ": sampled error " + err + " of the bound");
        int[] next = {0};
        var t = GpuBenchmark.Stats.of(GpuBenchmark.paired(device, e -> body.accept(e, weights.get(next[0]++ % weights.size())), ROUNDS));
        print(section, variant, s, "FP16", selected, t, err);
    }

    /** Worst sampled error of C = A W^T against the dequantized W, over the loose bound. */
    static double checkQuant(float[] c, GemmF16.Elements a, QuantizedMatrix w, byte[] packed, Shape s) {
        var r = new SplittableRandom(11);
        double worst = 0;
        for (int t = 0; t < 32; t++) {
            int i = r.nextInt(s.m()), j = r.nextInt(s.n());
            double exact = 0, mag = 0;
            for (int l = 0; l < s.k(); l++) {
                double x = a.at((long) i * s.lda() + l), y = w.value(packed, j, l);
                exact += x * y; mag += Math.abs(x * y);
            }
            worst = Math.max(worst, Math.abs(c[i * s.ldc() + j] - exact) / (4.0 * s.k() * 0x1p-24 * mag + 1e-30));
        }
        return worst;
    }
}

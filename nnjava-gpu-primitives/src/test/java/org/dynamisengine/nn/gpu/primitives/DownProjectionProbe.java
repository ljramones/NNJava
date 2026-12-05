package org.dynamisengine.nn.gpu.primitives;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.SplittableRandom;
import java.util.function.Consumer;
import org.dynamisengine.gpu.api.compute.Access;
import org.dynamisengine.gpu.api.compute.Backend;
import org.dynamisengine.gpu.api.compute.Dimensions;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCapabilities;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuComputePipeline;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.KernelBundle;
import org.dynamisengine.gpu.api.compute.PipelineDescriptor;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Algorithm;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Epilogue;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Input;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Shape;
import org.dynamisengine.nn.gpu.primitives.QuantizedMatrix.Format;

/** Same logical down projection, independent rotated weight streams, same residual and checked SKINNY summation order. */
final class DownProjectionProbe {
    private static final long SEED = 2907;
    private static final Epilogue EPILOGUE = Epilogue.NONE.withResidual();
    private static final String KERNEL = "gemm_q_skinny_h";

    private DownProjectionProbe() { }

    static void run(PerfProbeConformance probe) {
        // Fixed N at three K, then fixed weight count at three shapes including the actual down projection.
        int[][] shapes = {{4096, 4096}, {4096, 8192}, {4096, 14336}, {7168, 8192}, {14336, 4096}};
        try (var quant = QuantizedGemm.create(probe.device, QuantizedGemm.Algorithm.SKINNY, Input.FP16, Precision.FP16);
             var dense = GemmF16.create(probe.device, Algorithm.SKINNY, Input.FP16, Precision.FP16);
             var shuffle = shufflePipeline(probe.device)) {
            for (int[] shape : shapes) measure(probe, quant, dense, shuffle, shape[0], shape[1]);
        }
    }

    private static GpuComputePipeline shufflePipeline(GpuDevice device) {
        String path = System.getProperty("perf.down7Shuffle");
        if (path == null) return null;
        assertEquals(Backend.METAL, device.adapter().backend());
        assertEquals(32, device.capabilities().minSubgroupSize());
        assertEquals(32, device.capabilities().maxSubgroupSize());
        byte[] source;
        try {
            source = Files.readAllBytes(Path.of(path));
        } catch (IOException exc) {
            throw new UncheckedIOException(exc);
        }
        var descriptor = GemmF16.KERNELS.pipeline(KERNEL,
                List.of(Access.READ, Access.READ, Access.READ_WRITE, Access.READ, Access.READ, Access.READ),
                Set.of(GpuCapabilities.FP32, GpuCapabilities.FP16), Set.of(),
                Map.of("QROWS", 1, "QFORMAT", Format.Q4K.ordinal(), "QBLOCK", 256));
        var executable = new KernelBundle.Executable(KernelBundle.Format.MSL_SOURCE, source);
        System.out.println("down7-source|" + executable.identity());
        var bundle = new KernelBundle("step7.q4k.lane-reduction", "1", Map.of(Backend.METAL, executable));
        return device.pipeline(new PipelineDescriptor(bundle, descriptor.entryPoint(), descriptor.layout(), descriptor.localSize(),
                descriptor.specialization(), descriptor.requiredDataTypes(), descriptor.requiredFeatures()));
    }

    private static void measure(PerfProbeConformance probe, QuantizedGemm quant, GemmF16 dense,
            GpuComputePipeline shuffle, int n, int k) {
        var shape = Shape.ofTransposedB(1, n, k, 1, 0);
        var weights = new QuantizedMatrix(Format.Q4K, 256, n, k);
        var rng = new SplittableRandom(SEED);
        float[] values = new float[n * k];
        for (int i = 0; i < values.length; i++) values[i] = (float) (rng.nextGaussian() * 0.02);
        byte[] packed = weights.quantize(values);
        short[] rounded = new short[n * k];
        java.util.stream.IntStream.range(0, n).parallel().forEach(row -> {
            for (int col = 0; col < k; col++) rounded[row * k + col] = Float.floatToFloat16(weights.value(packed, row, col));
        });
        short[] a = GemmF16Conformance.halves(k, rng), residual = GemmF16Conformance.halves(n, rng);
        short[] exact = PerfProbeConformance.quantRef(QuantizedGemm.Algorithm.SKINNY, a, weights, packed, residual, null, shape, EPILOGUE);
        short[] denseExact = PerfProbeConformance.denseRef(Algorithm.SKINNY, a, rounded, residual, null, shape, EPILOGUE);
        int[] index = new int[3];
        var qCopies = probe.rotating(packed, weights.bytes());
        try {
            var dCopies = probe.rotating(GemmF16Conformance.bytes(rounded), 2L * n * k);
            try (var ga = probe.buffer(2L * k); var gr = probe.buffer(2L * n); var gc = probe.buffer(2L * n);
                 var placeholder = probe.buffer(16)) {
                probe.run(e -> e.upload(ga, GemmF16Conformance.bytes(a)).upload(gr, GemmF16Conformance.bytes(residual)));
                var operations = new ArrayList<Consumer<GpuCommandEncoder>>();
                operations.add(e -> quant.encode(e, ga, weights, qCopies.get(index[0]++ % qCopies.size()), gc, shape, EPILOGUE, null, null, gr));
                operations.add(e -> dense.encode(e, ga, dCopies.get(index[1]++ % dCopies.size()), gc, shape, EPILOGUE, null, null, gr));
                if (shuffle != null) {
                    var groups = new Dimensions(Math.ceilDiv(n, QuantizedGemm.SKINNY_COLUMNS), 1, 1);
                    byte[] parameters = ParameterLayout.of(GemmF16.KERNELS, KERNEL).block()
                            .u32("m", 1).u32("n", n).u32("k", k).u32("lda", k).u32("ldb", k).u32("ldc", n)
                            .f32("alpha", 1).f32("beta", 0).bool("transB", true).u32("strideA", 0).u32("strideB", 0)
                            .u32("strideC", 0).bool("transA", false).u32("bias", 0).u32("act", 0).bool("gated", false).bool("residual", true)
                            .u32("qparams", weights.parameterOffset() / 4).u32("qhigh", weights.highOffset() / 4).bytes();
                    operations.add(e -> e.dispatch(shuffle,
                            Map.of(0, ga, 1, qCopies.get(index[2]++ % qCopies.size()), 2, gc, 3, placeholder, 4, placeholder, 5, gr),
                            parameters, groups, "qgemm.lane-reduction"));
                }
                List<String> names = List.of("Q4K group", "FP16 dense", "Q4K shuffle");
                for (int arm = 0; arm < operations.size(); arm++) {
                    probe.run(e -> e.fill(gc, 0x7e007e00));
                    probe.run(operations.get(arm));
                    assertArrayEquals(arm == 1 ? denseExact : exact, probe.halves16(gc), names.get(arm) + " " + shape);
                }
                System.out.printf("down7-shape|%s|%d|%d|%d|%d|%d|%d|%d|all-output-bits-verified%n",
                        probe.device.adapter().backend(), n, k, weights.bytes(), 2L * n * k, qCopies.size(), dCopies.size(), operations.size());
                assertTrue(PerfProbeConformance.ROUNDS >= 6 && PerfProbeConformance.ROUNDS % 6 == 0);
                var times = GpuBenchmark.counterbalanced(probe.device, operations, PerfProbeConformance.ROUNDS, true);
                var records = new StringBuilder();
                for (int round = 0; round < times.getFirst().size(); round++) {
                    int[] order = GpuBenchmark.lastOrders[round];
                    for (int pos = 0; pos < order.length; pos++) {
                        int arm = order[pos];
                        probe.rawProduct(records, "down7:rotate", SEED, round, pos, names.get(arm), GpuBenchmark.lastReps,
                                names.get(arm), arm == 1 ? "FP16" : "Q4K", arm == 1 ? 0 : 256, shape, "FP16", "FP16", "RESIDUAL",
                                times.get(arm).get(round));
                    }
                }
                BenchRaw.flush(records);
            } finally {
                dCopies.forEach(GpuBuffer::close);
            }
        } finally {
            qCopies.forEach(GpuBuffer::close);
        }
    }
}

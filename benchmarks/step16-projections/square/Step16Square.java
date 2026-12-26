package org.dynamisengine.nn.inference.llama31metal;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.util.Map;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.primitives.GemmF16;
import org.dynamisengine.gpu.primitives.Precision;
import org.dynamisengine.gpu.primitives.QuantizedGemm;
import org.dynamisengine.gpu.primitives.QuantizedMatrix;

/** Step 16 experiment. Calls the stock public encoder with a separate Metal executable for the square Q and O projections. */
final class Step16Square implements AutoCloseable {
    private static final int WIDTH = 4096;
    private static final QuantizedMatrix MATRIX = new QuantizedMatrix(QuantizedMatrix.Format.Q4K, 256, WIDTH, WIDTH);
    private static final String ENTRY = "gemm_q_skinny_h";
    private static final String SHUFFLE_ID = "MSL_SOURCE:0f61abf433d362667fadcb32978a164aedb74a8f6a197b459b035dc2ba0cac1c";
    private final QuantizedGemm gemm;

    Step16Square(GpuDevice device) {
        if (device.adapter().backend() != Backend.METAL || !"Apple M4 Max".equals(device.adapter().name()) ||
                device.capabilities().minSubgroupSize() != 32 || device.capabilities().maxSubgroupSize() != 32) {
            throw new IllegalArgumentException("The Step 7 shuffle requires native M4 Max Metal and 32 lanes");
        }
        KernelBundle.Executable executable;
        try (InputStream source = Step16Square.class.getResourceAsStream("step7-square-shuffle.metal")) {
            if (source == null) throw new IllegalStateException("Step 7 candidate shader resource is missing");
            executable = new KernelBundle.Executable(KernelBundle.Format.MSL_SOURCE, source.readAllBytes());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        if (!executable.identity().equals(SHUFFLE_ID)) throw new IllegalStateException("Unexpected shuffle source identity");
        var bundle = new KernelBundle("step16.square-q4k-shuffle", "step7", Map.of(Backend.METAL, executable));
        // Keep stock validation, parameter packing, placeholder handling, selection and dispatch overhead.
        // This device view changes just the executable passed to the first pipeline compilation.
        GpuDevice view = new GpuDevice() {
            @Override public GpuAdapter adapter() { return device.adapter(); }
            @Override public GpuBuffer allocate(BufferDescriptor descriptor) { return device.allocate(descriptor); }
            @Override public GpuCommandEncoder encoder() { return device.encoder(); }
            @Override public GpuQueue queue() { return device.queue(); }
            @Override public GpuComputePipeline pipeline(PipelineDescriptor stock) {
                if (!ENTRY.equals(stock.entryPoint())) return device.pipeline(stock);
                return device.pipeline(new PipelineDescriptor(bundle, stock.entryPoint(), stock.layout(), stock.localSize(),
                        stock.specialization(), stock.requiredDataTypes(), stock.requiredFeatures()));
            }
            @Override public void close() { /* The resident MetalGraph owns the device. */ }
        };
        gemm = QuantizedGemm.create(view, GemmF16.Input.FP16, Precision.FP16);
    }

    void encode(GpuCommandEncoder e, GpuBuffer input, GpuBuffer weights, GpuBuffer output, GpuBuffer residual) {
        var shape = GemmF16.Shape.ofTransposedB(1, WIDTH, WIDTH, 1, 0);
        var epilogue = residual == null ? GemmF16.Epilogue.NONE : GemmF16.Epilogue.NONE.withResidual();
        gemm.encode(e, input, MATRIX, weights, output, shape, epilogue, null, null, residual);
    }

    @Override public void close() { gemm.close(); }
}

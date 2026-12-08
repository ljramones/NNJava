package org.dynamisengine.nn.backend.gpu;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.AccuracyContract;
import org.dynamisengine.gpu.api.compute.kit.StridedView;
import org.dynamisengine.gpu.kernels.Cast;
import org.dynamisengine.nn.gpu.primitives.Embedding;
import org.dynamisengine.nn.gpu.primitives.GemmF16;
import org.dynamisengine.nn.gpu.primitives.GgufBlocks;
import org.dynamisengine.nn.gpu.primitives.Precision;
import org.dynamisengine.nn.gpu.primitives.QuantizedGemm;
import org.dynamisengine.nn.gpu.primitives.QuantizedMatrix;
import org.dynamisengine.nn.backend.Completion;
import org.dynamisengine.nn.backend.KernelTensor;
import org.dynamisengine.nn.backend.QuantizedWeightState;
import org.dynamisengine.nn.tensor.DType;

/**
 * Upstream GGML repacking, FP16 activation casts, quantized GEMM and embedding.
 */
final class GpuQuantizedKernels implements AutoCloseable {
    // 1.14.1 Embedding.contract(FP32) passes an empty reference to an EXACT contract and throws.
    // Preserve its published semantics, naming the documented reference. Numerical execution is unchanged.
    private static final AccuracyContract EMBEDDING_CONTRACT = new AccuracyContract("Embedding, FP32 out",
            java.util.List.of("quantized"), "none", "FP32", AccuracyContract.Order.FIXED,
            new AccuracyContract.Bound(AccuracyContract.Bound.Kind.EXACT, 0, "the table's value"), "QuantizedMatrix.value");
    private final GpuBackend backend;
    private final GpuDevice device;
    private final Cast cast;
    private final QuantizedGemm gemm;
    private final Embedding embedding;
    private final Map<String, AccuracyContract> contracts = new LinkedHashMap<>();

    GpuQuantizedKernels(GpuBackend backend, GpuDevice device) {
        this.backend = backend;
        this.device = device;
        Cast conversion = null;
        QuantizedGemm projection = null;
        Embedding lookup = null;
        try {
            conversion = Cast.create(device);
            projection = QuantizedGemm.create(device, GemmF16.Input.FP16, Precision.FP32);
            lookup = Embedding.create(device, Precision.FP32);
            cast = conversion;
            gemm = projection;
            embedding = lookup;
        } catch (RuntimeException | Error error) {
            if (lookup != null) {
                lookup.close();
            }
            if (projection != null) {
                projection.close();
            }
            if (conversion != null) {
                conversion.close();
            }
            throw error;
        }
    }

    Map<String, AccuracyContract> contracts() {
        return Map.copyOf(contracts);
    }

    static GgufBlocks.Type type(QuantizedWeightState.Spec spec) {
        return switch (spec.format()) {
            case Q4_0 -> GgufBlocks.Type.Q4_0;
            case Q4_K -> GgufBlocks.Type.Q4_K;
            case Q6_K -> GgufBlocks.Type.Q6_K;
        };
    }

    /** The packed device layout of a spec, for sizing before import. */
    static QuantizedMatrix matrix(QuantizedWeightState.Spec spec) {
        return switch (spec.format()) {
            case Q4_0 -> new QuantizedMatrix(QuantizedMatrix.Format.Q4, 32, spec.rows(), spec.columns());
            case Q4_K -> new QuantizedMatrix(QuantizedMatrix.Format.Q4K, 256, spec.rows(), spec.columns());
            case Q6_K -> new QuantizedMatrix(QuantizedMatrix.Format.Q6K, 256, spec.rows(), spec.columns());
        };
    }

    QuantizedWeightState load(QuantizedWeightState.Spec spec, MemorySegment source) {
        var packed = GgufBlocks.fromGgml(type(spec), source.toArray(ValueLayout.JAVA_BYTE), 0, spec.rows(), spec.columns());
        var buffer = device.allocate(new BufferDescriptor(packed.matrix().bytes(),
                Set.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE,
                "nnjava-" + spec.format().name().toLowerCase(java.util.Locale.ROOT) + "-weights"));
        try {
            backend.submitCommands(e -> e.upload(buffer, packed.bytes())).await();
            var state = new Weight(packed.matrix(), buffer);
            backend.ownInferenceResource(state);
            return state;
        } catch (RuntimeException | Error error) {
            buffer.close();
            throw error;
        }
    }

    @Override
    public void close() {
        try {
            embedding.close();
        } finally {
            try {
                gemm.close();
            } finally {
                cast.close();
            }
        }
    }

    private final class Weight implements QuantizedWeightState {
        private final QuantizedMatrix matrix;
        private final GpuBuffer buffer;
        private boolean closed;

        Weight(QuantizedMatrix matrix, GpuBuffer buffer) {
            this.matrix = matrix;
            this.buffer = buffer;
        }

        @Override
        public long residentBytes() {
            open();
            return matrix.bytes();
        }

        @Override
        public Completion project(KernelTensor input, KernelTensor output) {
            open();
            int rows = Math.toIntExact(input.layout().shape().elements() / matrix.cols());
            var shape = new GemmF16.Shape(rows, matrix.rows(), matrix.cols(), matrix.cols(), matrix.cols(), matrix.rows(),
                    1, 0, true, 1, 0, 0, 0);
            contracts.put("projection", QuantizedGemm.contract(gemm.algorithm(shape), GemmF16.Input.FP16, Precision.FP32, GemmF16.Epilogue.NONE));
            return backend.submitCommands(e -> {
                try (var scratch = new GpuScratch(backend)) {
                    var input32 = scratch.packed(e, input, true);
                    var input16 = scratch.tensor(DType.FP16, input32.layout().shape());
                    long n = input32.layout().shape().elements();
                    cast.cast(e, Cast.Type.FP32, Cast.Type.FP16, backend.storage(input32), StridedView.contiguous(n),
                            backend.storage(input16), StridedView.contiguous(n));
                    gemm.encode(e, backend.storage(input16), matrix, buffer, backend.storage(output), shape);
                }
            });
        }

        @Override
        public Completion gather(KernelTensor indices, KernelTensor output) {
            open();
            contracts.put("embedding", EMBEDDING_CONTRACT);
            return backend.submitCommands(e -> {
                try (var scratch = new GpuScratch(backend)) {
                    var ids = scratch.packed(e, indices, true);
                    embedding.encode(e, backend.storage(ids), Math.toIntExact(indices.layout().shape().elements()),
                            Embedding.Table.quantized(matrix), buffer, backend.storage(output), matrix.cols());
                }
            });
        }

        private void open() {
            if (closed) {
                throw new IllegalStateException("Quantized GPU weight is closed");
            }
        }

        @Override
        public void close() {
            if (!closed) {
                closed = true;
                try {
                    buffer.close();
                } finally {
                    backend.releaseInferenceResource(this);
                }
            }
        }
    }
}

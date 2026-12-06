package org.dynamisengine.nn.backend.gpu;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.Consumer;

import org.dynamisengine.gpu.api.compute.BufferDescriptor;
import org.dynamisengine.gpu.api.compute.BufferUsage;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuCapabilities;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.Placement;
import org.dynamisengine.gpu.api.compute.kit.AccuracyContract;
import org.dynamisengine.gpu.api.compute.kit.StridedView;
import org.dynamisengine.gpu.kernels.Elementwise;
import org.dynamisengine.gpu.kernels.Cast;
import org.dynamisengine.nn.gpu.primitives.GemmF16;
import org.dynamisengine.nn.gpu.primitives.Precision;
import org.dynamisengine.nn.backend.Backend;
import org.dynamisengine.nn.backend.Buffer;
import org.dynamisengine.nn.backend.Completion;
import org.dynamisengine.nn.backend.KernelCall;
import org.dynamisengine.nn.backend.KernelTensor;
import org.dynamisengine.nn.backend.Operation;
import org.dynamisengine.nn.backend.OptimizerCall;
import org.dynamisengine.nn.backend.CommandCapture;
import org.dynamisengine.nn.backend.PagedAttentionState;
import org.dynamisengine.nn.runtime.Device;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.TensorLayout;
import org.dynamisengine.gpu.kernels.GpuBlasf;
import org.dynamisengine.nn.gpu.primitives.GpuGemmf;

/**
 * GPU storage, arithmetic and neural-operation adapter. Owns the supplied device. Coverage
 * is deliberately capability-gated, including FP32 transformer training and selected
 * inference policies. All numerical kernels come from the released upstream stack.
 */
public final class GpuBackend implements Backend {
    private static final long QUANTIZED_SHARED_BYTES = org.dynamisengine.gpu.api.compute.KernelLibrary
            .load(GemmF16.class, "kernels", "kernels.properties", "dynamisgpu.primitives.").groupSharedBytes("gemm_q_tiled");
    private final GpuDevice gpu;
    private final GpuMode mode;
    private final Device device;
    private final Set<Allocation> allocations = new HashSet<>();
    private final List<GpuCompletion> pending = new ArrayList<>();
    private final Map<Operation, String> tiers = new LinkedHashMap<>();
    private final Map<Operation, AccuracyContract> contracts = new LinkedHashMap<>();
    private final Set<AutoCloseable> inferenceResources = new java.util.LinkedHashSet<>();
    private final GpuNeuralKernels neural;
    private final GpuTensorKernels tensors;
    private final GpuSamplingKernels sampling;
    private final GpuTrainingKernels training;
    private GpuDecodeCapture capture;
    private GpuBlasf blas;
    private GpuGemmf exactGemm;
    private Elementwise elementwise;
    private GemmF16 throughputGemm;
    private Cast layoutCopies;
    private GpuQuantizedKernels quantized;
    private boolean closed;
    private long tensorLimit = Long.MAX_VALUE;

    <T> T compileKernel(java.util.function.Supplier<T> create) {
        var options = org.dynamisengine.gpu.api.compute.kit.KitOptions.current();
        return mode == GpuMode.EXACT
                ? new org.dynamisengine.gpu.api.compute.kit.KitOptions(true, options.debug()).call(create)
                : create.get();
    }

    public GpuBackend(GpuDevice gpu, GpuMode mode) {
        this.gpu = Objects.requireNonNull(gpu, "gpu");
        this.mode = Objects.requireNonNull(mode, "mode");
        device = new Device(mode == GpuMode.EXACT ? "vectrix-gpu-exact" : "dynamis-gpu-throughput", GpuProviders.key(gpu.adapter()));
        neural = new GpuNeuralKernels(this, gpu, mode);
        tensors = new GpuTensorKernels(this, gpu);
        sampling = new GpuSamplingKernels(this, gpu);
        training = new GpuTrainingKernels(this, gpu, mode, tensors);
    }

    private static boolean whole(KernelTensor tensor) {
        return tensor.layout().isContiguous() && tensor.layout().offset() == 0
                && tensor.layout().shape().elements() == tensor.buffer().elements();
    }

    private static boolean matrixLayout(TensorLayout layout) {
        return layout.shape().rank() == 2 && (layout.stride(1) == 1
                && layout.stride(0) >= layout.shape().dimension(1)
                || layout.stride(0) == 1 && layout.stride(1) >= layout.shape().dimension(0));
    }

    private static StridedView view(TensorLayout layout) {
        return layout.shape().rank() == 0 ? StridedView.of(layout.offset(), new long[]{1}, new long[]{1})
                : StridedView.of(layout.offset(), layout.shape().dimensions(), layout.strides());
    }

    private static int width(DType dtype) {
        return dtype == DType.BOOL ? 4 : dtype.bytes();
    }

    @Override
    public long maxElements(DType dtype) {
        return Integer.MAX_VALUE;
    }

    @Override
    public boolean supportsNormalInitialization() {
        return false;
    }

    @Override
    public long maxTensorAllocationBytes() {
        return tensorLimit;
    }

    @Override
    public void configureTensorAllocationLimit(org.dynamisengine.nn.runtime.TensorAllocationLimit limit) {
        ensureOpen();
        if (!allocations.isEmpty() || !inferenceResources.isEmpty()) {
            throw new IllegalStateException("Configure tensor allocation limits before first allocation");
        }
        tensorLimit = Objects.requireNonNull(limit).maxBytes();
    }

    @Override
    public long tensorAllocationBytes(DType dtype, long elements) {
        if (elements < 0) {
            throw new IllegalArgumentException("Nonnegative element count required");
        }
        return Math.max(4, Math.addExact(Math.multiplyExact(elements, width(dtype)), 3) & ~3L);
    }

    @Override
    public long quantizedWeightBytes(org.dynamisengine.nn.backend.QuantizedWeightState.Spec spec) {
        ensureOpen();
        if (!supportsQuantizedWeights(spec)) {
            throw new UnsupportedOperationException("Provider cannot import " + spec);
        }
        return new org.dynamisengine.nn.gpu.primitives.QuantizedMatrix(org.dynamisengine.nn.gpu.primitives.QuantizedMatrix.Format.Q4,
                32, spec.rows(), spec.columns()).bytes();
    }

    @Override
    public Device device() {
        return device;
    }

    public GpuMode mode() {
        return mode;
    }

    @Override
    public boolean supportsQuantizedWeights(org.dynamisengine.nn.backend.QuantizedWeightState.Spec spec) {
        return mode == GpuMode.THROUGHPUT && spec.sourceBytes() <= Integer.MAX_VALUE
                && gpu.capabilities().dataTypes().contains(GpuCapabilities.FP16)
                && gpu.capabilities().maxGroupThreads() >= 256
                && gpu.capabilities().maxGroupSharedBytes() >= QUANTIZED_SHARED_BYTES;
    }

    @Override
    public org.dynamisengine.nn.backend.QuantizedWeightState importQuantizedWeights(
            org.dynamisengine.nn.backend.QuantizedWeightState.Spec spec, java.lang.foreign.MemorySegment source) {
        ensureOpen();
        if (!supportsQuantizedWeights(spec)) {
            throw new UnsupportedOperationException("Quantized weights require throughput mode and FP16 support");
        }
        if (source.byteSize() != spec.sourceBytes()) {
            throw new IllegalArgumentException("Quantized source byte count mismatch");
        }
        if (capture != null) {
            throw new IllegalStateException("Import weights outside command capture");
        }
        if (quantized == null) {
            quantized = new GpuQuantizedKernels(this, gpu);
        }
        return quantized.load(spec, source);
    }

    /**
     * Upstream quantized contracts; projection additionally rounds FP32 activations to FP16.
     */
    public Map<String, AccuracyContract> quantizedAccuracyContracts() {
        return quantized == null ? Map.of() : quantized.contracts();
    }

    /**
     * The last selected kernel tier for each executed operation.
     */
    public Map<Operation, String> executedTiers() {
        return Map.copyOf(tiers);
    }

    /**
     * Numerical contracts for the last selected kernels, including exact-tier compositions.
     */
    public Map<Operation, AccuracyContract> accuracyContracts() {
        return Map.copyOf(contracts);
    }

    public Map<OptimizerCall.Kind, AccuracyContract> optimizerAccuracyContracts() {
        return training.optimizerContracts();
    }

    public Map<OptimizerCall.Kind, String> optimizerTiers() {
        return training.optimizerTiers();
    }

    void selected(Operation operation, String tier, AccuracyContract contract) {
        tiers.put(operation, tier);
        contracts.put(operation, contract);
    }

    GpuBuffer storage(KernelTensor tensor) {
        return own(tensor.buffer()).buffer;
    }

    int liveBufferHandles() {
        return allocations.size();
    }

    int liveInferenceResources() {
        return inferenceResources.size();
    }

    void ownInferenceResource(AutoCloseable resource) {
        inferenceResources.add(resource);
    }

    void releaseInferenceResource(AutoCloseable resource) {
        inferenceResources.remove(resource);
    }

    @Override
    public boolean supportsPagedAttention(PagedAttentionState.Config config) {
        return mode == GpuMode.THROUGHPUT && config.headDim() <= 256
                && gpu.capabilities().dataTypes().contains(GpuCapabilities.FP16)
                && gpu.capabilities().maxGroupThreads() >= 256;
    }

    @Override
    public PagedAttentionState createPagedAttention(PagedAttentionState.Config config) {
        ensureOpen();
        if (!supportsPagedAttention(config)) {
            throw new UnsupportedOperationException("Paged FP16 attention requires throughput mode and a supported device");
        }
        var state = new GpuPagedAttention(this, gpu, config);
        ownInferenceResource(state);
        return state;
    }

    @Override
    public boolean supportsCommandRecording() {
        return mode == GpuMode.THROUGHPUT;
    }

    @Override
    public CommandCapture beginCommandCapture() {
        ensureOpen();
        if (!supportsCommandRecording()) {
            throw new UnsupportedOperationException("Recording requires throughput mode");
        }
        if (capture != null) {
            throw new IllegalStateException("Nested GPU captures are not supported");
        }
        capture = new GpuDecodeCapture(this, gpu);
        return capture;
    }

    void endCapture(GpuDecodeCapture value) {
        if (capture == value) {
            capture = null;
        }
    }

    Completion submitCommands(Consumer<GpuCommandEncoder> encode) {
        return submit(encode, () -> {
        });
    }

    void recordingPositionLimit(int limit) {
        if (capture != null) {
            capture.limitPosition(limit);
        }
    }

    void rotaryPositions(GpuCommandEncoder encoder, GpuBuffer target, byte[] bytes, int rows) {
        if (capture != null) {
            capture.positions(target, rows);
        } else {
            encoder.upload(target, bytes);
        }
    }

    /**
     * Present after the first throughput GEMM; exposes the upstream accuracy contract.
     */
    public java.util.Optional<AccuracyContract> matmulAccuracy() {
        return throughputGemm == null ? java.util.Optional.empty() : java.util.Optional.of(throughputGemm.contract());
    }

    @Override
    public boolean supports(Operation operation, DType dtype) {
        if (operation == Operation.SAMPLE) {
            return dtype == DType.INT32;
        }
        if (operation == Operation.COPY) {
            return true;
        }
        if (GpuTensorKernels.handles(operation)) {
            return GpuTensorKernels.supports(operation, dtype)
                    && (operation != Operation.ROPE && operation != Operation.ROPE_BACKWARD
                    || gpu.capabilities().dataTypes().contains(GpuCapabilities.INT64));
        }
        if (dtype != DType.FP32) {
            return false;
        }
        if (GpuTrainingKernels.handles(operation)) {
            return true;
        }
        if (GpuNeuralKernels.handles(operation)) {
            return operation != Operation.GELU && operation != Operation.GELU_BACKWARD
                    || gpu.capabilities().dataTypes().contains(GpuCapabilities.INT64);
        }
        return switch (operation) {
            case FILL, ADD, SUBTRACT, MULTIPLY, DIVIDE, EXP, LOG, SQRT, SCALE, AXPY, MATMUL -> true;
            default -> false;
        };
    }

    @Override
    public boolean supports(KernelCall call) {
        if (!supports(call.operation(), call.output().buffer().dtype())) {
            return false;
        }
        if (call.operation() == Operation.SAMPLE) {
            var shape = call.inputs().getFirst().layout().shape();
            return supportsSampling(GpuSamplingKernels.options(call), call.output().layout().shape().elements(), shape.dimension(shape.rank() - 1))
                    && call.attributes().integer("step") <= 0xffff_ffffL && call.output().layout().isContiguous();
        }
        if (call.operation() == Operation.COPY) {
            KernelTensor source = call.inputs().getFirst();
            if (source.buffer() == call.output().buffer() && !source.layout().equals(call.output().layout())) {
                return false;
            }
            if (!source.buffer().dtype().isLowPrecision()) {
                return true;
            }
            return whole(source) && whole(call.output());
        }
        if (GpuNeuralKernels.handles(call.operation())) {
            return GpuNeuralKernels.supports(call);
        }
        if (GpuTrainingKernels.handles(call.operation())) {
            return GpuTrainingKernels.supports(call);
        }
        if (GpuTensorKernels.handles(call.operation())) {
            return GpuTensorKernels.supports(call);
        }
        if (call.inputs().stream().anyMatch(t -> t.buffer().dtype() != DType.FP32)
                || !call.output().layout().isContiguous()) {
            return false;
        }
        if (call.operation() == Operation.MATMUL) {
            return call.output().layout().shape().rank() >= 2;
        }
        if (call.operation() == Operation.FILL) {
            return true;
        }
        return true; // Strided/broadcast inputs can be packed with device copies before numerical dispatch.
    }

    @Override
    public Buffer allocate(DType dtype, long elements) {
        ensureOpen();
        if (elements < 0 || elements > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("GPU element count out of range");
        }
        long bytes = tensorAllocationBytes(dtype, elements);
        org.dynamisengine.nn.runtime.MemoryLimitException.requireWithin("GPU tensor allocation " + dtype, bytes, tensorLimit);
        var buffer = gpu.allocate(new BufferDescriptor(bytes,
                Set.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_SOURCE, BufferUsage.TRANSFER_DESTINATION), Placement.PRIVATE, "nnjava"));
        var allocation = new Allocation(buffer, dtype, elements);
        allocations.add(allocation);
        return allocation;
    }

    @Override
    public Completion execute(KernelCall call) {
        ensureOpen();
        own(call.output().buffer());
        call.inputs().forEach(t -> own(t.buffer()));
        if (!supports(call)) {
            throw new UnsupportedOperationException("GPU " + mode + " does not support " + call.operation() + " for these types/layouts");
        }
        if (call.output().layout().shape().elements() == 0
                && call.operation() != Operation.GATHER && call.operation() != Operation.SCATTER_ADD) {
            return Completion.completed();
        }
        return submit(encoder -> encode(encoder, call), () -> {
        });
    }

    void encode(GpuCommandEncoder encoder, KernelCall call) {
        Operation op = call.operation();
        KernelTensor out = call.output();
        if (op == Operation.SAMPLE) {
            sampling.encode(encoder, call);
            return;
        }
        if (GpuTrainingKernels.handles(op)) {
            training.loss(encoder, call);
            return;
        }
        if (GpuNeuralKernels.handles(op)) {
            neural.encode(encoder, call);
            return;
        }
        if (GpuTensorKernels.handles(op)) {
            tensors.encode(encoder, call);
            return;
        }
        if (op == Operation.COPY) {
            copy(encoder, call.inputs().getFirst(), out);
            tiers.put(op, "DynamisGPU storage");
            return;
        }
        if (op == Operation.FILL) {
            fill(encoder, out, call.scalar());
            selected(op, "DynamisGPU storage", GpuNeuralKernels.exactContract(op));
            return;
        }
        if (op == Operation.MATMUL) {
            matrixProduct(encoder, call);
            return;
        }
        KernelTensor a = call.inputs().getFirst();
        int n = Math.toIntExact(out.layout().shape().elements());
        GpuBuffer av = own(a.buffer()).buffer;
        GpuBuffer ov = own(out.buffer()).buffer;
        long ao = a.layout().offset(), oo = out.layout().offset();
        if (op == Operation.SCALE || op == Operation.AXPY) {
            if (blas == null) {
                blas = new GpuBlasf(gpu);
            }
            try (var scratch = new GpuScratch(this)) {
                var packed = scratch.broadcast(encoder, a, out.layout().shape());
                if (op == Operation.SCALE) {
                    copy(encoder, packed, out);
                    blas.scal(encoder, call.scalar(), ov, oo, n);
                } else {
                    blas.axpy(encoder, call.scalar(), storage(packed), packed.layout().offset(), ov, oo, n);
                }
            }
            selected(op, "dynamis-gpu-kernels", GpuNeuralKernels.exactContract(op));
            return;
        }
        if (out.layout().shape().rank() <= StridedView.MAX_RANK
                && call.inputs().stream().allMatch(t -> t.layout().shape().rank() <= StridedView.MAX_RANK)) {
            if (elementwise == null) {
                elementwise = compileKernel(() -> Elementwise.create(gpu));
            }
            var output = view(out.layout());
            var first = view(a.layout().broadcastTo(out.layout().shape()));
            if (call.inputs().size() == 2) {
                KernelTensor b = call.inputs().get(1);
                var binary = switch (op) {
                    case ADD -> Elementwise.Binary.ADD;
                    case SUBTRACT -> Elementwise.Binary.SUB;
                    case MULTIPLY -> Elementwise.Binary.MUL;
                    case DIVIDE -> Elementwise.Binary.DIV;
                    default -> throw new UnsupportedOperationException(op.toString());
                };
                elementwise.binary(encoder, binary, av, first, own(b.buffer()).buffer,
                        view(b.layout().broadcastTo(out.layout().shape())), ov, output);
                selected(op, "dynamis-gpu-kernels", compileKernel(() -> Elementwise.contract(binary)));
            } else {
                var unary = Elementwise.Unary.valueOf(op.name());
                elementwise.unary(encoder, unary, av, first, ov, output);
                selected(op, "dynamis-gpu-kernels", compileKernel(() -> Elementwise.contract(unary)));
            }
        } else {
            if (elementwise == null) {
                elementwise = compileKernel(() -> Elementwise.create(gpu));
            }
            try (var scratch = new GpuScratch(this)) {
                a = scratch.broadcast(encoder, a, out.layout().shape());
                av = storage(a);
                ao = a.layout().offset();
                if (call.inputs().size() == 2) {
                    KernelTensor b = scratch.broadcast(encoder, call.inputs().get(1), out.layout().shape());
                    GpuBuffer bv = storage(b);
                    long bo = b.layout().offset();
                    switch (op) {
                        case ADD -> elementwise.binary(encoder, Elementwise.Binary.ADD, av, StridedView.contiguous(ao, n), bv, StridedView.contiguous(bo, n), ov, StridedView.contiguous(oo, n));
                        case SUBTRACT -> elementwise.binary(encoder, Elementwise.Binary.SUB, av, StridedView.contiguous(ao, n), bv, StridedView.contiguous(bo, n), ov, StridedView.contiguous(oo, n));
                        case MULTIPLY -> elementwise.binary(encoder, Elementwise.Binary.MUL, av, StridedView.contiguous(ao, n), bv, StridedView.contiguous(bo, n), ov, StridedView.contiguous(oo, n));
                        case DIVIDE -> elementwise.binary(encoder, Elementwise.Binary.DIV, av, StridedView.contiguous(ao, n), bv, StridedView.contiguous(bo, n), ov, StridedView.contiguous(oo, n));
                        default -> throw new UnsupportedOperationException(op.toString());
                    }
                } else {
                    switch (op) {
                        case EXP -> elementwise.unary(encoder, Elementwise.Unary.EXP, av, StridedView.contiguous(ao, n), ov, StridedView.contiguous(oo, n));
                        case LOG -> elementwise.unary(encoder, Elementwise.Unary.LOG, av, StridedView.contiguous(ao, n), ov, StridedView.contiguous(oo, n));
                        case SQRT -> elementwise.unary(encoder, Elementwise.Unary.SQRT, av, StridedView.contiguous(ao, n), ov, StridedView.contiguous(oo, n));
                        default -> throw new UnsupportedOperationException(op.toString());
                    }
                }
            }
            selected(op, "dynamis-gpu-kernels", GpuNeuralKernels.exactContract(op));
        }
    }

    @Override
    public Completion update(OptimizerCall call) {
        ensureOpen();
        own(call.parameter().buffer());
        own(call.gradient().buffer());
        call.slots().forEach(slot -> own(slot.buffer()));
        if (capture != null) {
            throw new UnsupportedOperationException("Optimizer updates cannot be captured as inference recordings");
        }
        if (call.parameter().layout().shape().elements() == 0) {
            return Completion.completed();
        }
        return submitCommands(encoder -> training.update(encoder, call));
    }

    private void matrixProduct(GpuCommandEncoder encoder, KernelCall call) {
        GpuGemmScratch workspace = mode == GpuMode.THROUGHPUT ? new GpuGemmScratch(this) : null;
        try (workspace) {
            matrixProduct(encoder, call, workspace);
        }
    }

    private void matrixProduct(GpuCommandEncoder encoder, KernelCall call, GpuGemmScratch workspace) {
        Shape shape = call.output().layout().shape();
        int rank = shape.rank();
        if (rank == 2) {
            matrix(encoder, call, workspace);
            return;
        }
        long m = shape.dimension(rank - 2), n = shape.dimension(rank - 1);
        var batch = shape.prefix(rank - 2);
        long k = call.inputs().getFirst().layout().shape().dimension(call.inputs().getFirst().layout().shape().rank() - 1);
        var left = call.inputs().getFirst().layout().broadcastTo(batch.append(m, k));
        var right = call.inputs().get(1).layout().broadcastTo(batch.append(k, n));
        for (long index = 0; index < batch.elements(); index++) {
            long cursor = index, ao = left.offset(), bo = right.offset();
            for (int axis = batch.rank() - 1; axis >= 0; axis--) {
                long coordinate = cursor % batch.dimension(axis);
                cursor /= batch.dimension(axis);
                ao += coordinate * left.stride(axis);
                bo += coordinate * right.stride(axis);
            }
            var a = new KernelTensor(call.inputs().getFirst().buffer(), new TensorLayout(Shape.of(m, k), new long[]{left.stride(rank - 2), left.stride(rank - 1)}, ao));
            var b = new KernelTensor(call.inputs().get(1).buffer(), new TensorLayout(Shape.of(k, n), new long[]{right.stride(rank - 2), right.stride(rank - 1)}, bo));
            var out = new KernelTensor(call.output().buffer(), new TensorLayout(Shape.of(m, n), new long[]{n, 1}, call.output().layout().offset() + index * m * n));
            matrix(encoder, new KernelCall(Operation.MATMUL, List.of(a, b), out, 0), workspace);
        }
    }

    private void matrix(GpuCommandEncoder encoder, KernelCall call, GpuGemmScratch workspace) {
        try (var scratch = new GpuScratch(this)) {
            var a = call.inputs().getFirst();
            var b = call.inputs().get(1);
            if (!matrixLayout(a.layout())) {
                a = GpuScratch.flat(scratch.packed(encoder, a, false), a.layout().shape());
            }
            if (!matrixLayout(b.layout())) {
                b = GpuScratch.flat(scratch.packed(encoder, b, false), b.layout().shape());
            }
            matrixProduct2D(encoder, new KernelCall(Operation.MATMUL, List.of(a, b), call.output(), 0), workspace);
        }
    }

    private void matrixProduct2D(GpuCommandEncoder encoder, KernelCall call, GpuGemmScratch workspace) {
        KernelTensor a = call.inputs().get(0), b = call.inputs().get(1), out = call.output();
        int m = Math.toIntExact(a.layout().shape().dimension(0));
        int k = Math.toIntExact(a.layout().shape().dimension(1));
        int n = Math.toIntExact(b.layout().shape().dimension(1));
        if (k == 0) {
            try (var slice = range(out)) {
                encoder.fill(slice, 0);
            }
            selected(Operation.MATMUL, "DynamisGPU storage", GpuNeuralKernels.exactContract(Operation.MATMUL));
            return;
        }
        boolean ta = a.layout().stride(1) != 1, tb = b.layout().stride(1) != 1;
        int lda = Math.toIntExact(a.layout().stride(ta ? 1 : 0));
        int ldb = Math.toIntExact(b.layout().stride(tb ? 1 : 0));
        if (mode == GpuMode.EXACT) {
            if (exactGemm == null) {
                exactGemm = new GpuGemmf(gpu);
            }
            exactGemm.gemm(encoder, ta, tb, m, n, k, 1, own(a.buffer()).buffer, a.layout().offset(), lda,
                    own(b.buffer()).buffer, b.layout().offset(), ldb, 0, own(out.buffer()).buffer, out.layout().offset(), n);
            selected(Operation.MATMUL, "nnjava-gpu-primitives", GpuNeuralKernels.exactContract(Operation.MATMUL));
        } else {
            if (throughputGemm == null) {
                throughputGemm = GemmF16.create(gpu, GemmF16.Input.FP32, Precision.FP32);
            }
            KernelTensor alignedA = workspace.zeroOffset(encoder, a, GpuGemmScratch.Slot.LEFT, true);
            KernelTensor alignedB = workspace.zeroOffset(encoder, b, GpuGemmScratch.Slot.RIGHT, true);
            KernelTensor alignedOut = workspace.zeroOffset(encoder, out, GpuGemmScratch.Slot.OUTPUT, false);
            boolean at = alignedA.layout().stride(1) != 1, bt = alignedB.layout().stride(1) != 1;
            int astride = Math.toIntExact(alignedA.layout().stride(at ? 1 : 0));
            int bstride = Math.toIntExact(alignedB.layout().stride(bt ? 1 : 0));
            var shape = new GemmF16.Shape(m, n, k, astride, bstride, n, 1, 0, bt, 1, 0, 0, 0, at);
            try (var av = tail(alignedA); var bv = tail(alignedB); var ov = tail(alignedOut)) {
                throughputGemm.encode(encoder, av, bv, ov, shape);
            }
            if (alignedOut != out) {
                copy(encoder, alignedOut, out);
            }
            selected(Operation.MATMUL, "nnjava-gpu-primitives", throughputGemm.contract());
        }
    }

    private GpuBuffer range(KernelTensor tensor) {
        return own(tensor.buffer()).buffer.slice(tensor.layout().offset() * width(tensor.buffer().dtype()),
                tensor.layout().shape().elements() * width(tensor.buffer().dtype()));
    }

    private GpuBuffer tail(KernelTensor tensor) {
        var buffer = own(tensor.buffer()).buffer;
        long offset = tensor.layout().offset() * width(tensor.buffer().dtype());
        return buffer.slice(offset, buffer.bytes() - offset);
    }

    void fill(GpuCommandEncoder encoder, KernelTensor target, float value) {
        fillWord(encoder, target, Float.floatToRawIntBits(value));
    }

    void fillWord(GpuCommandEncoder encoder, KernelTensor target, int word) {
        if (target.layout().shape().elements() != 0) {
            try (var slice = range(target)) {
                encoder.fill(slice, word);
            }
        }
    }

    void copy(GpuCommandEncoder encoder, KernelTensor source, KernelTensor target) {
        if (target.layout().shape().elements() == 0) {
            return;
        }
        if (source.buffer() == target.buffer() && source.layout().equals(target.layout())) {
            return;
        }
        var a = own(source.buffer());
        var b = own(target.buffer());
        if (a.dtype.isLowPrecision()) {
            encoder.copy(a.buffer, b.buffer);
            return;
        }
        if (source.layout().isContiguous() && target.layout().isContiguous()) {
            try (var av = range(source); var bv = range(target)) {
                encoder.copy(av, bv);
            }
        } else if (target.layout().isContiguous() && source.layout().shape().rank() <= StridedView.MAX_RANK
                && target.layout().shape().rank() <= StridedView.MAX_RANK) {
            // Reindex 32-bit storage as integer words. This preserves FP32 payloads and BOOL words exactly,
            // and turns a scalar broadcast into one dispatch instead of one tiny blit per element.
            if (layoutCopies == null) {
                layoutCopies = Cast.create(gpu);
            }
            layoutCopies.cast(encoder, Cast.Type.INT32, Cast.Type.INT32, a.buffer, view(source.layout()), b.buffer, view(target.layout()));
        } else {
            int bytes = width(a.dtype);
            long count = target.layout().shape().elements();
            for (long i = 0; i < count; ) {
                long ai = source.layout().index(i), bi = target.layout().index(i), run = 1;
                while (i + run < count && source.layout().index(i + run) == ai + run && target.layout().index(i + run) == bi + run) {
                    run++;
                }
                try (var av = a.buffer.slice(ai * bytes, run * bytes);
                     var bv = b.buffer.slice(bi * bytes, run * bytes)) {
                    encoder.copy(av, bv);
                }
                i += run;
            }
        }
    }

    @Override
    public Completion upload(Buffer target, float[] source) {
        return upload(target, source, DType.FP32, source.length);
    }

    @Override
    public Completion upload(Buffer target, int[] source) {
        return upload(target, source, DType.INT32, source.length);
    }

    @Override
    public Completion upload(Buffer target, boolean[] source) {
        return upload(target, source, DType.BOOL, source.length);
    }

    @Override
    public Completion upload(Buffer target, short[] source) {
        if (!target.dtype().isLowPrecision()) {
            throw new IllegalArgumentException("Raw shorts require FP16/BF16");
        }
        return upload(target, source, target.dtype(), source.length);
    }

    private Completion upload(Buffer target, Object values, DType dtype, int count) {
        Allocation allocation = own(target);
        if (allocation.dtype != dtype || allocation.elements != count) {
            throw new IllegalArgumentException("Upload type/count mismatch");
        }
        if (count == 0) {
            return Completion.completed();
        }
        ByteBuffer bytes = ByteBuffer.allocate(Math.toIntExact(allocation.buffer.bytes())).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < count; i++) {
            switch (dtype) {
                case FP32 -> bytes.putFloat(((float[]) values)[i]);
                case INT32 -> bytes.putInt(((int[]) values)[i]);
                case BOOL -> bytes.putInt(((boolean[]) values)[i] ? 1 : 0);
                case FP16, BF16 -> bytes.putShort(((short[]) values)[i]);
            }
        }
        return submit(e -> e.upload(allocation.buffer, bytes.array()), () -> {
        });
    }

    @Override
    public Completion download(KernelTensor source, float[] target) {
        return download(source, target, DType.FP32, target.length);
    }

    @Override
    public Completion download(KernelTensor source, int[] target) {
        return download(source, target, DType.INT32, target.length);
    }

    @Override
    public Completion download(KernelTensor source, boolean[] target) {
        return download(source, target, DType.BOOL, target.length);
    }

    @Override
    public Completion download(KernelTensor source, short[] target) {
        if (!source.buffer().dtype().isLowPrecision()) {
            throw new IllegalArgumentException("Raw shorts require FP16/BF16");
        }
        return download(source, target, source.buffer().dtype(), target.length);
    }

    private Completion download(KernelTensor source, Object target, DType dtype, int count) {
        if (capture != null) {
            throw new UnsupportedOperationException("Host readbacks cannot run during command capture");
        }
        Allocation allocation = own(source.buffer());
        if (allocation.dtype != dtype || source.layout().shape().elements() != count) {
            throw new IllegalArgumentException("Download type/count mismatch");
        }
        if (count == 0) {
            return Completion.completed();
        }
        try (var encoder = gpu.encoder()) {
            var readback = encoder.download(allocation.buffer);
            return submitted(encoder, () -> {
                ByteBuffer bytes = ByteBuffer.wrap(readback.bytes()).order(ByteOrder.LITTLE_ENDIAN);
                for (int i = 0; i < count; i++) {
                    int index = Math.toIntExact(source.layout().index(i) * width(dtype));
                    switch (dtype) {
                        case FP32 -> ((float[]) target)[i] = bytes.getFloat(index);
                        case INT32 -> ((int[]) target)[i] = bytes.getInt(index);
                        case BOOL -> ((boolean[]) target)[i] = bytes.getInt(index) != 0;
                        case FP16, BF16 -> ((short[]) target)[i] = bytes.getShort(index);
                    }
                }
            });
        }
    }

    @Override
    public Completion randomNormal(Buffer target, long seed, long start, float deviation) {
        throw new UnsupportedOperationException("GPU normal initialization is not implemented yet; upload explicit weights");
    }

    @Override
    public boolean supportsSampling(org.dynamisengine.nn.ops.SamplingOptions options, long rows, long vocabulary) {
        return (mode == GpuMode.THROUGHPUT || options.greedySelection())
                && GpuSamplingKernels.supports(gpu.capabilities(), options, rows, vocabulary);
    }

    private Completion submit(Consumer<GpuCommandEncoder> encode, Runnable publish) {
        ensureOpen();
        if (capture != null) {
            encode.accept(capture);
            return Completion.completed();
        }
        try (var encoder = gpu.encoder()) {
            encode.accept(encoder);
            return submitted(encoder, publish);
        }
    }

    private Completion submitted(GpuCommandEncoder encoder, Runnable publish) {
        for (var iterator = pending.iterator(); iterator.hasNext(); ) {
            var completion = iterator.next();
            if (completion.isDone()) {
                completion.await();
                iterator.remove();
            }
        }
        var completion = new GpuCompletion(gpu.queue().submit(encoder), publish);
        pending.add(completion);
        return completion;
    }

    private Allocation own(Buffer buffer) {
        ensureOpen();
        if (!(buffer instanceof Allocation a) || a.owner != this || a.isClosed()) {
            throw new IllegalArgumentException("Buffer is not owned by this live GPU backend");
        }
        return a;
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("GPU backend is closed");
        }
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        RuntimeException failure = null;
        for (var completion : pending) {
            try {
                completion.await();
            } catch (RuntimeException error) {
                if (failure == null) {
                    failure = error;
                } else if (failure != error) {
                    failure.addSuppressed(error);
                }
            }
        }
        pending.clear();
        if (capture != null) {
            capture.close();
        }
        for (var resource : List.copyOf(inferenceResources).reversed()) {
            try {
                resource.close();
            } catch (Exception error) {
                if (failure == null) {
                    failure = new IllegalStateException("GPU inference close failed", error);
                } else {
                    failure.addSuppressed(error);
                }
            }
        }
        for (var allocation : Set.copyOf(allocations)) {
            allocation.close();
        }
        for (AutoCloseable resource : new AutoCloseable[]{training, sampling, tensors, neural, quantized, layoutCopies, throughputGemm, elementwise, exactGemm, blas, gpu}) {
            if (resource != null) {
                try {
                    resource.close();
                } catch (Exception error) {
                    if (failure == null) {
                        failure = new IllegalStateException("GPU close failed", error);
                    } else if (failure != error) {
                        failure.addSuppressed(error);
                    }
                }
            }
        }
        closed = true;
        if (failure != null) {
            throw failure;
        }
    }

    private final class Allocation implements Buffer {
        private final GpuBackend owner = GpuBackend.this;
        private final GpuBuffer buffer;
        private final DType dtype;
        private final long elements;
        private boolean released;

        Allocation(GpuBuffer buffer, DType dtype, long elements) {
            this.buffer = buffer;
            this.dtype = dtype;
            this.elements = elements;
        }

        @Override
        public Device device() {
            return device;
        }

        @Override
        public DType dtype() {
            return dtype;
        }

        @Override
        public long elements() {
            return elements;
        }

        @Override
        public boolean isClosed() {
            return released;
        }

        @Override
        public void close() {
            if (!released) {
                buffer.close();
                released = true;
                allocations.remove(this);
            }
        }
    }
}

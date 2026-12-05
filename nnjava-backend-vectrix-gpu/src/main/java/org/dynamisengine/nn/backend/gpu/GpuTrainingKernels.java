package org.dynamisengine.nn.backend.gpu;

import java.util.EnumMap;
import java.util.List;
import java.util.Map;

import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.kit.AccuracyContract;
import org.dynamisengine.nn.gpu.primitives.CrossEntropy;
import org.dynamisengine.nn.gpu.primitives.Optimizer;
import org.dynamisengine.nn.gpu.primitives.Precision;
import org.dynamisengine.nn.backend.KernelCall;
import org.dynamisengine.nn.backend.KernelTensor;
import org.dynamisengine.nn.backend.Operation;
import org.dynamisengine.nn.backend.OptimizerCall;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.vectrix.compute.GpuLoss;
import org.dynamisengine.vectrix.compute.GpuOptim;

/**
 * Released loss/update kernels, with device-only NNJava masking, normalization and layouts.
 */
final class GpuTrainingKernels implements AutoCloseable {
    // Counts of zero/one FP32 values are exact within this domain, including tree reductions.
    static final long MAX_ROWS = 1L << 24;
    private final GpuBackend backend;
    private final GpuDevice device;
    private final GpuMode mode;
    private final GpuTensorKernels tensors;
    private final Map<OptimizerCall.Kind, AccuracyContract> contracts = new EnumMap<>(OptimizerCall.Kind.class);
    private final Map<OptimizerCall.Kind, String> tiers = new EnumMap<>(OptimizerCall.Kind.class);
    private GpuLoss exactLoss;
    private GpuOptim exactOptimizer;
    private CrossEntropy throughputLoss;
    private Optimizer throughputOptimizer;

    GpuTrainingKernels(GpuBackend backend, GpuDevice device, GpuMode mode, GpuTensorKernels tensors) {
        this.backend = backend;
        this.device = device;
        this.mode = mode;
        this.tensors = tensors;
    }

    static boolean handles(Operation op) {
        return op == Operation.CROSS_ENTROPY || op == Operation.CROSS_ENTROPY_BACKWARD;
    }

    static boolean supports(KernelCall call) {
        var shape = call.inputs().getFirst().layout().shape();
        long width = shape.dimension(shape.rank() - 1);
        return width <= GpuLoss.MAX_ROW && shape.elements() / width <= MAX_ROWS;
    }

    private static AccuracyContract lossContract(Operation operation) {
        return new AccuracyContract(operation.name(), List.of("FP32 logits/upstream", "INT32 targets"),
                "CrossEntropy per-row kernels; exact valid count through 2^24 rows; FP32 row scaling and fixed-tree reduction", "FP32", AccuracyContract.Order.DEVICE,
                AccuracyContract.Bound.formula("Per-row error: CrossEntropy.contract(). Ignored rows exactly +0. Normalizer and seed/products each round once in FP32. "
                        + "For R nonignored scaled rows, reduction adds at most gamma(R-1)*sum(abs(scaled rows)), gamma(k)=k*2^-24/(1-k*2^-24), "
                        + "in addition to propagated per-row/scaling errors, absent overflow/underflow. R=0 returns +0; no whole-model error bound is implied."),
                "CrossEntropy.lossExact, then NNJava ignore/none/sum/mean and upstream-gradient semantics");
    }

    Map<OptimizerCall.Kind, AccuracyContract> optimizerContracts() {
        return Map.copyOf(contracts);
    }

    Map<OptimizerCall.Kind, String> optimizerTiers() {
        return Map.copyOf(tiers);
    }

    private KernelTensor op(GpuCommandEncoder e, GpuScratch scratch, Operation operation, DType dtype, Shape shape, KernelTensor... inputs) {
        var output = scratch.tensor(dtype, shape);
        backend.encode(e, new KernelCall(operation, List.of(inputs), output, 0));
        return output;
    }

    private KernelTensor scalar(GpuCommandEncoder e, GpuScratch scratch, float value) {
        var result = scratch.tensor(Shape.of());
        backend.fill(e, result, value);
        return result;
    }

    private KernelTensor integer(GpuCommandEncoder e, GpuScratch scratch, int value) {
        var result = scratch.tensor(DType.INT32, Shape.of());
        backend.fillWord(e, result, value);
        return result;
    }

    void loss(GpuCommandEncoder e, KernelCall call) {
        var shape = call.inputs().getFirst().layout().shape();
        int width = Math.toIntExact(shape.dimension(shape.rank() - 1));
        int rows = Math.toIntExact(shape.elements() / width);
        if (rows == 0) {
            backend.fill(e, call.output(), 0);
            return;
        }
        boolean backward = call.operation() == Operation.CROSS_ENTROPY_BACKWARD;
        String reduction = call.attributes().text("reduction");
        try (var scratch = new GpuScratch(backend)) {
            var logits = GpuScratch.flat(scratch.packed(e, call.inputs().getFirst(), true), Shape.of(rows, width));
            var targets = GpuScratch.flat(scratch.packed(e, call.inputs().get(1), true), Shape.of(rows));
            var zero = scalar(e, scratch, 0);
            var one = scalar(e, scratch, 1);
            var ignore = integer(e, scratch, call.attributes().intValue("ignore"));
            var ignored = op(e, scratch, Operation.EQUAL, DType.BOOL, Shape.of(rows), targets, ignore);
            var safeTargets = op(e, scratch, Operation.WHERE, DType.INT32, Shape.of(rows), ignored, integer(e, scratch, 0), targets);
            // Validate every nonignored target on the device, including -1 when it is not the ignore index.
            tensors.validateIndices(e, safeTargets, width, scratch);
            KernelTensor scale = one;
            if (reduction.equals("mean")) {
                var valid = op(e, scratch, Operation.NOT, DType.BOOL, Shape.of(rows), ignored);
                var flags = op(e, scratch, Operation.CAST, DType.FP32, Shape.of(rows), valid);
                var count = op(e, scratch, Operation.SUM, DType.FP32, Shape.of(), flags);
                var empty = op(e, scratch, Operation.EQUAL, DType.BOOL, Shape.of(), count, zero);
                var denominator = op(e, scratch, Operation.WHERE, DType.FP32, Shape.of(), empty, one, count);
                scale = op(e, scratch, Operation.DIVIDE, DType.FP32, Shape.of(), one, denominator);
            }
            var losses = scratch.tensor(Shape.of(rows));
            var gradient = backward ? scratch.tensor(Shape.of(rows, width)) : null;
            if (mode == GpuMode.EXACT) {
                if (exactLoss == null) {
                    exactLoss = new GpuLoss(device);
                }
                if (backward) {
                    exactLoss.crossEntropyBackward(e, rows, backend.storage(logits), 0, width, width,
                            backend.storage(safeTargets), 0, 1, backend.storage(gradient), 0, width);
                } else {
                    exactLoss.crossEntropy(e, rows, backend.storage(logits), 0, width, width, backend.storage(safeTargets), 0, backend.storage(losses), 0);
                }
            } else {
                if (throughputLoss == null) {
                    throughputLoss = CrossEntropy.create(device);
                }
                var mapped = op(e, scratch, Operation.WHERE, DType.INT32, Shape.of(rows), ignored, integer(e, scratch, CrossEntropy.IGNORE), targets);
                throughputLoss.encode(e, backend.storage(logits), backend.storage(mapped), backend.storage(losses),
                        gradient == null ? null : backend.storage(gradient), 1, CrossEntropy.Shape.of(rows, width));
            }
            if (backward) {
                var upstream = scratch.packed(e, call.inputs().get(2), true);
                upstream = GpuScratch.flat(upstream, reduction.equals("none") ? Shape.of(rows) : Shape.of());
                // Preserve CPU ordering: form (1 / valid) * upstream before multiplying each gradient.
                var seed = op(e, scratch, Operation.MULTIPLY, DType.FP32, upstream.layout().shape(), scale, upstream);
                var factors = GpuScratch.flat(seed, reduction.equals("none") ? Shape.of(rows, 1) : Shape.of());
                var scaled = op(e, scratch, Operation.MULTIPLY, DType.FP32, Shape.of(rows, width), gradient, factors);
                var output = GpuScratch.flat(call.output(), Shape.of(rows, width));
                backend.encode(e, new KernelCall(Operation.WHERE, List.of(GpuScratch.flat(ignored, Shape.of(rows, 1)), zero, scaled), output, 0));
            } else {
                var masked = op(e, scratch, Operation.WHERE, DType.FP32, Shape.of(rows), ignored, zero, losses);
                if (reduction.equals("none")) {
                    backend.copy(e, masked, GpuScratch.flat(call.output(), Shape.of(rows)));
                } else {
                    // CPU scales each row before its serial sum; SUM_TO retains that order in exact mode.
                    var scaled = op(e, scratch, Operation.MULTIPLY, DType.FP32, Shape.of(rows), masked, scale);
                    backend.encode(e, new KernelCall(Operation.SUM_TO, List.of(scaled), call.output(), 0));
                }
            }
            backend.selected(call.operation(), mode == GpuMode.EXACT ? "vectrix-gpu + device masking/reduction" : "nnjava-gpu-primitives",
                    mode == GpuMode.EXACT ? GpuNeuralKernels.exactContract(call.operation()) : lossContract(call.operation()));
        }
    }

    void update(GpuCommandEncoder e, OptimizerCall call) {
        var h = call.settings();
        int n = Math.toIntExact(call.parameter().layout().shape().elements());
        try (var scratch = new GpuScratch(backend)) {
            var gradient = scratch.packed(e, call.gradient(), mode == GpuMode.THROUGHPUT);
            var p = call.parameter();
            var m = call.slots().getFirst();
            var v = h.kind() == OptimizerCall.Kind.ADAMW ? call.slots().get(1) : null;
            if (mode == GpuMode.EXACT) {
                if (exactOptimizer == null) {
                    exactOptimizer = new GpuOptim(device);
                }
                if (v != null) {
                    exactOptimizer.adamW(e, backend.storage(p), p.layout().offset(), backend.storage(gradient), gradient.layout().offset(),
                            backend.storage(m), m.layout().offset(), backend.storage(v), v.layout().offset(), n,
                            h.learningRate(), h.beta1(), h.beta2(), h.epsilon(), h.weightDecay(), h.step());
                } else {
                    exactOptimizer.sgd(e, backend.storage(p), p.layout().offset(), backend.storage(gradient), gradient.layout().offset(),
                            backend.storage(m), m.layout().offset(), n, h.learningRate(), h.beta1(), h.weightDecay(), h.nesterov());
                }
                contracts.put(h.kind(), new AccuracyContract(h.kind().name(), List.of("FP32 parameters/gradients/state"), "FP32, Vectrix fused CPU order", "FP32",
                        AccuracyContract.Order.FIXED, AccuracyContract.Bound.exact(), "Vectrix 5.0.0-alpha.1 nn.Optim." + (v == null ? "sgd" : "adamW")));
                tiers.put(h.kind(), "vectrix-gpu");
            } else {
                if (throughputOptimizer == null) {
                    throughputOptimizer = Optimizer.create(device);
                }
                var pp = scratch.packed(e, p, true);
                var mm = scratch.packed(e, m, true);
                var vv = v == null ? null : scratch.packed(e, v, true);
                if (v != null) {
                    throughputOptimizer.adamW(e, backend.storage(pp), backend.storage(gradient), Precision.FP32, backend.storage(mm), backend.storage(vv),
                            null, null, n, new Optimizer.AdamW(h.learningRate(), h.beta1(), h.beta2(), h.epsilon(), h.weightDecay()), h.step());
                } else {
                    throughputOptimizer.sgd(e, backend.storage(pp), backend.storage(gradient), Precision.FP32, backend.storage(mm), null, null, n,
                            new Optimizer.Sgd(h.learningRate(), h.beta1(), h.weightDecay(), h.nesterov()));
                }
                if (pp != p) {
                    backend.copy(e, pp, p);
                }
                if (mm != m) {
                    backend.copy(e, mm, m);
                }
                if (vv != v) {
                    backend.copy(e, vv, v);
                }
                contracts.put(h.kind(), Optimizer.contract());
                tiers.put(h.kind(), "nnjava-gpu-primitives");
            }
        }
    }

    @Override
    public void close() throws Exception {
        Exception failure = null;
        for (var resource : new AutoCloseable[]{exactLoss, exactOptimizer, throughputLoss, throughputOptimizer}) {
            if (resource != null) {
                try {
                    resource.close();
                } catch (Exception error) {
                    if (failure == null) {
                        failure = error;
                    } else {
                        failure.addSuppressed(error);
                    }
                }
            }
        }
        if (failure != null) {
            throw failure;
        }
    }
}

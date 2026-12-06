package org.dynamisengine.nn.gpu.primitives;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.AccuracyContract;
import org.dynamisengine.gpu.api.compute.kit.Checks;
import org.dynamisengine.gpu.api.compute.kit.KitOptions;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;
import org.dynamisengine.gpu.api.compute.kit.PipelineSet;
import org.dynamisengine.gpu.api.compute.kit.ReplayBounds;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Elements;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Epilogue;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Input;
import org.dynamisengine.nn.gpu.primitives.GemmF16.Shape;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Matrix multiply with block-quantized weights (1.9.0): {@code C = epilogue(alpha * A * W^T + beta * C)}, with A
 * ({@code m x k}) FP16 or BF16 activations, W a packed {@link QuantizedMatrix} ({@code n x k}, the weights of a linear
 * layer, as {@link Quantize} or {@link QuantizedMatrix#quantize} writes it) dequantized inside the kernel, and C in FP32
 * or FP16. The shape is a {@link GemmF16.Shape} with B transposed ({@code n} and {@code k} those of W; {@code ldb} is
 * not used), optionally a batch of A and C sharing W; the {@link GemmF16.Epilogue}s apply as in {@code GemmF16}.
 * <p>
 * <b>Why:</b> decode is limited by memory bandwidth, and 4-bit weights with block 32 take 0.28 of FP16's bytes.
 * <p>
 * <b>Accuracy.</b> Products of an activation and a code are exact in FP32, so each block's sum {@code s = sum a q}
 * depends only on its order, and the block adds {@code fl(d s)} (Q4M also {@code fl(m sum a)}) to its total; the K
 * formats (1.9.1) work by 32-element units the same way, with their sub-blocks' scales {@code D} and {@code M}. Both
 * algorithms fix every order, so the result is the same bits on every device: {@link #reference} computes them. Against
 * the FP32 product of A and the dequantized W the error is at most {@code (k + 2) 2^-24 sum |a w|} plus the blocks'
 * roundings; the quantization error itself is the format's ({@link QuantizedMatrix#errorBound}).
 */
public final class QuantizedGemm implements AutoCloseable {
    /** How the multiply is computed. */
    public enum Algorithm {
        /**
         * Decode ({@code m <= 16}): a row of W's units (blocks; 32 elements of a K format) is dealt to 32 lanes (unit
         * {@code u} to lane {@code u % 32}); each lane adds its units' terms in order, then the lanes combine in a
         * fixed tree.
         */
        SKINNY,
        /** Any m: 64 x 64 tiles, each element adding its units' terms in order. */
        TILED
    }

    /** The largest m {@link Algorithm#SKINNY} computes. */
    public static final int SKINNY_MAX_M = 16;
    static final int LANES = 32, SKINNY_COLUMNS = 16, TILE = 64;
    private static final List<Access> ACCESSES = List.of(Access.READ, Access.READ, Access.READ_WRITE, Access.READ, Access.READ, Access.READ);

    static final String FUSED_FFN_KERNEL = "gemm_q4k_fused_up_gate";
    static final QuantizedMatrix FUSED_FFN_WEIGHTS = new QuantizedMatrix(QuantizedMatrix.Format.Q4K, 256, 14336, 4096);
    private static final Dimensions FUSED_FFN_GROUPS = new Dimensions(FUSED_FFN_WEIGHTS.rows() / 8, 1, 1);
    private static final Shape DOWN_SHAPE = Shape.ofTransposedB(1, 4096, 14336, 1, 0);
    private static final Epilogue DOWN_EPILOGUE = Epilogue.NONE.withResidual();
    private static final Dimensions DOWN_GROUPS = new Dimensions(DOWN_SHAPE.n() / 2, 1, 1);
    private static final Shape KV_SHAPE = Shape.ofTransposedB(1, 1024, 4096, 1, 0);
    private static final Dimensions KV_GROUPS = new Dimensions(KV_SHAPE.n() / 2, 1, 1);
    private static final byte[] NO_PARAMETERS = new byte[0];

    private final GpuDevice device;
    /** The algorithms this instance runs. */
    private final List<Algorithm> algorithms;
    /** Pipelines by algorithm, format, block size and (SKINNY) rows tier, compiled on first use. */
    private final Map<String, GpuComputePipeline> pipelines = new java.util.HashMap<>();
    private final boolean dispatch;
    private final boolean reproducible = KitOptions.current().reproducible();
    private final Set<PrimitiveRoute> routes;
    private final boolean fusedQ4k;
    private final boolean packedSingle;
    private final Input input;
    private final Precision output;
    private final ParameterLayout layout;
    private PipelineSet placeholders;

    private QuantizedGemm(GpuDevice device, List<Algorithm> algorithms, boolean fixedDispatches, Input input, Precision output) {
        this.device = device; this.algorithms = algorithms; this.dispatch = algorithms.size() > 1; this.input = input; this.output = output;
        this.routes = PrimitiveRoute.forDevice(device);
        var caps = device.capabilities();
        this.fusedQ4k = routes.contains(PrimitiveRoute.FUSED_Q4K) && input == Input.FP16 && output == Precision.FP16
                && algorithms.contains(Algorithm.SKINNY) && fusedUpGateFits(caps);
        this.packedSingle = fixedDispatches && routes.contains(PrimitiveRoute.PACKED_PROJECTIONS)
                && input == Input.FP16 && output == Precision.FP16
                && caps.minSubgroupSize() == LANES && caps.maxSubgroupSize() == LANES
                && caps.shaderFeatures().contains(GpuCapabilities.SUBGROUP_SHUFFLE)
                && caps.maxGroupThreads() >= 64 && caps.maxGroupSize().x() >= 64
                && caps.maxGroupCount().x() >= DOWN_GROUPS.x() && caps.maxBufferBindings() >= 5;
        this.layout = ParameterLayout.of(GemmF16.KERNELS, kernel(Algorithm.SKINNY, Input.FP16, Precision.FP32));
    }

    /**
     * Both algorithms, selected for the shape and packed weights by {@link #algorithm(Shape, QuantizedMatrix)}.
     * The kernels use different fixed addition orders and match their respective CPU references for exact epilogues.
     * On M4 Max, selected short batches of two or four Q6_K products can use SKINNY where AUTO previously chose
     * TILED. Their different fixed summation orders can change the output's low bits. Forcing either algorithm pins
     * its order.
     * Reproducible mode selects TILED.
     */
    public static QuantizedGemm create(GpuDevice device, Input input, Precision output) {
        return compile(device, List.of(Algorithm.SKINNY, Algorithm.TILED), false, input, output);
    }

    /**
     * Selects algorithms for fixed dispatches. Eligible single-token projections may use a shape-specific pipeline
     * and a compact binding layout. Their recordings support replay with the original parameters, groups and
     * bindings. Use {@link #create(GpuDevice, Input, Precision)} for recordings that change individual dispatch
     * arguments. Recording-level fences, names, and tags retain their usual semantics.
     */
    public static QuantizedGemm createForFixedDispatches(GpuDevice device, Input input, Precision output) {
        return compile(device, List.of(Algorithm.SKINNY, Algorithm.TILED), true, input, output);
    }

    /** One algorithm for every shape. */
    public static QuantizedGemm create(GpuDevice device, Algorithm algorithm, Input input, Precision output) {
        return compile(device, List.of(Checks.notNull(algorithm, "algorithm")), false, input, output);
    }

    private static QuantizedGemm compile(GpuDevice device, List<Algorithm> algorithms, boolean fixedDispatches, Input input, Precision output) {
        Checks.notNull(device, "device"); Checks.notNull(input, "input"); Checks.notNull(output, "output");
        if (input == Input.FP32)
            throw new ComputeException(ComputeException.Code.UNSUPPORTED, "quantized GEMM takes FP16 or BF16 activations, whose products with codes are exact");
        if (!device.capabilities().dataTypes().containsAll(types(input, output)))
            throw new ComputeException(ComputeException.Code.UNSUPPORTED, "quantized GEMM with " + input + " activations and " + output + " C needs FP16");
        long shared = GemmF16.KERNELS.groupSharedBytes(kernel(Algorithm.TILED, input, output));
        if (algorithms.contains(Algorithm.TILED) && device.capabilities().maxGroupSharedBytes() < shared)
            throw new ComputeException(ComputeException.Code.UNSUPPORTED, "the quantized tiled GEMM needs " + shared + " bytes of group memory; the device has "
                    + device.capabilities().maxGroupSharedBytes());
        return new QuantizedGemm(device, List.copyOf(algorithms), fixedDispatches, input, output);
    }

    private static Set<String> types(Input input, Precision output) {
        return input == Input.FP16 || output == Precision.FP16 ? Set.of(GpuCapabilities.FP32, GpuCapabilities.FP16) : Set.of(GpuCapabilities.FP32);
    }

    /** The rows of A a SKINNY pipeline computes: 1, 4 or 16, so decode holds one row of accumulators. */
    static int rowsTier(int m) { return m <= 1 ? 1 : m <= 4 ? 4 : SKINNY_MAX_M; }

    /** The pipeline of {@code algorithm} for {@code w}'s format and block (and SKINNY's rows tier for m), compiled once. */
    private GpuComputePipeline pipeline(Algorithm algorithm, QuantizedMatrix w, int m) {
        int rows = algorithm == Algorithm.SKINNY ? rowsTier(m) : 0;
        String key = algorithm + "/" + w.format() + "/" + w.block() + "/" + rows;
        var p = pipelines.get(key);
        if (p == null) {
            Map<String, Object> constants = new java.util.HashMap<>(Map.of("QFORMAT", w.format().ordinal(), "QBLOCK", w.block()));
            if (algorithm == Algorithm.SKINNY) constants.put("QROWS", rows);
            p = device.pipeline(GemmF16.KERNELS.pipeline(kernel(algorithm, input, output), ACCESSES, types(input, output), Set.of(), constants));
            pipelines.put(key, p);
        }
        return p;
    }

    static String kernel(Algorithm algorithm, Input input, Precision output) {
        return "gemm_q_" + (algorithm == Algorithm.SKINNY ? "skinny" : "tiled") + (input == Input.BF16 ? "_bf16" : "")
                + (output == Precision.FP16 ? "_h" : "");
    }

    /**
     * The algorithm {@link #encode} runs for {@code s} with weights of a format other than Q6K. For any format use
     * {@link #algorithm(Shape, QuantizedMatrix)}.
     */
    public Algorithm algorithm(Shape s) {
        if (!dispatch) return algorithms.getFirst();
        return s.m() <= SKINNY_MAX_M && !reproducible ? Algorithm.SKINNY : Algorithm.TILED;
    }

    /** The algorithm {@link #encode} runs for {@code s} and the weights {@code w}. @since 1.15.0 */
    public Algorithm algorithm(Shape s, QuantizedMatrix w) {
        Checks.notNull(w, "weights");
        if (!dispatch) return algorithms.getFirst();
        return !reproducible && s.m() <= skinnyMaxM(w.format(), s)
                ? Algorithm.SKINNY : Algorithm.TILED;
    }

    /** The ordinary AUTO row cutoff for this device and precision pair. */
    private int skinnyMaxM(QuantizedMatrix.Format format, Shape s) {
        if (routes.contains(PrimitiveRoute.Q6K_ROWS) && format == QuantizedMatrix.Format.Q6K && s.k() >= 4096 && s.k() <= 8192) {
            return m4MaxQ6kRows(input, output, device.adapter().backend(), s);
        }
        return skinnyMaxM(format, s.n());
    }

    /** Only the tested Apple device profile uses these crossovers. The input conversion affects TILED's throughput. */
    static int m4MaxQ6kRows(Input input, Precision output, Backend backend, Shape s) {
        if (s.batch() == 4 && s.n() > 1024) {
            // Native Metal's BF16 TILED falls behind at 1025 columns. On MoltenVK the first tile above 1024
            // is competitive. At 16-bit FP outputs in particular, the winning widths form an interval.
            int bfLimit = backend == Backend.METAL ? 1536 : 1344;
            if (output == Precision.FP16) bfLimit = 1152;
            if (input == Input.BF16 && s.n() <= bfLimit && (backend == Backend.METAL || s.n() >= 1089)) return SKINNY_MAX_M;
            int fpLimit = output == Precision.FP16 ? 1280 : 1152;
            if (input == Input.FP16 && s.k() >= 5632 && s.n() >= 1089 && s.n() <= fpLimit) return SKINNY_MAX_M;
        }
        boolean pair = (input == Input.FP16 && output == Precision.FP16) || (input == Input.BF16 && output == Precision.FP32);
        if (!pair) return skinnyMaxM(QuantizedMatrix.Format.Q6K, s.n());
        // More independent activation matrices share W as batch rises, giving TILED more active groups.
        int widthLimit = switch (s.batch()) {
            case 1 -> 3200;
            case 2 -> {
                if (s.k() < 5632) yield 1600;
                yield input == Input.BF16 && backend == Backend.METAL ? 2048 : 1856;
            }
            default -> 1024;
        };
        return s.n() <= widthLimit ? SKINNY_MAX_M : 13;
    }

    /**
     * The portable SKINNY row cutoff when the width of W is unknown (1.15.0). This is 13 for Q6K and 16 otherwise.
     * For the selection on an actual device and shape, use {@link #algorithm(Shape, QuantizedMatrix)}.
     */
    public static int skinnyMaxM(QuantizedMatrix.Format format) {
        return Checks.notNull(format, "format") == QuantizedMatrix.Format.Q6K ? 13 : SKINNY_MAX_M;
    }

    /**
     * The portable SKINNY row cutoff at {@code n} output columns (1.15.0). For Q6K it is 16 up to 1024 columns
     * and 13 beyond. Other formats keep 16. The measured M4 Max profile can override this baseline;
     * {@link #algorithm(Shape, QuantizedMatrix)} reports the selected algorithm including that profile.
     */
    public static int skinnyMaxM(QuantizedMatrix.Format format, int n) {
        if (n <= 0) throw new IllegalArgumentException("n must be positive: " + n);
        return Checks.notNull(format, "format") == QuantizedMatrix.Format.Q6K && n <= 1024 ? SKINNY_MAX_M : skinnyMaxM(format);
    }

    public Input input() { return input; }
    public Precision output() { return output; }

    /** Records {@code C = alpha A W^T + beta C}. */
    public GpuCommandEncoder encode(GpuCommandEncoder encoder, GpuBuffer a, QuantizedMatrix w, GpuBuffer packed, GpuBuffer c, Shape s) {
        return encode(encoder, a, w, packed, c, s, Epilogue.NONE, null, null, null);
    }

    /** Records {@code C = epilogue(alpha A W^T + beta C)}; the epilogue's operands as in {@code GemmF16.encode}. */
    public GpuCommandEncoder encode(GpuCommandEncoder encoder, GpuBuffer a, QuantizedMatrix w, GpuBuffer packed, GpuBuffer c, Shape s,
            Epilogue epilogue, GpuBuffer bias, GpuBuffer gate, GpuBuffer residual) {
        Checks.notNull(w, "weights"); Checks.notNull(s, "shape"); Checks.notNull(epilogue, "epilogue");
        if (!s.transposeB() || s.transposeA()) throw new IllegalArgumentException("the weights are W^T, A is not transposed: " + s);
        if (s.n() != w.rows() || s.k() != w.cols()) throw new IllegalArgumentException("shape " + s.n() + "x" + s.k() + " does not match the weights " + w);
        if (s.strideB() != 0 && s.batch() > 1) throw new IllegalArgumentException("a batch shares the weights: strideB must be 0");
        Algorithm run = algorithm(s, w);
        if (run == Algorithm.SKINNY && s.m() > SKINNY_MAX_M) throw new IllegalArgumentException("SKINNY needs m <= " + SKINNY_MAX_M + ": " + s);
        Checks.range(a, 0, s.aElements(), input.bytes(), "A");
        Checks.range(packed, 0, w.bytes() / 4, 4, "weights");
        Checks.range(c, 0, s.cElements(), output.bytes(), "C");
        if (a.offset() % 4 != 0 || packed.offset() % 4 != 0) throw new IllegalArgumentException("A and the weights must start on 4 bytes");
        bias = operand(bias, epilogue.bias() != Epilogue.Bias.NONE, epilogue.bias() == Epilogue.Bias.ROW ? s.m() : s.n(), "bias");
        gate = operand(gate, epilogue.gated(), s.cElements(), "gate");
        residual = operand(residual, epilogue.residual(), s.cElements(), "residual");
        if (packedSingle && run == Algorithm.SKINNY
                && (w.format() == QuantizedMatrix.Format.Q4K || w.format() == QuantizedMatrix.Format.Q6K)
                && a.offset() % 16 == 0 && packed.offset() % 16 == 0 && c.offset() % 2 == 0) {
            if (DOWN_SHAPE.equals(s) && DOWN_EPILOGUE.equals(epilogue) && residual.offset() % 2 == 0)
                return encodePackedDown(encoder, a, packed, residual, c, w);
            if (KV_SHAPE.equals(s) && Epilogue.NONE.equals(epilogue))
                return encodePackedKv(encoder, a, packed, c, w);
        }
        byte[] params = layout.block().u32("m", s.m()).u32("n", s.n()).u32("k", s.k()).u32("lda", s.lda()).u32("ldb", s.k())
                .u32("ldc", s.ldc()).f32("alpha", s.alpha()).f32("beta", s.beta()).bool("transB", true).u32("strideA", s.strideA())
                .u32("strideB", 0).u32("strideC", s.strideC()).bool("transA", false).u32("bias", epilogue.bias().ordinal())
                .u32("act", epilogue.activation().ordinal()).bool("gated", epilogue.gated()).bool("residual", epilogue.residual())
                .u32("qparams", w.parameterOffset() / 4).u32("qhigh", w.highOffset() / 4).bytes();
        var groups = run == Algorithm.SKINNY ? new Dimensions(Math.ceilDiv(s.n(), SKINNY_COLUMNS), 1, s.batch())
                : new Dimensions(Math.ceilDiv(s.n(), TILE), Math.ceilDiv(s.m(), TILE), s.batch());
        return encoder.dispatch(pipeline(run, w, s.m()), Map.of(0, a, 1, packed, 2, c, 3, bias, 4, gate, 5, residual), params, groups,
                run == Algorithm.SKINNY ? "qgemm.skinny" : "qgemm.tiled");
    }

    private GpuCommandEncoder encodePackedKv(GpuCommandEncoder encoder, GpuBuffer a, GpuBuffer weights, GpuBuffer c,
            QuantizedMatrix w) {
        boolean q6 = w.format() == QuantizedMatrix.Format.Q6K;
        String kernel = q6 ? "gemm_q6k_kv" : "gemm_q4k_kv";
        var pipeline = fixedPipeline(kernel, w, false);
        var bindings = q6 ? Map.of(0, a, 1, weights, 2, weights, 3, c) : Map.of(0, a, 1, weights, 2, c);
        return encoder.dispatch(pipeline, bindings, NO_PARAMETERS, KV_GROUPS, q6 ? "qgemm.skinny.q6k.kv" : "qgemm.skinny.q4k.kv");
    }

    private GpuComputePipeline fixedPipeline(String kernel, QuantizedMatrix w, boolean residual) {
        return pipelines.computeIfAbsent(kernel, name -> {
            var slots = new java.util.ArrayList<BindingLayout.BufferBinding>();
            slots.add(new BindingLayout.BufferBinding(0, Access.READ, 2L * w.cols()));
            slots.add(new BindingLayout.BufferBinding(1, Access.READ, w.bytes()));
            if (w.format() == QuantizedMatrix.Format.Q6K)
                slots.add(new BindingLayout.BufferBinding(2, Access.READ, w.bytes()));
            if (residual) slots.add(new BindingLayout.BufferBinding(slots.size(), Access.READ, 2L * w.rows()));
            slots.add(new BindingLayout.BufferBinding(slots.size(), Access.WRITE, 2L * w.rows()));
            var library = GemmF16.KERNELS;
            return device.pipeline(new PipelineDescriptor(library.bundle(name), library.entryPoint(name),
                    new BindingLayout(slots, 0), library.localSize(name), Map.of(), types(input, output),
                    Set.of(GpuCapabilities.SUBGROUP_SHUFFLE), packedReplayBounds(w.format(), residual)));
        });
    }

    private static ReplayBounds packedReplayBounds(QuantizedMatrix.Format format,
            boolean residual) {
        if (format == QuantizedMatrix.Format.Q4K)
            return residual ? PrimitiveReplayBounds.fixed(16, 16, 2, 2) : PrimitiveReplayBounds.fixed(4, 4, 2);
        return residual ? PrimitiveReplayBounds.fixed(16, 16, 4, 2, 2) : PrimitiveReplayBounds.fixed(16, 16, 4, 2);
    }

    /** One SIMD group per output. Q6_K reads its high bits and scales through a second view of the same weights. */
    private GpuCommandEncoder encodePackedDown(GpuCommandEncoder encoder, GpuBuffer a, GpuBuffer weights, GpuBuffer residual,
            GpuBuffer c, QuantizedMatrix w) {
        boolean q6 = w.format() == QuantizedMatrix.Format.Q6K;
        String kernel = q6 ? "gemm_q6k_down" : "gemm_q4k_down";
        var pipeline = fixedPipeline(kernel, w, true);
        var bindings = q6 ? Map.of(0, a, 1, weights, 2, weights, 3, residual, 4, c) : Map.of(0, a, 1, weights, 2, residual, 3, c);
        return encoder.dispatch(pipeline, bindings, NO_PARAMETERS, DOWN_GROUPS, q6 ? "qgemm.skinny.q6k.down" : "qgemm.skinny.q4k.down");
    }

    /**
     * Experimental native M4 Max single-row FFN dispatch for FP16 activations and output. Each of the two
     * 14336-by-4096 Q4_K projections takes its SKINNY reduction order. The up product rounds to FP16,
     * exactly as if it had been stored; the gate applies SiLU in FP32, multiplies by that rounded up value,
     * then rounds the final result to FP16. Input and the two packed-weight views require 16-byte alignment.
     */
    public GpuCommandEncoder encodeFusedQ4kUpGate(GpuCommandEncoder encoder, GpuBuffer input, QuantizedMatrix up,
            GpuBuffer upPacked, QuantizedMatrix gate, GpuBuffer gatePacked, GpuBuffer output) {
        if (!supportsFusedQ4kUpGate())
            throw new ComputeException(ComputeException.Code.UNSUPPORTED, "fused Q4_K up/gate requires an opted-in profile and compatible FP16 SKINNY pipeline");
        if (!FUSED_FFN_WEIGHTS.equals(up) || !FUSED_FFN_WEIGHTS.equals(gate))
            throw new IllegalArgumentException("both FFN weights must be Q4_K, 14336 rows by 4096 columns");
        Checks.range(input, 0, up.cols(), this.input.bytes(), "input");
        Checks.range(upPacked, 0, up.bytes() / 16, 16, "up weights");
        Checks.range(gatePacked, 0, gate.bytes() / 16, 16, "gate weights");
        Checks.range(output, 0, up.rows(), this.output.bytes(), "output");
        if (input.offset() % 16 != 0 || upPacked.offset() % 16 != 0 || gatePacked.offset() % 16 != 0 || output.offset() % 2 != 0)
            throw new IllegalArgumentException("fused up/gate needs 16-byte-aligned inputs and FP16-aligned output");
        var pipeline = pipelines.computeIfAbsent(FUSED_FFN_KERNEL, name -> device.pipeline(fusedUpGateDescriptor()));
        return encoder.dispatch(pipeline, Map.of(0, input, 1, upPacked, 2, gatePacked, 3, output),
                NO_PARAMETERS, FUSED_FFN_GROUPS, "qgemm.skinny.q4k.fused-up-gate");
    }

    /** Whether this instance can run the profiled single-token fused projection. */
    public boolean supportsFusedQ4kUpGate() { return fusedQ4k; }

    static boolean fusedUpGateFits(GpuCapabilities caps) {
        // Each of the 256 lanes stores a float2 in shared memory. All four slots are storage buffers.
        return caps.dataTypes().containsAll(types(Input.FP16, Precision.FP16))
                && caps.maxGroupThreads() >= 256 && caps.maxGroupSize().x() >= 256
                && caps.maxGroupSharedBytes() >= 256L * 2 * Float.BYTES
                && caps.maxGroupCount().x() >= FUSED_FFN_GROUPS.x() && caps.maxBufferBindings() >= 4
                && caps.maxBufferBytes() >= FUSED_FFN_WEIGHTS.bytes() && caps.maxStorageRange() >= FUSED_FFN_WEIGHTS.bytes();
    }

    static PipelineDescriptor fusedUpGateDescriptor() {
        var weights = FUSED_FFN_WEIGHTS;
        var slots = List.of(new BindingLayout.BufferBinding(0, Access.READ, 2L * weights.cols()),
                new BindingLayout.BufferBinding(1, Access.READ, weights.bytes()),
                new BindingLayout.BufferBinding(2, Access.READ, weights.bytes()),
                new BindingLayout.BufferBinding(3, Access.WRITE, 2L * weights.rows()));
        var kernels = GemmF16.KERNELS;
        return new PipelineDescriptor(kernels.bundle(FUSED_FFN_KERNEL), kernels.entryPoint(FUSED_FFN_KERNEL),
                new BindingLayout(slots, 0), kernels.localSize(FUSED_FFN_KERNEL), Map.of(),
                types(Input.FP16, Precision.FP16), Set.of(), PrimitiveReplayBounds.fixed(16, 16, 16, 2));
    }

    private GpuBuffer operand(GpuBuffer buffer, boolean used, long elements, String name) {
        if (!used) {
            if (buffer != null) throw new IllegalArgumentException(name + " given, but the epilogue does not use it");
            if (placeholders == null) placeholders = PipelineSet.compile(device, List.of());
            return placeholders.placeholder();
        }
        if (buffer == null) throw new IllegalArgumentException("the epilogue needs " + name);
        Checks.range(buffer, 0, elements, output.bytes(), name);
        return buffer;
    }

    // --- the CPU reference -----------------------------------------------------------------------------------------

    /** Elements per unit, which the algorithms deal out and add terms by: a block, or 32 elements of a K format. */
    static int unit(QuantizedMatrix w) { return w.format().kQuant() ? 32 : w.block(); }

    /**
     * {@code acc} plus unit {@code u}'s term(s) for row i of A (matrix z) and row j of W: {@code fl(d s)},
     * {@code fl(fl(d s) + fl(m sum a))} (Q4M), {@code fl(fl(D s) - fl(M sum a))} (Q4K, Q5K), or for Q6K its two
     * sub-blocks' {@code fl(D s)} added in turn; each {@code s = sum a q} in order of k, the products exact.
     */
    private static float addUnit(float acc, Elements a, QuantizedMatrix w, byte[] packed, Shape s, int z, int i, int j, int u) {
        var f = w.format();
        int size = unit(w), parts = f == QuantizedMatrix.Format.Q6K ? 2 : 1, part = size / parts;
        for (int h = 0; h < parts; h++) {
            float sum = 0, sumA = 0;
            int c0 = u * size + h * part;
            for (int t = 0; t < part; t++) {
                float av = a.at(s.aIndex(z, i, c0 + t));
                sumA = sumA + av;
                sum = Math.fma(av, (float) w.code(packed, j, c0 + t), sum);   // an exact product
            }
            float term;
            if (f.kQuant()) {
                float[] dm = w.subBlockScale(packed, j, c0);
                term = dm[0] * sum;
                if (f != QuantizedMatrix.Format.Q6K) term = term - dm[1] * sumA;
            } else {
                term = w.parameter(packed, j, u, 0) * sum;
                if (f == QuantizedMatrix.Format.Q4M) term = term + w.parameter(packed, j, u, 1) * sumA;
            }
            acc = acc + term;
        }
        return acc;
    }

    private static float sum(Algorithm algorithm, Elements a, QuantizedMatrix w, byte[] packed, Shape s, int z, int i, int j) {
        int units = w.cols() / unit(w);
        if (algorithm == Algorithm.TILED) {
            float acc = 0;
            for (int u = 0; u < units; u++) acc = addUnit(acc, a, w, packed, s, z, i, j, u);
            return acc;
        }
        float[] part = new float[LANES];
        for (int u = 0; u < units; u++) part[u % LANES] = addUnit(part[u % LANES], a, w, packed, s, z, i, j, u);
        for (int wd = LANES / 2; wd > 0; wd /= 2) for (int t = 0; t < wd; t++) part[t] += part[t + wd];
        return part[0];
    }

    /**
     * The CPU result of {@code algorithm} with an FP32 C, bit for bit on every device:
     * {@code C = epilogue(fl(fl(alpha acc) + fl(beta c)))}, with {@code acc} the algorithm's sum of block terms. The
     * epilogue's GELU and SiLU use {@code Math.exp} (the device's {@code exp} differs; see {@code GemmF16}).
     */
    public static void reference(Algorithm algorithm, Elements a, QuantizedMatrix w, byte[] packed, float[] c, Shape s, Epilogue epilogue,
            float[] bias, float[] gate, float[] residual) {
        for (int z = 0; z < s.batch(); z++) {
            for (int i = 0; i < s.m(); i++) {
                for (int j = 0; j < s.n(); j++) {
                    float acc = sum(algorithm, a, w, packed, s, z, i, j);
                    int idx = (int) s.cIndex(z, i, j);
                    float r = s.beta() == 0 ? s.alpha() * acc : s.alpha() * acc + s.beta() * c[idx];
                    GemmF16.Operand b = bias == null ? x -> { throw new IllegalArgumentException("bias missing"); } : x -> bias[x];
                    c[idx] = GemmF16.epilogue(r, i, j, idx, epilogue, b, gate == null ? null : x -> gate[x], residual == null ? null : x -> residual[x]);
                }
            }
        }
    }

    /** As {@link #reference} with an FP16 C and FP16 epilogue operands (raw bits), rounded once to half. */
    public static void referenceF16(Algorithm algorithm, Elements a, QuantizedMatrix w, byte[] packed, short[] c, Shape s, Epilogue epilogue,
            short[] bias, short[] gate, short[] residual) {
        for (int z = 0; z < s.batch(); z++) {
            for (int i = 0; i < s.m(); i++) {
                for (int j = 0; j < s.n(); j++) {
                    float acc = sum(algorithm, a, w, packed, s, z, i, j);
                    int idx = (int) s.cIndex(z, i, j);
                    float r = s.beta() == 0 ? s.alpha() * acc : s.alpha() * acc + s.beta() * Float.float16ToFloat(c[idx]);
                    GemmF16.Operand b = bias == null ? x -> { throw new IllegalArgumentException("bias missing"); } : x -> Float.float16ToFloat(bias[x]);
                    c[idx] = Float.floatToFloat16(GemmF16.epilogue(r, i, j, idx, epilogue, b, gate == null ? null : x -> Float.float16ToFloat(gate[x]),
                            residual == null ? null : x -> Float.float16ToFloat(residual[x])));
                }
            }
        }
    }

    /** The contract of {@code algorithm} with {@code input} activations, writing {@code output} through {@code epilogue}. */
    public static AccuracyContract contract(Algorithm algorithm, Input input, Precision output, Epilogue epilogue) {
        String order = algorithm == Algorithm.SKINNY
                ? "FP32: per block s = sum a q in order of k (exact products), then fl(d s) [+ fl(m sum a)]; blocks dealt to 32 lanes, each in order, then a fixed tree"
                : "FP32: per block s = sum a q in order of k (exact products), then fl(d s) [+ fl(m sum a)]; blocks in order";
        String bound = "against A times the dequantized W: |C - exact| <= (k + 2) 2^-24 sum |a w|"
                + (epilogue.equals(Epilogue.NONE) ? "" : "; then the epilogue in FP32") + (output == Precision.FP16 ? "; then one rounding to half" : "");
        var b = epilogue.exact() ? new AccuracyContract.Bound(AccuracyContract.Bound.Kind.EXACT, 0, "bit for bit QuantizedGemm.reference; " + bound)
                : AccuracyContract.Bound.formula(bound + "; GELU and SiLU use the device's exp");
        return new AccuracyContract("QuantizedGemm " + algorithm + ", " + input + " activations, " + output + " C", List.of(input.name(), "Q8/Q4/Q4M blocks"),
                order, output + ", epilogue(fl(fl(alpha acc) + fl(beta c)))", AccuracyContract.Order.FIXED, b, "QuantizedGemm.reference");
    }

    @Override public void close() {
        var all = new java.util.ArrayList<AutoCloseable>(pipelines.values());
        all.add(placeholders);
        PipelineSet.closeAll(all.toArray(AutoCloseable[]::new));
    }
}

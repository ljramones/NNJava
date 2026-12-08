package org.dynamisengine.nn.runtime;

import java.util.List;
import org.dynamisengine.nn.backend.QuantizedWeightState;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.tensor.*;

/** Owned immutable inference weights. Retained handles share one provider allocation. */
public final class QuantizedWeights implements AutoCloseable {
    private static final java.util.concurrent.atomic.AtomicLong IDS = new java.util.concurrent.atomic.AtomicLong();
    private final Shared shared;
    private boolean closed;

    QuantizedWeights(ExecutionContext context, QuantizedWeightState.Spec spec, QuantizedWeightState state) {
        this(context, spec, state, null, null);
    }
    QuantizedWeights(ExecutionContext context, QuantizedWeightState.Spec spec, QuantizedWeightState state,
                     java.lang.foreign.Arena arena, java.lang.foreign.MemorySegment encoded) {
        shared = new Shared(context, spec, state, arena, encoded);
    }
    private QuantizedWeights(Shared shared) { this.shared = shared; shared.references++; }
    AutoCloseable resource() { return shared; }
    public QuantizedWeights retain() { ensureOpen(); return new QuantizedWeights(shared); }
    public QuantizedWeightState.Spec specification() { ensureOpen(); return shared.spec; }
    public ExecutionContext executionContext() { ensureOpen(); return shared.context; }
    public long residentBytes() { ensureOpen(); return shared.state.residentBytes(); }
    /** True if the original GGML blocks were kept at import ({@code retainEncodedBlocks}). */
    public boolean retainsEncodedBlocks() { ensureOpen(); return shared.encoded != null; }
    /**
     * The original little-endian GGML blocks this matrix was imported from, read-only, valid while the weights are
     * open. Requires import with {@code retainEncodedBlocks}; for export, for example to another inference engine.
     */
    public java.lang.foreign.MemorySegment encodedBlocks() {
        ensureOpen();
        if (shared.encoded == null) { throw new IllegalStateException("Encoded blocks were not retained at import"); }
        return shared.encoded.asReadOnly();
    }
    /** Opaque identity shared by retained handles, for deduplicating tied storage. */
    public long storageId() { ensureOpen(); return shared.id; }

    /** Projects the last axis; activations and outputs stay in the selected provider. No gradient tape. */
    public Tensor project(Tensor input) {
        ensureOpen(); shared.context.requireContext(input); inference();
        var shape = input.shape();
        if (input.dtype() != DType.FP32 || shape.rank() == 0 || shape.dimension(shape.rank() - 1) != shared.spec.columns() || shape.elements() == 0) {
            throw new IllegalArgumentException("Quantized projection requires nonempty FP32 [...," + shared.spec.columns() + "]");
        }
        var result = shape.prefix(shape.rank() - 1).append(shared.spec.rows());
        try (var packed = Ops.contiguous(input);
             var matrix = Ops.reshape(packed, Shape.of(shape.elements() / shared.spec.columns(), shared.spec.columns()))) {
            return execute(matrix, result, false);
        }
    }

    public Tensor gather(Tensor indices) {
        ensureOpen(); shared.context.requireContext(indices); inference();
        if (indices.dtype() != DType.INT32 || indices.shape().elements() == 0) {
            throw new IllegalArgumentException("Quantized embedding requires nonempty INT32 indices");
        }
        try (var packed = Ops.contiguous(indices)) { return execute(packed, indices.shape().append(shared.spec.columns()), true); }
    }

    private Tensor execute(Tensor input, Shape shape, boolean gather) {
        Tensor output = shared.context.empty(DType.FP32, shape);
        try {
            TensorAccess.beforeWrite(output);
            shared.context.enqueueExternal(() -> gather
                    ? shared.state.gather(TensorAccess.kernel(input), TensorAccess.kernel(output))
                    : shared.state.project(TensorAccess.kernel(input), TensorAccess.kernel(output)), List.of(input, output));
            return output;
        } catch (RuntimeException | Error error) { output.close(); throw error; }
    }
    private void inference() {
        if (shared.context.activeTape() != null) { throw new IllegalStateException("Quantized weights are inference-only"); }
    }
    private void ensureOpen() {
        shared.context.ensureOpen();
        if (closed || shared.closed) { throw new IllegalStateException("Quantized weights are closed"); }
    }
    @Override public void close() {
        shared.context.checkThread();
        if (!closed) { closed = true; if (--shared.references == 0) { shared.close(); } }
    }
    private static final class Shared implements AutoCloseable {
        final long id = IDS.incrementAndGet();
        final ExecutionContext context;
        final QuantizedWeightState.Spec spec;
        final QuantizedWeightState state;
        final java.lang.foreign.Arena arena;
        final java.lang.foreign.MemorySegment encoded;
        int references = 1;
        boolean closed;
        Shared(ExecutionContext context, QuantizedWeightState.Spec spec, QuantizedWeightState state,
               java.lang.foreign.Arena arena, java.lang.foreign.MemorySegment encoded) {
            this.context = context; this.spec = spec; this.state = state; this.arena = arena; this.encoded = encoded;
        }
        @Override public void close() {
            if (!closed) {
                closed = true;
                try { context.synchronize(); }
                finally {
                    try { state.close(); }
                    finally { try { if (arena != null) { arena.close(); } } finally { context.releaseResource(this); } }
                }
            }
        }
    }
}

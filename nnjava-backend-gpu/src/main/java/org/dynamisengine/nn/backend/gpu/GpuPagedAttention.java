package org.dynamisengine.nn.backend.gpu;

import java.nio.ByteOrder;
import java.util.Set;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.StridedView;
import org.dynamisengine.nn.gpu.primitives.AttentionF16;
import org.dynamisengine.nn.gpu.primitives.DecodeAttention;
import org.dynamisengine.gpu.kernels.Cast;
import org.dynamisengine.nn.gpu.primitives.PagedKvCache;
import org.dynamisengine.nn.gpu.primitives.Precision;
import org.dynamisengine.nn.backend.Completion;
import org.dynamisengine.nn.backend.KernelTensor;
import org.dynamisengine.nn.backend.PagedAttentionState;
import org.dynamisengine.nn.tensor.DType;

/**
 * One sequence over an upstream all-layer FP16 page pool. No NNJava numerical kernels.
 * <p>
 * Reproducible mode (the exact tier, contract v2 C2.8): passes of at most 16 rows run C2.4 ({@link DecodeAttention}), as
 * ExpressoInference's fast exact mode does, and the sequence holds exactly the live length. C2.4 attends the sequence's
 * key count, and its plan is a function of that count, so a recorded step is valid only at its own length: the session
 * records each decode step afresh (real replay is covered by throughput mode). Longer passes run AttentionF16's fixed-order
 * flash.
 */
final class GpuPagedAttention implements PagedAttentionState {
    private final GpuBackend backend;
    private final Config config;
    private final PagedKvCache cache;
    private final PagedKvCache.Sequence sequence;
    private final AttentionF16 attention;
    private final DecodeAttention c24;
    private final boolean exact;
    private final Cast cast;
    private final GpuBuffer lengths;
    private int valid;
    private boolean closed;

    GpuPagedAttention(GpuBackend backend, GpuDevice device, Config config) {
        this.backend = backend;
        this.config = config;
        this.exact = org.dynamisengine.gpu.api.compute.kit.KitOptions.current().reproducible();
        PagedKvCache pool = null;
        AttentionF16 fused = null;
        DecodeAttention decode = null;
        Cast conversion = null;
        GpuBuffer lengthBuffer = null;
        try {
            pool = PagedKvCache.create(device, new PagedKvCache.Config(config.layers(), config.kvHeads(), config.headDim(),
                    config.pageSize(), Math.ceilDiv(config.capacity(), config.pageSize())));
            fused = AttentionF16.create(device, Precision.FP32);
            if (!fused.fusedSupports(shape(config, 1, config.capacity()))) {
                throw new UnsupportedOperationException("Device cannot execute fused paged attention");
            }
            if (exact) {
                decode = DecodeAttention.create(device);
                int d = config.headDim();
                if (!decode.supported() || (d != 64 && d != 128 && d != 256)) {
                    throw new UnsupportedOperationException("Reproducible paged attention needs C2.4 decode attention (head dimension 64, 128 or 256)");
                }
            }
            conversion = Cast.create(device);
            lengthBuffer = device.allocate(new BufferDescriptor(4, Set.of(BufferUsage.STORAGE, BufferUsage.MAP_WRITE), Placement.SHARED, "nnjava-kv-length"));
            cache = pool;
            attention = fused;
            c24 = decode;
            cast = conversion;
            lengths = lengthBuffer;
            sequence = cache.newSequence();
        } catch (RuntimeException | Error error) {
            if (lengthBuffer != null) {
                lengthBuffer.close();
            }
            if (conversion != null) {
                conversion.close();
            }
            if (decode != null) {
                decode.close();
            }
            if (fused != null) {
                fused.close();
            }
            if (pool != null) {
                pool.close();
            }
            throw error;
        }
    }

    static AttentionF16.Shape shape(Config config, int queries, int keys) {
        return new AttentionF16.Shape(config.heads(), queries, keys, config.headDim(),
                (float) (1 / Math.sqrt(config.headDim())), queries > 1, config.kvHeads(), keys);
    }

    @Override
    public void prepare(int nextLength) {
        open();
        if (nextLength <= 0 || nextLength > config.capacity()) {
            throw new IllegalArgumentException("Invalid paged cache length");
        }
        // Reproducible mode keeps the sequence at the live length: C2.4 attends the sequence's key count.
        int reserved = exact ? nextLength : Math.multiplyExact(Math.ceilDiv(nextLength, config.pageSize()), config.pageSize());
        if (exact && reserved < sequence.tokens()) {
            cache.truncate(sequence, reserved);
        }
        if (reserved > sequence.tokens()) {
            backend.submitCommands(e -> cache.reserve(e, sequence, reserved - sequence.tokens())).await();
        }
        try (var mapping = lengths.map(Access.WRITE)) {
            mapping.bytes().order(ByteOrder.LITTLE_ENDIAN).putInt(nextLength);
        }
        valid = nextLength;
    }

    @Override
    public int reservedTokens() {
        open();
        return sequence.tokens();
    }

    @Override
    public long poolGeneration() {
        open();
        return cache.poolGeneration();
    }

    /** Grows the pools to {@code pages} (DynamisMLKernels' realloc-and-copy); the pool generation advances. */
    java.time.Duration growPools(int pages) {
        open();
        return cache.grow(pages);
    }

    int poolPages() {
        open();
        return cache.config().pages();
    }

    @Override
    public Completion attend(int layer, int position, KernelTensor query, KernelTensor key, KernelTensor value, KernelTensor output) {
        open();
        int time = Math.toIntExact(query.layout().shape().dimension(2));
        if (position < 0 || position + time != valid) {
            throw new IllegalStateException("Paged attention step was not prepared");
        }
        backend.recordingPositionLimit(sequence.tokens());
        return backend.submitCommands(e -> {
            try (var scratch = new GpuScratch(backend)) {
                var q = scratch.packed(e, query, true);
                var k = scratch.packed(e, key, true);
                var v = scratch.packed(e, value, true);
                var q16 = scratch.tensor(DType.FP16, q.layout().shape());
                var k16 = scratch.tensor(DType.FP16, k.layout().shape());
                var v16 = scratch.tensor(DType.FP16, v.layout().shape());
                convert(e, q, q16);
                convert(e, k, k16);
                convert(e, v, v16);
                cache.write(e, layer, sequence, position, backend.storage(k16), backend.storage(v16), time,
                        Math.multiplyExact(time, config.headDim()), config.headDim());
                if (exact && time <= 16) {
                    // C2.4: FP16 output, widened exactly to the caller's FP32 output.
                    var o16 = scratch.tensor(DType.FP16, output.layout().shape());
                    c24.encode(e, backend.storage(q16), cache, layer, sequence, backend.storage(o16), config.heads(), time, 0,
                            (float) (1 / Math.sqrt(config.headDim())));
                    long n = o16.layout().shape().elements();
                    cast.cast(e, Cast.Type.FP16, Cast.Type.FP32, backend.storage(o16), StridedView.contiguous(n), backend.storage(output),
                            StridedView.contiguous(n));
                    return;
                }
                // One-token decode uses a stable page-sized key domain, restricted by the live length word.
                int keys = time == 1 ? sequence.tokens() : valid;
                attention.encode(e, backend.storage(q16), cache, layer, sequence, backend.storage(output), shape(config, time, keys),
                        time == 1 ? lengths : null, config.heads());
            }
        });
    }

    private void convert(GpuCommandEncoder e, KernelTensor from, KernelTensor to) {
        long n = from.layout().shape().elements();
        cast.cast(e, Cast.Type.FP32, Cast.Type.FP16, backend.storage(from), StridedView.contiguous(n), backend.storage(to), StridedView.contiguous(n));
    }

    @Override
    public void reset() {
        open();
        cache.truncate(sequence, 0);
        valid = 0;
    }

    private void open() {
        if (closed) {
            throw new IllegalStateException("Paged cache is closed");
        }
    }

    @Override
    public void close() {
        if (!closed) {
            closed = true;
            try {
                sequence.close();
                cache.close();
            } finally {
                try {
                    lengths.close();
                    cast.close();
                } finally {
                    if (c24 != null) {
                        c24.close();
                    }
                    attention.close();
                    backend.releaseInferenceResource(this);
                }
            }
        }
    }
}

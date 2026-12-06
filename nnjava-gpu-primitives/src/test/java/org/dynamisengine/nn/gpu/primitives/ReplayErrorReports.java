package org.dynamisengine.nn.gpu.primitives;

import java.util.EnumSet;
import java.util.Map;
import java.util.function.Consumer;
import org.dynamisengine.gpu.api.compute.Access;
import org.dynamisengine.gpu.api.compute.BufferDescriptor;
import org.dynamisengine.gpu.api.compute.BufferUsage;
import org.dynamisengine.gpu.api.compute.Dimensions;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuComputePipeline;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuReadback;
import org.dynamisengine.gpu.api.compute.GpuRecording;
import org.dynamisengine.gpu.api.compute.KernelErrors;
import org.dynamisengine.gpu.api.compute.Placement;

/** Test-only equivalent of the decode token's per-RoPE error readbacks, in fixed, mappable slots. */
final class ReplayErrorReports implements AutoCloseable {
    private final GpuBuffer storage;
    private final GpuBuffer[] slots;

    ReplayErrorReports(GpuDevice device, int count) {
        storage = device.allocate(new BufferDescriptor((long) count * KernelErrors.BYTES,
                EnumSet.of(BufferUsage.TRANSFER_DESTINATION, BufferUsage.MAP_READ), Placement.SHARED));
        slots = new GpuBuffer[count];
        for (int i = 0; i < count; i++) slots[i] = storage.slice((long) i * KernelErrors.BYTES, KernelErrors.BYTES);
    }

    Consumer<GpuCommandEncoder> redirect(Consumer<GpuCommandEncoder> token) {
        return encoder -> {
            var wrapping = new Encoder(encoder);
            token.accept(wrapping);
            if (wrapping.checks != slots.length) throw new AssertionError("Expected " + slots.length + " checks, saw " + wrapping.checks);
        };
    }

    void verify(boolean injectedFault) {
        var bytes = new byte[KernelErrors.BYTES];
        try (var mapping = storage.map(Access.READ)) {
            var data = mapping.bytes();
            for (int i = 0; i < slots.length; i++) {
                data.get(bytes);
                var report = KernelErrors.parse(bytes);
                if (injectedFault) {
                    // RoPE reports DG_ERROR_INDEX exactly once for each invalid token, irrespective of head count.
                    if (report.codes() != 1 || report.firstIndex() != 0 || report.count() != 1)
                        throw new AssertionError("Missing injected position fault in slot " + i + ": " + report);
                } else if (report.any()) {
                    throw new AssertionError("GPU kernel reported an error in slot " + i + ": " + report);
                }
            }
        }
    }

    @Override public void close() {
        for (var slot : slots) slot.close();
        storage.close();
    }

    /** Forward all primitive commands used in decode; replace each status download with a same-position device copy. */
    private final class Encoder implements GpuCommandEncoder {
        private final GpuCommandEncoder encoder;
        private int checks;

        Encoder(GpuCommandEncoder encoder) { this.encoder = encoder; }
        @Override public GpuCommandEncoder upload(GpuBuffer dst, byte[] bytes) { encoder.upload(dst, bytes); return this; }
        @Override public GpuReadback download(GpuBuffer src) { return encoder.download(src); }
        @Override public GpuCommandEncoder copy(GpuBuffer src, GpuBuffer dst) { encoder.copy(src, dst); return this; }
        @Override public GpuCommandEncoder fill(GpuBuffer dst, int value) { encoder.fill(dst, value); return this; }
        @Override public GpuCommandEncoder resetErrors(GpuBuffer errors) { encoder.resetErrors(errors); return this; }
        @Override public GpuCommandEncoder checkErrors(GpuBuffer errors) {
            if (checks == slots.length) throw new AssertionError("Unexpected extra kernel error check");
            encoder.copy(errors, slots[checks++]); return this;
        }
        @Override public GpuCommandEncoder dispatch(GpuComputePipeline pipeline, Map<Integer, ? extends GpuBuffer> buffers,
                                                   byte[] parameters, Dimensions groups) {
            encoder.dispatch(pipeline, buffers, parameters, groups); return this;
        }
        @Override public GpuCommandEncoder dispatch(GpuComputePipeline pipeline, Map<Integer, ? extends GpuBuffer> buffers,
                                                   byte[] parameters, Dimensions groups, String label) {
            encoder.dispatch(pipeline, buffers, parameters, groups, label); return this;
        }
        @Override public GpuCommandEncoder dispatch(GpuComputePipeline pipeline, Map<Integer, ? extends GpuBuffer> buffers,
                                                   byte[] parameters, Dimensions groups, String label, GpuRecording.SubmissionCheck check) {
            encoder.dispatch(pipeline, buffers, parameters, groups, label, check); return this;
        }
        @Override public GpuCommandEncoder label(String label) { encoder.label(label); return this; }
        @Override public void close() { throw new UnsupportedOperationException("The surrounding token owns the encoder"); }
    }
}

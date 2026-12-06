package org.dynamisengine.nn.backend.gpu;

import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.nn.backend.KernelTensor;

/**
 * Three role-specific buffers reused in command order within one logical matrix product.
 * Each output slice is copied home before the next batch overwrites this workspace.
 * Closing the recording handles leaves native command retention responsible for completion.
 */
final class GpuGemmScratch implements AutoCloseable {
    enum Slot { LEFT, RIGHT, OUTPUT }

    private final GpuBackend backend;
    private final GpuScratch scratch;
    private final KernelTensor[] buffers = new KernelTensor[Slot.values().length];

    GpuGemmScratch(GpuBackend backend) {
        this.backend = backend;
        scratch = new GpuScratch(backend);
    }

    KernelTensor zeroOffset(GpuCommandEncoder encoder, KernelTensor tensor, Slot slot, boolean input) {
        if (tensor.layout().offset() == 0) {
            return tensor;
        }
        KernelTensor packed = buffers[slot.ordinal()];
        if (packed == null) {
            packed = scratch.tensor(tensor.buffer().dtype(), tensor.layout().shape());
            buffers[slot.ordinal()] = packed;
        } else if (packed.buffer().dtype() != tensor.buffer().dtype() || !packed.layout().shape().equals(tensor.layout().shape())) {
            throw new IllegalArgumentException("Matrix workspace role changed shape or dtype");
        }
        if (input) {
            backend.copy(encoder, tensor, packed);
        }
        return packed;
    }

    @Override
    public void close() {
        scratch.close();
    }
}

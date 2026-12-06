package org.dynamisengine.nn.gpu.primitives;

import java.util.Set;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.KitOptions;

/** Exercises forward-only and gradient submissions through the shared cross-entropy kernel. */
final class LossFixture implements AutoCloseable {
    private final GpuDevice device;
    private final CrossEntropy loss;

    LossFixture(GpuDevice device) {
        this.device = device;
        loss = new KitOptions(true, false).call(() -> CrossEntropy.create(device));
    }

    void crossEntropy(GpuCommandEncoder encoder, int rows, GpuBuffer logits, long off, int ld, int n,
            GpuBuffer targets, long targetOff, GpuBuffer losses, long lossOff) {
        loss.encode(encoder, logits, off, targets, targetOff, losses, lossOff, null, 0, 1f,
                new CrossEntropy.Shape(rows, n, ld, n));
    }

    void crossEntropyBackward(GpuCommandEncoder encoder, int rows, GpuBuffer logits, long off, int ld, int n,
            GpuBuffer targets, long targetOff, float scale, GpuBuffer gradient, long gradOff, int gradLd) {
        var shape = new CrossEntropy.Shape(rows, n, ld, gradLd);
        try (GpuBuffer losses = device.allocate(new BufferDescriptor(4L * rows,
                Set.of(BufferUsage.STORAGE), Placement.PRIVATE))) {
            loss.encode(encoder, logits, off, targets, targetOff, losses, 0, gradient, gradOff, scale, shape);
        }
    }

    public void close() { loss.close(); }
}

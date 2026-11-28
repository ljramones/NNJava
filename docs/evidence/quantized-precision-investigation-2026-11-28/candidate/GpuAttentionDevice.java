package org.dynamisengine.nn.backend.gpu;

import java.util.HashSet;
import java.util.Map;
import org.dynamisengine.gpu.api.compute.*;

/** Non-owning primitive-local feature view; the provider retains the complete device capabilities. */
final class GpuAttentionDevice implements GpuDevice {
    private final GpuDevice delegate;
    private final GpuCapabilities capabilities;

    private GpuAttentionDevice(GpuDevice delegate) {
        this.delegate = delegate;
        var c = delegate.capabilities();
        var features = new HashSet<>(c.shaderFeatures());
        features.remove(GpuCapabilities.SUBGROUP_MATRIX_F16);
        capabilities = new GpuCapabilities(c.maxBufferBytes(), c.maxStorageRange(), c.storageOffsetAlignment(),
                c.maxBufferBindings(), c.maxParameterBytes(), c.maxGroupSize(), c.maxGroupThreads(), c.maxGroupCount(),
                c.dataTypes(), features, c.timestamps(), c.minSubgroupSize(), c.maxSubgroupSize(), c.maxGroupSharedBytes());
    }

    static GpuDevice fp32Probabilities(GpuDevice device) {
        // 1.14.1's Metal matrix attention rounds unnormalized probabilities to FP16 before P*V,
        // even with FP32 output. Its portable path keeps those values in FP32. Limit this one
        // primitive's optional matrix feature; quantized GEMM and the provider are unaffected.
        return device.capabilities().shaderFeatures().contains(GpuCapabilities.SUBGROUP_MATRIX_F16)
                ? new GpuAttentionDevice(device) : device;
    }

    @Override public GpuAdapter adapter() { return delegate.adapter(); }
    @Override public GpuCapabilities capabilities() { return capabilities; }
    @Override public GpuBuffer allocate(BufferDescriptor descriptor) { return delegate.allocate(descriptor); }
    @Override public GpuComputePipeline pipeline(PipelineDescriptor descriptor) { return delegate.pipeline(descriptor); }
    @Override public GpuCommandEncoder encoder() { return delegate.encoder(); }
    @Override public GpuQueue queue() { return delegate.queue(); }
    @Override public GpuQueue queue(QueueKind kind) { return delegate.queue(kind); }
    @Override public GpuInterop interop() { return delegate.interop(); }
    @Override public GpuArena arena(BufferDescriptor descriptor) { return delegate.arena(descriptor); }
    @Override public GpuFence fence() { return delegate.fence(); }
    @Override public MemoryStats memoryStats() { return delegate.memoryStats(); }
    @Override public Map<String, MemoryUse> memoryByLabel() { return delegate.memoryByLabel(); }
    @Override public void close() { /* Borrowed view: the backend owns the underlying device. */ }
}

package org.dynamisengine.nn.gpu.primitives;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.test.compute.MockComputeProvider;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.SplittableRandom;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;
import org.dynamisengine.gpu.api.compute.kit.ReplayBounds;

import static org.junit.jupiter.api.Assertions.*;

class PagedKvCacheTest {
    @Test void nnjavaPositionPatchUsesReservedTokensEvenWithAPaddedPageTable() {
        String kernel = "kv_write";
        var library = GemmF16.KERNELS;
        var layout = ParameterLayout.of(library, kernel);
        var bounds = library.pipeline(kernel, List.of(Access.READ, Access.READ, Access.READ_WRITE,
                Access.READ_WRITE, Access.READ), Set.of(), Set.of()).replayBounds();
        var parameters = layout.block().u32("kvHeads", 1).u32("headDim", 2).u32("tokens", 2)
                .u32("position", 0).u32("pageSize", 32).u32("headStride", 4).u32("tokenStride", 2)
                .u32("gridX", 1).u32("reservedTokens", 7).bytes();
        var groups = new Dimensions(1, 1, 1);
        var regions = Map.of(0, new ReplayBounds.Region(1, 0, 8), 1, new ReplayBounds.Region(2, 0, 8),
                2, new ReplayBounds.Region(3, 0, 128), 3, new ReplayBounds.Region(4, 0, 128),
                4, new ReplayBounds.Region(5, 0, 16));
        var original = new ReplayBounds.Arguments(parameters, groups, regions);
        var patch = ByteBuffer.wrap(parameters).order(ByteOrder.LITTLE_ENDIAN);
        // NNJava looks up this offset in the release manifest and patches a copy of the recorded parameters.
        int at = library.parameterOffsets(kernel).get("position");
        for (int position = 0; position <= 5; position++) {
            patch.putInt(at, position);
            bounds.check(kernel, original, new ReplayBounds.Arguments(parameters, groups, regions));
        }
        var random = new SplittableRandom(41);
        for (int n = 0; n < 64; n++) {
            patch.putInt(at, 6 + random.nextInt(100));
            assertEquals(ComputeException.Code.INVALID_ARGUMENT, assertThrows(ComputeException.class,
                    () -> bounds.check(kernel, original, new ReplayBounds.Arguments(parameters, groups, regions))).code());
        }
        patch.putInt(at, 6).putInt(layout.offset("reservedTokens"), 8);
        assertThrows(ComputeException.class,
                () -> bounds.check(kernel, original, new ReplayBounds.Arguments(parameters, groups, regions)));
    }

    @Test void copyOnWriteReleasesThePoolsWhenTheRecordedCopiesComplete() {
        var driver = new MockComputeProvider.MockDriver();
        var adapter = new MockComputeProvider(driver).adapters().getFirst();
        try (var device = new CopyOnlyDevice(adapter.open())) {
            exerciseFork(device);
            assertEquals(4, driver.allocated);
            assertEquals(driver.allocated, driver.released, "all cache pools must be released before device.close()");
        }
    }

    static void exerciseFork(GpuDevice device) {
        var config = new PagedKvCache.Config(2, 1, 2, 32, 2);
        long size = config.pageBytes();
        try (var encoder = device.encoder()) {
            var reads = new GpuReadback[config.layers() * 2];
            try (var cache = PagedKvCache.create(device, config); var parent = cache.newSequence()) {
                cache.reserve(encoder, parent, 1);
                for (int layer = 0; layer < config.layers(); layer++) {
                    for (int kind = 0; kind < 2; kind++) {
                        var pool = kind == 0 ? cache.keys(layer) : cache.values(layer);
                        encoder.fill(pool, 0);
                        try (var original = pool.slice(parent.pages()[0] * size, size)) {
                            encoder.fill(original, 1 + layer * 2 + kind);
                        }
                    }
                }
                try (var child = cache.fork(parent)) {
                    cache.reserve(encoder, child, 1);
                    assertNotEquals(parent.pages()[0], child.pages()[0]);
                    for (int i = 0; i < reads.length; i++) {
                        var pool = i % 2 == 0 ? cache.keys(i / 2) : cache.values(i / 2);
                        try (var copied = pool.slice(child.pages()[0] * size, size)) {
                            reads[i] = encoder.download(copied);
                        }
                    }
                }
            }
            for (int layer = 0; layer < config.layers(); layer++) {
                for (String prefix : new String[]{"kv-keys-", "kv-values-"}) {
                    assertEquals(new MemoryUse(1, config.poolBytes()), device.memoryByLabel().get(prefix + layer),
                            "the encoder still owns the recorded copies");
                }
            }
            try (var sub = device.queue().submit(encoder)) {
                assertTrue(sub.await(Duration.ofSeconds(30)));
            }
            for (int i = 0; i < reads.length; i++) {
                var ints = ByteBuffer.wrap(reads[i].bytes()).order(ByteOrder.nativeOrder()).asIntBuffer();
                while (ints.hasRemaining()) assertEquals(i + 1, ints.get());
            }
        }
    }

    /** The mock executes real fills, copies and downloads. reserve() does not dispatch the KV write pipeline. */
    private record CopyOnlyDevice(GpuDevice delegate) implements GpuDevice {
        @Override public GpuAdapter adapter() { return delegate.adapter(); }
        @Override public GpuBuffer allocate(BufferDescriptor d) { return delegate.allocate(d); }
        @Override public java.util.Map<String, MemoryUse> memoryByLabel() { return delegate.memoryByLabel(); }
        @Override public GpuCommandEncoder encoder() { return delegate.encoder(); }
        @Override public GpuQueue queue() { return delegate.queue(); }
        @Override public void close() { delegate.close(); }
        @Override public GpuComputePipeline pipeline(PipelineDescriptor descriptor) {
            return new GpuComputePipeline() {
                @Override public GpuDevice device() { return CopyOnlyDevice.this; }
                @Override public PipelineDescriptor descriptor() { return descriptor; }
                @Override public void close() { }
            };
        }
    }
}

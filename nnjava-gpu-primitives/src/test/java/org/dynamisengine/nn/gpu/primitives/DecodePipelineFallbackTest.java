package org.dynamisengine.nn.gpu.primitives;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.KitOptions;
import org.dynamisengine.gpu.api.compute.spi.ComputeDevice;
import org.dynamisengine.gpu.api.compute.spi.ComputeDriver;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class DecodePipelineFallbackTest {
    @Test void logsTheFingerprintAndMatchOncePerOpenDevice() {
        var logger = java.util.logging.Logger.getLogger("org.dynamisengine.gpu.api.compute.kit.DeviceProfiles");
        var records = new ArrayList<String>();
        var handler = new java.util.logging.Handler() {
            @Override public void publish(java.util.logging.LogRecord record) { records.add(record.getMessage()); }
            @Override public void flush() {}
            @Override public void close() {}
        };
        logger.addHandler(handler);
        try {
            var adapter = new TestAdapter(new RecordingDriver(), Backend.METAL, "qualified", 40, true);
            try (var first = adapter.open(); var second = adapter.open();
                 var portable = new TestAdapter(new RecordingDriver()).open()) {
                for (GpuDevice device : List.of(first, first, second, portable, portable)) {
                    PrimitiveRoute.forDevice(device);
                }
                assertEquals(3, records.size());
                for (int i = 0; i < records.size(); i++) {
                    assertTrue(records.get(i).contains("matched=" + (i < 2)), records.get(i));
                    assertTrue(records.get(i).contains("coreCount=" + (i < 2 ? 40 : 0)), records.get(i));
                    assertTrue(records.get(i).contains("shaderFeatures="), records.get(i));
                }
            }
        } finally {
            logger.removeHandler(handler);
        }
    }

    @Test void cachesTheFixedTreeForOnlyTheUnsupportedTier() {
        var driver = new RecordingDriver();
        var tierFour = AttentionF16.Shape.of(4, 1, 32, 64).withKvHeads(1);
        var tierOne = AttentionF16.Shape.of(1, 1, 32, 64);
        var descriptor = new BufferDescriptor(tierFour.kBytes(), Set.of(BufferUsage.STORAGE), Placement.PRIVATE);
        try (var device = new TestAdapter(driver).open(); var attention = AttentionF16.create(device, Precision.FP32);
             var q = device.allocate(descriptor); var k = device.allocate(descriptor); var v = device.allocate(descriptor);
             var o = device.allocate(descriptor); var encoder = device.encoder()) {
            attention.encode(encoder, q, k, v, o, tierFour);
            attention.encode(encoder, q, k, v, o, tierFour);
            attention.encode(encoder, q, k, v, o, tierOne);
            assertEquals(List.of("attn_decode_wave_64_f32/4", "attn_decode_64_f32/4", "attn_decode_wave_64_f32/1"), driver.attempts);

            var tierEight = AttentionF16.Shape.of(8, 1, 32, 64).withKvHeads(1);
            var error = assertThrows(ComputeException.class, () -> attention.encode(encoder, q, k, v, o, tierEight));
            assertEquals(ComputeException.Code.NATIVE_ERROR, error.code());
            assertEquals("attn_decode_wave_64_f32/8", driver.attempts.getLast());
            try (var submission = device.queue().submit(encoder)) {
                assertTrue(submission.await(java.time.Duration.ofSeconds(1)));
            }
            assertEquals(List.of("attn_decode_64_f32", "attn_decode_64_f32", "attn_decode_wave_64_f32"), driver.dispatched);
        }
    }

    @Test void exactPagedDecodeChecksBoundsLayoutsAndCreationMode() {
        var fast = new KitOptions(false, false);
        var reproducible = new KitOptions(true, false);
        var driver = new RecordingDriver();
        var metal = new TestAdapter(driver, Backend.METAL, "unnamed qualified adapter", 40, true);
        try (var device = metal.open();
             var exact = fast.call(() -> AttentionF16.create(device, Precision.FP16));
             var pinned = reproducible.call(() -> AttentionF16.create(device, Precision.FP16));
             var fp32 = fast.call(() -> AttentionF16.create(device, Precision.FP32))) {
            for (int keys : new int[] {4_096, 4_225, 24_574, 24_703, 32_768, 33_281})
                assertEquals("attention.decode", reproducible.call(() -> pagedDispatch(driver, device, exact, keys, 64, false)));
            for (int keys : new int[] {4_097, 4_160, 4_224, 24_575, 24_576, 24_577, 24_702, 32_769, 32_896, 32_897, 33_024, 33_025, 33_280})
                assertEquals("attention.decode.exact256", reproducible.call(() -> pagedDispatch(driver, device, exact, keys, 64, false)));
            assertEquals("attention.decode", fast.call(() -> pagedDispatch(driver, device, pinned, 32769, 64, false)));
            assertEquals("attention.decode", pagedDispatch(driver, device, exact, 32769, 64, true));
            assertEquals("attention.decode", pagedDispatch(driver, device, exact, 32769, 32, false));
            assertEquals("attention.decode", pagedDispatch(driver, device, fp32, 32769, 64, false));
            assertEquals(1, driver.attempts.stream().filter(a -> a.equals("attn_decode_wave_128_full256/4")).count());
        }
        assertEquals(1, driver.releasedExact);
    }

    @Test void exactPagedDecodeRespectsAdapterAndPipelineSupport() {
        var driver = new RecordingDriver();
        var fast = new KitOptions(false, false);
        var adapters = List.of(new TestAdapter(driver, Backend.METAL, "Apple M4 Max", 32, true),
                new TestAdapter(driver, Backend.METAL, "Apple M4 Max", 40, true, 512),
                new TestAdapter(driver, Backend.VULKAN, "Apple M4 Max", 40, true),
                new TestAdapter(driver, Backend.METAL, "Apple M4 Max", 40, false));
        for (var adapter : adapters) {
            try (var device = adapter.open();
                 var attention = fast.call(() -> AttentionF16.create(device, Precision.FP16))) {
                assertEquals("attention.decode", pagedDispatch(driver, device, attention, 32769, 64, false));
            }
        }
        assertFalse(driver.attempts.contains("attn_decode_wave_128_full256/4"));

        var m4 = new TestAdapter(driver, Backend.METAL, "Apple M4 Max", 40, true);
        driver.exactFailure = ComputeException.Code.UNSUPPORTED;
        try (var device = m4.open(); var attention = fast.call(() -> AttentionF16.create(device, Precision.FP16))) {
            assertEquals("attention.decode", pagedDispatch(driver, device, attention, 32769, 64, false));
            assertEquals("attention.decode", pagedDispatch(driver, device, attention, 32896, 64, false));
        }
        assertEquals(1, driver.attempts.stream().filter(a -> a.equals("attn_decode_wave_128_full256/4")).count());
        driver.exactFailure = ComputeException.Code.NATIVE_ERROR;
        try (var device = m4.open(); var attention = fast.call(() -> AttentionF16.create(device, Precision.FP16))) {
            var error = assertThrows(ComputeException.class, () -> pagedDispatch(driver, device, attention, 32769, 64, false));
            assertEquals(ComputeException.Code.NATIVE_ERROR, error.code());
        }
        assertEquals(0, driver.releasedExact);
    }

    @Test void fusedProjectionNeedsBothOptInAndSufficientBufferAndWorkgroupLimits() {
        var driver = new RecordingDriver();
        var matched = new TestAdapter(driver, Backend.METAL, "unnamed qualified adapter", 40, true);
        var unregistered = new TestAdapter(driver, Backend.METAL, "Apple M4 Max", 0, true);
        for (var adapter : List.of(matched, unregistered)) {
            try (var device = adapter.open();
                 var gemm = QuantizedGemm.create(device, GemmF16.Input.FP16, Precision.FP16)) {
                assertEquals(adapter == matched, gemm.supportsFusedQ4kUpGate());
            }
        }
        var c = matched.capabilities();
        assertTrue(QuantizedGemm.fusedUpGateFits(c));
        assertFalse(QuantizedGemm.fusedUpGateFits(new GpuCapabilities(c.maxBufferBytes(), 16384,
                c.storageOffsetAlignment(), c.maxBufferBindings(), c.maxParameterBytes(), c.maxGroupSize(),
                c.maxGroupThreads(), c.maxGroupCount(), c.dataTypes(), c.shaderFeatures(), c.timestamps(),
                c.minSubgroupSize(), c.maxSubgroupSize(), c.maxGroupSharedBytes())));
        assertFalse(QuantizedGemm.fusedUpGateFits(new GpuCapabilities(c.maxBufferBytes(), c.maxStorageRange(),
                c.storageOffsetAlignment(), c.maxBufferBindings(), c.maxParameterBytes(), new Dimensions(128, 32, 32),
                c.maxGroupThreads(), c.maxGroupCount(), c.dataTypes(), c.shaderFeatures(), c.timestamps(),
                c.minSubgroupSize(), c.maxSubgroupSize(), c.maxGroupSharedBytes())));
    }

    private static String pagedDispatch(RecordingDriver driver, GpuDevice device, AttentionF16 attention, int keys, int page, boolean masked) {
        var config = new PagedKvCache.Config(1, 8, 128, page, Math.ceilDiv(keys, page));
        var shape = new AttentionF16.Shape(32, 1, keys, 128, (float) (1 / Math.sqrt(128)), true, 8, keys);
        var desc = new BufferDescriptor(shape.oBytes(Precision.FP32), Set.of(BufferUsage.STORAGE), Placement.PRIVATE);
        try (var cache = PagedKvCache.create(device, config); var sequence = cache.newSequence();
             var q = device.allocate(desc); var o = device.allocate(desc);
             var lengths = masked ? device.allocate(desc) : null; var encoder = device.encoder()) {
            driver.lastDecode = null; driver.lastCombine = null;
            cache.reserve(encoder, sequence, keys);
            attention.encode(encoder, q, cache, 0, sequence, o, shape, lengths, 1);
            try (var sub = device.queue().submit(encoder)) { assertTrue(sub.await(java.time.Duration.ofSeconds(1))); }
            var dispatch = driver.lastDecode;
            assertNotNull(dispatch);
            assertEquals(new Dimensions(1, 8, Math.ceilDiv(keys, keys <= 4_096 ? 128 : 256)), dispatch.groups());
            assertEquals("attention.combine", driver.lastCombine);
            return dispatch.label();
        }
    }

    private record TestAdapter(ComputeDriver driver, Backend backend, String name, int coreCount, boolean subgroups,
                               int groupThreads) implements GpuAdapter {
        TestAdapter(ComputeDriver driver, Backend backend, String name, int cores, boolean subgroups) {
            this(driver, backend, name, cores, subgroups, 1024);
        }
        TestAdapter(ComputeDriver driver) { this(driver, Backend.METAL, "test Metal", 0, true); }
        public String id() { return "test:" + backend; }
        public GpuDevice open() { return new ComputeDevice(this, driver); }
        public GpuCapabilities capabilities() {
            return new GpuCapabilities(1L << 28, 1L << 28, 16, 16, 128, new Dimensions(groupThreads, 256, 64), groupThreads,
                    new Dimensions(65535, 65535, 65535), Set.of("FP16", "FP32", "INT32", "BOOL"),
                    subgroups ? Set.of("ATOMIC_FLOAT32_ADD", "FUSED_FMA", "SUBGROUP_ARITHMETIC", "SUBGROUP_BALLOT",
                            "SUBGROUP_BASIC", "SUBGROUP_MATRIX_F16", "SUBGROUP_SHUFFLE", "SUBGROUP_VOTE") : Set.of(), false, 32, 32, 32768);
        }
    }

    /** Only pipeline creation and command recording are exercised. */
    private static final class RecordingDriver implements ComputeDriver {
        final List<String> attempts = new ArrayList<>();
        final List<String> dispatched = new ArrayList<>();

        private final Object exactPipeline = new Object();
        Dispatch lastDecode;
        String lastCombine;
        int releasedExact;
        ComputeException.Code exactFailure;

        public Object pipeline(PipelineDescriptor d) {
            if (d.entryPoint().startsWith("attn_decode_")) {
                int tier = d.specialization().get(0);
                attempts.add(d.entryPoint() + "/" + tier);
                if (d.entryPoint().equals("attn_decode_wave_128_full256")) {
                    if (exactFailure != null) throw new ComputeException(exactFailure, "injected full-partition compiler result");
                    return exactPipeline;
                }
                if (d.entryPoint().equals("attn_decode_wave_64_f32")) {
                    if (tier == 4) throw new ComputeException(ComputeException.Code.UNSUPPORTED, "compiled thread limit");
                    if (tier == 8) throw new ComputeException(ComputeException.Code.NATIVE_ERROR, "compiler error");
                }
            }
            return new Object();
        }
        @Override public PipelineLimits pipelineLimits(Object pipeline, PipelineDescriptor descriptor, GpuCapabilities caps) {
            // This recording-only test driver uses no threadgroup memory. Model its pipeline as such.
            return new PipelineLimits(caps.maxGroupThreads(), 32, 0, PipelineLimits.SharedMemorySource.COMPILED_PIPELINE);
        }
        public Object allocate(BufferDescriptor d) { return new Object(); }
        public void releaseBuffer(Object b) {}
        public void releasePipeline(Object p) { if (p == exactPipeline) releasedExact++; }
        public ByteBuffer map(Object b, long offset, long bytes, Access access) { return ByteBuffer.allocate(Math.toIntExact(bytes)); }
        public void unmap(Object b, Access access) {}
        public Job submit(List<Command> commands) {
            for (var command : commands) {
                if (command instanceof Dispatch d && d.descriptor().entryPoint().startsWith("attn_decode_")) {
                    dispatched.add(d.descriptor().entryPoint());
                    lastDecode = d;
                }
                if (command instanceof Dispatch d && d.descriptor().entryPoint().startsWith("attn_combine"))
                    lastCombine = d.label();
                if (command instanceof Download d) d.result().complete(new byte[Math.toIntExact(d.source().bytes())]);
            }
            return new Job() {
                public GpuSubmission.Status poll() { return GpuSubmission.Status.COMPLETE; }
                public void close() {}
            };
        }
        public void close() {}
    }
}

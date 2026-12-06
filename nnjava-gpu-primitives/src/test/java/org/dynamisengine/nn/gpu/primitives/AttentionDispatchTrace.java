package org.dynamisengine.nn.gpu.primitives;

import java.util.LinkedHashMap;
import java.util.Map;
import org.dynamisengine.gpu.api.compute.*;

import static org.junit.jupiter.api.Assertions.*;

/** Captures the compiled pipelines handed to dispatch by the public attention encoder. */
final class AttentionDispatchTrace implements GpuCommandEncoder {
    private final Map<String, GpuComputePipeline> pipelines = new LinkedHashMap<>();

    @Override
    public GpuCommandEncoder dispatch(GpuComputePipeline pipeline, Map<Integer, ? extends GpuBuffer> bindings,
                                      byte[] parameters, Dimensions groups, String label) {
        assertNull(pipelines.putIfAbsent(label, pipeline), "Duplicate dispatch: " + label);
        return this;
    }

    @Override public GpuCommandEncoder dispatch(GpuComputePipeline pipeline, Map<Integer, ? extends GpuBuffer> bindings,
            byte[] parameters, Dimensions groups, String label, GpuRecording.SubmissionCheck check) {
        return dispatch(pipeline, bindings, parameters, groups, label);
    }

    private final java.util.List<String> rows = new java.util.ArrayList<>();

    void fingerprint(GpuDevice device) {
        var caps = device.capabilities();
        System.out.printf("routing-fingerprint|%s|%d|%d|%d|%d|%d|%s%n", device.adapter().backend(),
                device.adapter().coreCount(), caps.minSubgroupSize(), caps.maxSubgroupSize(), caps.maxGroupThreads(),
                caps.maxGroupSharedBytes(), new java.util.TreeSet<>(caps.shaderFeatures()));
    }

    void row(String shape) {
        assertFalse(pipelines.isEmpty(), shape);
        pipelines.forEach((label, p) -> {
            var d = p.descriptor();
            var row = "routing|" + shape + "|" + label + "|" + d.kernel().name() + "|" + d.entryPoint()
                    + "|" + new java.util.TreeMap<>(d.specialization());
            rows.add(row);
            System.out.println(row);
        });
        pipelines.clear();
    }

    void assertBaseline(boolean attention) throws java.io.IOException {
        var backend = System.getProperty("dynamisgpu.routingTable");
        try (var in = AttentionDispatchTrace.class.getResourceAsStream("routing/" + backend + ".txt")) {
            assertNotNull(in, backend);
            var expected = new String(in.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8).lines()
                    .filter(line -> line.startsWith("routing|attention ") == attention).sorted().toList();
            assertFalse(expected.isEmpty());
            assertEquals(expected, rows.stream().sorted().toList(), backend);
        }
    }

    String kernelName(String label) {
        assertTrue(pipelines.containsKey(label), () -> "Missing " + label + " among " + pipelines.keySet());
        return pipelines.get(label).descriptor().kernel().name();
    }

    void require(String label, String bundle, String entry) {
        var pipeline = pipelines.get(label);
        assertNotNull(pipeline, () -> "Missing " + label + " among " + pipelines.keySet());
        var descriptor = pipeline.descriptor();
        long bytes = pipeline.limits().groupSharedBytes();
        long limit = pipeline.device().capabilities().maxGroupSharedBytes();
        System.out.printf("M4 Max %s %s: %s/%s, shared %d of %d bytes (%s)%n",
                pipeline.device().adapter().backend(), label, descriptor.kernel().name(), descriptor.entryPoint(),
                bytes, limit, pipeline.limits().sharedMemorySource());
        assertEquals("dynamisgpu.primitives." + bundle, descriptor.kernel().name(), label);
        assertEquals(entry, descriptor.entryPoint(), label);
        assertTrue(bytes > 0 && bytes <= limit, () -> label + " requires " + bytes + " of " + limit + " bytes");
    }

    @Override public GpuCommandEncoder dispatch(GpuComputePipeline p, Map<Integer, ? extends GpuBuffer> b,
                                                byte[] params, Dimensions groups) {
        throw new AssertionError("Expected a labelled attention dispatch");
    }
    @Override public GpuCommandEncoder upload(GpuBuffer dst, byte[] data) { throw new UnsupportedOperationException(); }
    @Override public GpuReadback download(GpuBuffer src) { throw new UnsupportedOperationException(); }
    @Override public GpuCommandEncoder copy(GpuBuffer src, GpuBuffer dst) { throw new UnsupportedOperationException(); }
    @Override public GpuCommandEncoder fill(GpuBuffer dst, int pattern) { throw new UnsupportedOperationException(); }
    @Override public void close() {}
}

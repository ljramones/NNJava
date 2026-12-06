package org.dynamisengine.nn.gpu.primitives;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;
import org.junit.jupiter.api.Test;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.SplittableRandom;
import static org.junit.jupiter.api.Assertions.*;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

@EnabledIfSystemProperty(named = "compute.metal.required", matches = "true")
class MetalAttentionTest extends AttentionConformance {
    @Override protected GpuProvider provider() { return new org.dynamisengine.gpu.metal.MetalProvider(); }

    @Test void matrixPipelinesFitTheDeviceBeforeDispatch() {
        org.junit.jupiter.api.Assumptions.assumeTrue(device.capabilities().shaderFeatures()
                .contains(GpuCapabilities.SUBGROUP_MATRIX_F16));
        for (var precision : Precision.values()) {
            try (var attention = attention(precision)) {
                for (int dim : new int[] {64, 128}) {
                    assertAll(
                            () -> assertFits(attention.fusedPipelines(dim).get(2)),
                            () -> assertFits(attention.matrixBackwardQ(dim, 2048)),
                            () -> assertFits(attention.matrixBackwardKV(dim, 2048)));
                }
            }
        }
    }

    @Test void portableAttentionPipelinesFitTheDeviceBeforeDispatch() {
        for (var precision : Precision.values()) {
            try (var attention = attention(precision)) {
                for (int dim : new int[] {64, 128, 256}) {
                    assertAll(
                            () -> assertFits(attention.fusedPipelines(dim).get(0)),
                            () -> assertFits(attention.backwardPipelines(dim, 2048).get(1)),
                            () -> assertFits(attention.backwardPipelines(dim, 2048).get(2)));
                }
            }
        }
    }

    private void assertFits(GpuComputePipeline pipeline) {
        long bytes = pipeline.limits().groupSharedBytes();
        long limit = device.capabilities().maxGroupSharedBytes();
        assertTrue(bytes >= 0 && bytes <= limit,
                () -> pipeline.descriptor().entryPoint() + " needs " + bytes + " bytes, device limit " + limit);
    }

    /** The recording keeps its pipeline even when the caller changes the split or the visible rows. */
    @Test void mutatedFullPartitionRecordingMatchesOrdinaryDecode() {
        if (!"Apple M4 Max".equals(device.adapter().name()) || device.adapter().coreCount() != 40) {
            org.junit.jupiter.api.Assumptions.abort("requires the qualified 40-core M4 Max");
        }
        var kernels = GemmF16.KERNELS;
        String stock = "attn_decode_wave_128", full = stock + "_full256";
        var accesses = List.of(Access.READ, Access.READ, Access.READ, Access.WRITE, Access.READ_WRITE, Access.READ, Access.READ);
        var types = Set.of(GpuCapabilities.FP32);
        var features = Set.of(GpuCapabilities.SUBGROUP_ARITHMETIC);
        var constants = Map.<String, Object>of("ROW_TIER", 4, "USE_LENGTHS", 0);
        var layout = ParameterLayout.of(kernels, stock);
        var rng = new SplittableRandom(0x3256aL);
        int rows = 32, dim = 128, memoryKeys = 576, kv = 8, pageSize = 64;
        int maxSplits = 5, partBytes = 4 * rows * (2 + dim) * maxSplits;
        try (var ordinary = device.pipeline(kernels.pipeline(stock, accesses, types, features, constants));
             var candidate = device.pipeline(kernels.pipeline(full, accesses, types, features, constants));
             var q = buffer(2 * rows * dim); var k = buffer(2L * kv * memoryKeys * dim); var v = buffer(k.bytes());
             var o = buffer(q.bytes()); var pp = buffer(partBytes); var ref = buffer(partBytes);
             var table = buffer(4L * (memoryKeys / pageSize)); var init = device.encoder()) {
            var pages = ByteBuffer.allocate((int) table.bytes()).order(ByteOrder.nativeOrder());
            for (int i = 0; i < memoryKeys / pageSize; i++) pages.putInt(memoryKeys / pageSize - 1 - i);
            init.upload(q, bytes(halves(q.bytes() / 2, 1, rng))).upload(k, bytes(halves(k.bytes() / 2, 1, rng)))
                .upload(v, bytes(halves(v.bytes() / 2, 1, rng))).upload(table, pages.array());
            try (var sub = device.queue().submit(init)) { assertTrue(sub.await(WAIT)); }
            var bindings = Map.of(0, q, 1, k, 2, v, 3, o, 4, pp, 5, table, 6, table);
            var control = Map.of(0, q, 1, k, 2, v, 3, o, 4, ref, 5, table, 6, table);
            try (var encoder = device.encoder()) {
                byte[] initial = splitParams(layout, 513, 256, 32, 1, pageSize, true);
                encoder.dispatch(candidate, bindings, initial, new Dimensions(1, kv, 3));
                try (var command = encoder.record()) {
                    // Each changed parameter block is also a valid fresh generic dispatch into the same sized buffers.
                    int[][] cases = {{513,256,32,1,64,1},{513,128,32,1,64,1},{513,512,32,1,64,1},
                            {513,256,16,2,64,1},{257,128,32,1,0,1},{257,128,32,1,64,0}};
                    for (int[] c : cases) {
                        byte[] p = splitParams(layout, c[0], c[1], c[2], c[3], c[4], c[5] != 0);
                        int splits = Math.ceilDiv(c[0], c[1]);
                        var grid = new Dimensions(1, kv, splits);
                        command.parameters(0, p).groups(0, grid);
                        try (var sub = device.queue().submit(command)) { assertTrue(sub.await(WAIT)); }
                        try (var e = device.encoder()) {
                            e.dispatch(ordinary, control, p, grid);
                            var got = e.download(pp); var expected = e.download(ref);
                            try (var sub = device.queue().submit(e)) { assertTrue(sub.await(WAIT)); }
                            int n = splits * rows * (dim + 2) * Float.BYTES;
                            byte[] reference = Arrays.copyOf(expected.bytes(), n);
                            var fp32 = ByteBuffer.wrap(reference).order(ByteOrder.nativeOrder());
                            assertTrue(Float.isFinite(fp32.getFloat(0)) && fp32.getFloat(4) > 1, "nontrivial first split");
                            assertArrayEquals(reference, Arrays.copyOf(got.bytes(), n), Arrays.toString(c));
                        }
                    }
                }
            }
        }
    }

    private static byte[] splitParams(ParameterLayout layout, int keys, int width, int heads, int queries, int page, boolean causal) {
        return layout.block().u32("heads",heads).u32("kvHeads",8).u32("queries",queries).u32("keys",keys)
                .u32("headDim",128).u32("cacheKeys",576).f32("scale",(float)(1 / Math.sqrt(128))).u32("causal",causal ? 1 : 0)
                .u32("splits",Math.ceilDiv(keys,width)).u32("splitKeys",width).u32("rowBlocks",32).u32("pageSize",page)
                .u32("batch",0).u32("writeLse",0).u32("lengthGroup",0).bytes();
    }
}

package org.dynamisengine.nn.gpu.primitives;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.SplittableRandom;
import org.dynamisengine.gpu.api.compute.Access;
import org.dynamisengine.gpu.api.compute.ComputeException;
import org.dynamisengine.gpu.api.compute.Dimensions;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;
import org.dynamisengine.gpu.api.compute.kit.ReplayBounds;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class PrimitiveReplayBoundsTest {
    @Test void decodeRejectsRowClampingAndChecksSplitScratchAgainstTheFinalGrid() {
        String name = "attn_decode_wave_128_full256";
        var layout = ParameterLayout.of(GemmF16.KERNELS, name);
        var bounds = GemmF16.KERNELS.pipeline(name, List.of(Access.READ, Access.READ, Access.READ, Access.WRITE,
                Access.READ_WRITE, Access.READ, Access.READ), Set.of(), Set.of(), Map.of("ROW_TIER", 4)).replayBounds();
        byte[] data = layout.block().u32("heads", 4).u32("kvHeads", 1).u32("queries", 1).u32("keys", 128)
                .u32("headDim", 128).u32("cacheKeys", 128).f32("scale", 1).u32("causal", 0)
                .u32("splits", 1).u32("splitKeys", 128).u32("rowBlocks", 4).u32("pageSize", 0)
                .u32("batch", 0).u32("writeLse", 0).u32("lengthGroup", 0).bytes();
        var block = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
        var one = new Dimensions(1, 1, 1);
        var two = new Dimensions(1, 1, 2);
        var regions = Map.of(0, region(0, 1024), 1, region(1, 32768), 2, region(2, 32768), 3, region(3, 1024),
                4, region(4, 2 * 4 * 130 * 4), 5, region(5, 4), 6, region(6, 4));
        var original = new ReplayBounds.Arguments(data, one, regions);
        var random = new SplittableRandom(43);
        for (int i = 0; i < 32; i++) {
            block.putInt(layout.offset("heads"), 5 + random.nextInt(64));
            var error = assertThrows(ComputeException.class,
                    () -> bounds.check(name, original, new ReplayBounds.Arguments(data, one, regions)));
            assertTrue(error.getMessage().contains("compiled row limit is 4"));
        }
        block.putInt(layout.offset("heads"), 4).putInt(layout.offset("splits"), 2).putInt(layout.offset("splitKeys"), 64);
        assertThrows(ComputeException.class, () -> bounds.check(name, original, new ReplayBounds.Arguments(data, one, regions)));
        bounds.check(name, original, new ReplayBounds.Arguments(data, two, regions));
        var shorter = new java.util.HashMap<>(regions);
        shorter.put(4, region(4, regions.get(4).bytes() - 4));
        assertThrows(ComputeException.class, () -> bounds.check(name, original, new ReplayBounds.Arguments(data, two, shorter)));
    }

    @Test void quantizedProjectionReportsTheRequestedAndCompiledRowCounts() {
        String name = "gemm_q_skinny_h";
        var layout = ParameterLayout.of(GemmF16.KERNELS, name);
        var bounds = GemmF16.KERNELS.pipeline(name, List.of(Access.READ, Access.READ, Access.READ_WRITE, Access.READ,
                Access.READ, Access.READ), Set.of(), Set.of(), Map.of("QROWS", 1)).replayBounds();
        var data = ByteBuffer.allocate(layout.bytes()).order(ByteOrder.LITTLE_ENDIAN);
        data.putInt(layout.offset("m"), 1);
        var group = new Dimensions(1, 1, 1);
        var original = new ReplayBounds.Arguments(data.array(), group, Map.of());
        var random = new SplittableRandom(47);
        for (int i = 0; i < 32; i++) {
            int rows = 2 + random.nextInt(32);
            data.putInt(layout.offset("m"), rows);
            var error = assertThrows(ComputeException.class,
                    () -> bounds.check(name, original, new ReplayBounds.Arguments(data.array(), group, Map.of())));
            assertTrue(error.getMessage().contains(rows + " rows; compiled row limit is 1"));
        }
    }

    private static ReplayBounds.Region region(int slot, long bytes) {
        return new ReplayBounds.Region(slot, 0, bytes);
    }
}

package org.dynamisengine.nn.gpu.primitives;

import java.util.Locale;
import org.dynamisengine.gpu.api.compute.*;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** One independent JUnit fork per backend, size and forced variant. See the N1 table in docs/primitives.md. */
class StagingCalibration extends AttentionConformance {
    @Override protected GpuProvider provider() {
        return switch (System.getProperty("staging.backend")) {
            case "metal" -> new org.dynamisengine.gpu.metal.MetalProvider();
            case "moltenvk" -> new org.dynamisengine.gpu.vulkan.compute.VulkanProvider();
            default -> throw new IllegalArgumentException("Choose a calibration backend");
        };
    }

    @Test void calibrate() {
        int tokens = Integer.getInteger("staging.tokens");
        var shape = AttentionF16.Shape.of(32, tokens, tokens, 128).asCausal();
        long grad = 4L * shape.heads() * tokens * shape.headDim();
        try (var a = attention(Precision.FP16); var q = buffer(shape.qBytes()); var k = buffer(shape.kBytes());
             var v = buffer(shape.vBytes()); var o = buffer(shape.oBytes(Precision.FP16)); var lse = buffer(4L * shape.heads() * tokens);
             var dO = buffer(grad); var dQ = buffer(grad); var dK = buffer(grad); var dV = buffer(grad)) {
            var trace = new AttentionDispatchTrace();
            a.encode(trace, q, k, v, o, lse, shape);
            a.backward(trace, q, k, v, o, lse, dO, dQ, dK, dV, shape);
            trace.row("measured");
            try (var init = device.encoder()) {
                init.fill(q, 0x3800b800).fill(k, 0x34003800).fill(v, 0xbc003c00).fill(dO, 0x3c23d70a);
                try (var sub = device.queue().submit(init)) { assertTrue(sub.await(WAIT)); }
            }
            for (int sample = -2; sample < 5; sample++) {
                for (int mode = 0; mode < 3; mode++) {
                    try (var commands = device.encoder()) {
                        commands.profile();
                        switch (mode) {
                            case 0 -> a.encode(commands, q, k, v, o, shape);
                            case 1 -> a.encode(commands, q, k, v, o, lse, shape);
                            case 2 -> a.backward(commands, q, k, v, o, lse, dO, dQ, dK, dV, shape);
                        }
                        try (var sub = device.queue().submit(commands)) {
                            assertTrue(sub.await(WAIT));
                            var stages = sub.dispatchTimings();
                            assertEquals(mode == 2 ? 3 : 1, stages.size());
                            if (sample >= 0) for (var stage : stages)
                                System.out.printf(Locale.ROOT, "sample,%d,%d,%s,%.6f%n", sample, mode, stage.label(), stage.time().toNanos() / 1e6);
                        }
                    }
                }
            }
        }
    }
}

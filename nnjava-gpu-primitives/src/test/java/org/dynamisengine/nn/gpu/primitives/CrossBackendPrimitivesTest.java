package org.dynamisengine.nn.gpu.primitives;

import org.dynamisengine.gpu.api.compute.Backend;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.gpu.api.compute.kit.StridedView;
import org.dynamisengine.gpu.test.compute.CrossBackend;
import java.util.ArrayList;
import java.util.List;
import java.util.SplittableRandom;
import org.dynamisengine.gpu.api.compute.GpuReadback;
import org.dynamisengine.gpu.api.compute.kit.KitOptions;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.dynamisengine.nn.gpu.primitives.KitPrimitivesConformance.buffer;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import static org.junit.jupiter.api.Assertions.assertTrue;

@EnabledIfSystemProperty(named = "compute.metal.required", matches = "true")
@EnabledIfSystemProperty(named = "compute.vulkan.required", matches = "true")
class CrossBackendPrimitivesTest {
    @Test void fixedOrderPrimitivesAgreeAcrossBackends() {
        float[] input = KitPrimitivesConformance.random(64 * 3000, 77, 10, true);
        var view = StridedView.contiguous(input.length);
        try (var metal = open(Backend.METAL); var vulkan = open(Backend.VULKAN)) {
            var result = CrossBackend.run(metal, vulkan, Activations.contract(Activations.Unary.RELU), device -> {
                try (var activations = Activations.create(device)) {
                    return KitPrimitivesConformance.unary(device, activations, Activations.Unary.RELU,
                            input, view, input.length, view);
                }
            });
            assertTrue(result.withinContract(), result.toString());
        }
    }

    @Test void reproducibleAttentionAgreesBitForBitAcrossAppleBackends() {
        try (var metal = open(Backend.METAL); var vulkan = open(Backend.VULKAN)) {
            for (var s : List.of(AttentionF16.Shape.of(4, 1, 63, 128),
                    AttentionF16.Shape.of(4, 1, 1881, 128).withKvHeads(2),
                    AttentionF16.Shape.of(4, 33, 65, 128).asCausal())) {
                var left = attentionResults(metal, s);
                var right = attentionResults(vulkan, s);
                for (int i = 0; i < left.size(); i++) assertArrayEquals(left.get(i), right.get(i), s + " output " + i);
            }
        }
    }

    private static List<byte[]> attentionResults(GpuDevice device, AttentionF16.Shape s) {
        var random = new SplittableRandom(37);
        try (var a = new KitOptions(true, false).call(() -> AttentionF16.create(device, Precision.FP32));
             var q = buffer(device, s.qBytes()); var k = buffer(device, s.kBytes()); var v = buffer(device, s.vBytes());
             var o = buffer(device, s.oBytes(Precision.FP32)); var lse = buffer(device, 4L * s.heads() * s.queries());
             var dO = buffer(device, o.bytes()); var dQ = buffer(device, o.bytes()); var dK = buffer(device, 2 * k.bytes());
             var dV = buffer(device, 2 * v.bytes()); var e = device.encoder()) {
            for (var b : List.of(q, k, v)) e.upload(b, AttentionConformance.bytes(AttentionConformance.halves(b.bytes() / 2, 0.5, random)));
            e.fill(dO, Float.floatToRawIntBits(0.75f));
            var reads = new ArrayList<GpuReadback>();
            a.encode(e, q, k, v, o, s);
            reads.add(e.download(o));
            a.encode(e, q, k, v, o, lse, s);
            a.backward(e, q, k, v, o, lse, dO, dQ, dK, dV, s);
            for (var b : List.of(o, lse, dQ, dK, dV)) reads.add(e.download(b));
            try (var sub = device.queue().submit(e)) { assertTrue(sub.await(AttentionConformance.WAIT)); }
            return reads.stream().map(GpuReadback::bytes).toList();
        }
    }

    private static GpuDevice open(Backend backend) {
        return GpuProvider.installed().stream().filter(p -> p.backend() == backend)
                .flatMap(p -> p.adapters().stream()).findFirst().orElseThrow().open();
    }
}

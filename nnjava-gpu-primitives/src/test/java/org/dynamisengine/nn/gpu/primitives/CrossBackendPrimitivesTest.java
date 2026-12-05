package org.dynamisengine.nn.gpu.primitives;

import org.dynamisengine.gpu.api.compute.Backend;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.gpu.api.compute.kit.StridedView;
import org.dynamisengine.gpu.test.compute.CrossBackend;
import org.junit.jupiter.api.Test;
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

    private static GpuDevice open(Backend backend) {
        return GpuProvider.installed().stream().filter(p -> p.backend() == backend)
                .flatMap(p -> p.adapters().stream()).findFirst().orElseThrow().open();
    }
}

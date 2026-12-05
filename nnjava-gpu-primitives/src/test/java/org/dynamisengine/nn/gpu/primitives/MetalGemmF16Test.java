package org.dynamisengine.nn.gpu.primitives;

import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.gpu.metal.MetalProvider;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

@EnabledIfSystemProperty(named = "compute.metal.required", matches = "true")
class MetalGemmF16Test extends GemmF16Conformance {
    @Test void matrixKernelsFitTheDevicesThreadgroupMemory() {
        var algorithm = GemmF16.Algorithm.SIMDGROUP_MATRIX;
        assumeTrue(GemmF16.supports(device, algorithm));
        for (var input : java.util.List.of(GemmF16.Input.FP16, GemmF16.Input.FP32)) {
            if (!GemmF16.supports(device, algorithm, input)) continue;
            for (var output : Precision.values()) {
                try (var pipeline = device.pipeline(GemmF16.descriptor(device, algorithm, input, output))) {
                    long bytes = pipeline.limits().groupSharedBytes();
                    assertTrue(bytes >= 0 && bytes <= device.capabilities().maxGroupSharedBytes(),
                            () -> input + " to " + output + " needs " + bytes + " bytes of threadgroup memory");
                }
            }
        }
    }

    @Override protected GpuProvider provider() { return new MetalProvider(); }
}

package org.dynamisengine.nn.gpu.primitives;

import java.util.Map;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.Backend;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.kit.DeviceFingerprint;
import org.dynamisengine.gpu.api.compute.kit.DeviceProfiles;
import static org.dynamisengine.gpu.api.compute.GpuCapabilities.*;

/** Only the kernel owner registers these routes. Each dispatch also checks the kernel's requirements. */
enum PrimitiveRoute {
    PAIRED_SKINNY, Q6K_ROWS, EXACT_PAGED_DECODE, PACKED_PROJECTIONS, FUSED_Q4K;

    // Recorded on the 40-core M4 Max. MoltenVK reports its core count as unknown.
    private static final DeviceFingerprint METAL = new DeviceFingerprint(Backend.METAL, 40, 32, 32, 1024, 32768,
            Set.of(ATOMIC_FLOAT32_ADD, FUSED_FMA, SUBGROUP_ARITHMETIC, SUBGROUP_BALLOT, SUBGROUP_BASIC,
                    SUBGROUP_MATRIX_F16, SUBGROUP_SHUFFLE, SUBGROUP_VOTE));
    // MoltenVK reports zero cores. Other Apple GPUs with identical reported limits and features match too.
    private static final DeviceFingerprint MOLTENVK = new DeviceFingerprint(Backend.VULKAN, 0, 4, 32, 1024, 32768,
            Set.of(ATOMIC_FLOAT32_ADD, FUSED_FMA, SIGNED_ZERO_INF_NAN_PRESERVE_FP32, SUBGROUP_ARITHMETIC,
                    SUBGROUP_BALLOT, SUBGROUP_BASIC, SUBGROUP_SHUFFLE, SUBGROUP_VOTE));
    private static final DeviceProfiles<Set<PrimitiveRoute>> PROFILES = new DeviceProfiles<>(Set.of(), Map.of(
            METAL, Set.of(PAIRED_SKINNY, Q6K_ROWS, EXACT_PAGED_DECODE, PACKED_PROJECTIONS, FUSED_Q4K),
            MOLTENVK, Set.of(PAIRED_SKINNY, Q6K_ROWS)));

    static Set<PrimitiveRoute> forDevice(GpuDevice device) {
        return PROFILES.forDevice(device);
    }
}

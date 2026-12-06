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
    record Lengths(int first, int last) {
        static final Lengths NONE = new Lengths(1, 0);
        static final Lengths ALL = new Lengths(1, Integer.MAX_VALUE);
        boolean contains(int keys) { return keys >= first && keys <= last; }
    }

    record AttentionStaging(boolean forward, boolean matrixForward64, Lengths backwardKv, Lengths backwardQ) {}
    record Profile(Set<PrimitiveRoute> routes, AttentionStaging attention) {}

    private static final DeviceProfiles<Profile> PROFILES = new DeviceProfiles<>(
            new Profile(Set.of(), new AttentionStaging(false, false, Lengths.NONE, Lengths.NONE)), Map.of(
            METAL, new Profile(Set.of(PAIRED_SKINNY, Q6K_ROWS, EXACT_PAGED_DECODE, PACKED_PROJECTIONS, FUSED_Q4K),
                    new AttentionStaging(false, true, Lengths.ALL, Lengths.ALL)),
            MOLTENVK, new Profile(Set.of(PAIRED_SKINNY, Q6K_ROWS),
                    new AttentionStaging(true, false, new Lengths(4096, Integer.MAX_VALUE), new Lengths(1, 512)))));

    static Profile profile(GpuDevice device) { return PROFILES.forDevice(device); }
    static Set<PrimitiveRoute> forDevice(GpuDevice device) { return profile(device).routes(); }
}

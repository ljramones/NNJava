package org.dynamisengine.nn.gpu.primitives;

import org.dynamisengine.gpu.api.compute.Dimensions;
import org.dynamisengine.gpu.api.compute.KernelLibrary;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;
import org.dynamisengine.gpu.api.compute.kit.ReplayBounds;
import org.dynamisengine.gpu.api.compute.kit.ReplayBounds.Arguments;

import java.util.HashSet;
import java.util.Map;
import java.util.Set;

import static org.dynamisengine.gpu.api.compute.kit.ReplayBounds.require;

/** Contracts for the mutable recordings used by the primitive library and its callers. */
final class PrimitiveReplayBounds {
    private PrimitiveReplayBounds() {}

    static ReplayBounds forKernel(KernelLibrary library, String name, Map<Integer, Integer> specialization) {
        if (name.equals("kv_write")) {
            var layout = ParameterLayout.of(library, name);
            return layout.replayBounds(Set.copyOf(layout.fields()), (recorded, edited) -> kvWrite(layout, recorded, edited));
        }
        if (name.startsWith("gemm_q_skinny") || name.startsWith("gemm_q_tiled")) {
            var layout = ParameterLayout.of(library, name);
            var shape = new HashSet<>(layout.fields());
            shape.removeAll(Set.of("alpha", "beta"));
            var rows = library.constants(name).get("QROWS");
            int tier = rows == null ? Integer.MAX_VALUE : specialization.getOrDefault(rows.id(), 16);
            return layout.replayBounds(shape, (recorded, edited) -> {
                long m = edited.u32(layout.offset("m"));
                require(m <= tier, name + " requests " + m + " rows; compiled row limit is " + tier);
                // The original shape and batch strides describe the addressable region of each operand.
                // A partial grid or a shorter row count accesses a subset of that region.
                require(m > 0 && m <= recorded.u32(layout.offset("m")), name + " exceeds recorded rows");
                keepFields(layout, recorded, edited, Set.of("alpha", "beta", "m"));
                require(subgrid(edited.groups(), recorded.groups()), name + " exceeds recorded group counts");
                for (int slot = 0; slot < 6; slot++) keepCapacity(recorded, edited, slot);
            });
        }
        if (name.startsWith("attn_decode") && library.constants(name).containsKey("ROW_TIER")) {
            var layout = ParameterLayout.of(library, name);
            var shape = new HashSet<>(layout.fields());
            shape.remove("scale");
            int limit = specialization.getOrDefault(library.constants(name).get("ROW_TIER").id(), 8);
            return layout.replayBounds(shape, (recorded, edited) -> decode(layout, limit, recorded, edited));
        }
        return ReplayBounds.opaque();
    }

    private static void kvWrite(ParameterLayout layout, Arguments recorded, Arguments edited) {
        keepFields(layout, recorded, edited, Set.of("position"));
        long end = edited.u32(layout.offset("position")) + edited.u32(layout.offset("tokens"));
        require(end <= recorded.u32(layout.offset("reservedTokens")), "kv_write exceeds the recorded sequence reservation");
        long pageSize = edited.u32(layout.offset("pageSize"));
        require(pageSize > 0 && Math.ceilDiv(end, pageSize) <= edited.binding(4).bytes() / 4,
                "kv_write exceeds the captured page table");
        require(edited.groups().equals(recorded.groups()), "kv_write grid differs from the captured token count");
        for (int slot = 0; slot < 2; slot++) keepCapacity(recorded, edited, slot);
        for (int slot = 2; slot <= 4; slot++)
            require(edited.binding(slot).equals(recorded.binding(slot)), "kv_write must use the captured pools and page table");
    }

    private static void decode(ParameterLayout layout, int tier, Arguments recorded, Arguments edited) {
        keepFields(layout, recorded, edited, Set.of("queries", "heads", "keys", "causal", "scale", "splitKeys", "splits", "pageSize"));
        long kv = edited.u32(layout.offset("kvHeads"));
        long heads = edited.u32(layout.offset("heads"));
        long queries = edited.u32(layout.offset("queries"));
        long keys = edited.u32(layout.offset("keys"));
        long splits = edited.u32(layout.offset("splits"));
        long width = edited.u32(layout.offset("splitKeys"));
        long dim = edited.u32(layout.offset("headDim"));
        long page = edited.u32(layout.offset("pageSize"));
        long batch = edited.u32(layout.offset("batch"));
        long cache = edited.u32(layout.offset("cacheKeys"));
        require(kv > 0 && heads >= kv && heads % kv == 0 && queries > 0, "invalid decode head or query count");
        long rows = Math.multiplyExact(heads, queries);
        require(rows / kv <= tier, "decode requests " + rows / kv + " rows per KV head; compiled row limit is " + tier);
        require(width > 0 && queries <= keys && keys <= recorded.u32(layout.offset("keys")), "decode key range exceeds the recording");
        // Batches carry actual sequence lengths in GPU memory. Only their recorded geometry is known on the host.
        if (batch > 0) keepFields(layout, recorded, edited, Set.of("scale", "causal"));
        require(splits == Math.ceilDiv(keys, width) && Math.multiplyExact(splits, width) <= 0xffff_ffffL,
                "decode split count does not match the key range");
        require(edited.groups().x() == Math.max(1L, batch) && edited.groups().y() == kv && edited.groups().z() == splits,
                "decode grid must cover the sequences, KV heads and splits");
        require(page == 0 || page == recorded.u32(layout.offset("pageSize")), "decode page geometry changed");
        for (int slot : new int[]{5, 6}) require(edited.binding(slot).equals(recorded.binding(slot)), "decode table or lengths changed");
        long lengthGroup = edited.u32(layout.offset("lengthGroup"));
        if (lengthGroup != 0)
            require(Math.ceilDiv(Math.multiplyExact(Math.max(1L, batch), heads), lengthGroup) <= edited.binding(6).bytes() / 4,
                    "decode lengths buffer too small");
        long totalRows = Math.multiplyExact(Math.max(1L, batch), rows);
        long elements = Math.multiplyExact(totalRows, dim);
        require(elements <= edited.binding(0).bytes() / 2, "decode query buffer too small");
        if (page == 0) {
            long cacheElements = Math.multiplyExact(Math.multiplyExact(cache, kv), dim);
            require(keys <= cache && cacheElements <= edited.binding(1).bytes() / 2 && cacheElements <= edited.binding(2).bytes() / 2,
                    "decode exceeds contiguous K/V storage");
        } else {
            keepCapacity(recorded, edited, 1);
            keepCapacity(recorded, edited, 2);
            if (batch == 0) require(Math.ceilDiv(keys, page) <= edited.binding(5).bytes() / 4, "decode page table too small");
        }
        if (splits > 1) {
            long words = Math.multiplyExact(Math.multiplyExact(splits, totalRows), dim + 2);
            require(words <= edited.binding(4).bytes() / 4, "decode partials buffer too small");
        } else {
            int elementBytes = layout.kernel().endsWith("_f32") ? 4 : 2;
            require(elements <= edited.binding(3).bytes() / elementBytes, "decode output buffer too small");
        }
    }

    /** Fixed packed kernels guard every surplus group and declare full per-slot byte minima in the binding layout. */
    static ReplayBounds fixed(int... alignments) {
        return ReplayBounds.of(Set.of(), (recorded, edited) -> {
            for (int slot = 0; slot < alignments.length; slot++)
                require(edited.binding(slot).offset() % alignments[slot] == 0, "misaligned packed projection slot " + slot);
        });
    }

    private static boolean subgrid(Dimensions edited, Dimensions recorded) {
        return edited.x() <= recorded.x() && edited.y() <= recorded.y() && edited.z() <= recorded.z();
    }

    private static void keepCapacity(Arguments recorded, Arguments edited, int slot) {
        require(edited.binding(slot).bytes() >= recorded.binding(slot).bytes(), "binding " + slot + " is smaller than recorded");
    }

    private static void keepFields(ParameterLayout layout, Arguments recorded, Arguments edited, Set<String> mutable) {
        for (String field : layout.fields()) {
            int offset = layout.offset(field);
            require(mutable.contains(field) || edited.word(offset) == recorded.word(offset),
                    layout.kernel() + " cannot change recorded field " + field);
        }
    }
}

package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.nn.UnaryModule;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Tensor;

import java.util.ArrayList;
import java.util.List;

/**
 * A Block Recursive Transformer stack (Marques et al., "Block Recursive Transformers for Structured Parameter
 * Sharing", arXiv 2610.24998, 2026, §3): the P shared layers form S contiguous blocks of K layers,
 * {@code F_s = B(·;θ_{s,K}) ∘ … ∘ B(·;θ_{s,1})} (Eq. 2), and each block runs R times before the next,
 * {@code h_out = B(F_S^R(… F_1^R(B(h⁰;θ_1)));θ_L)} (Eq. 3), with E = 2 unshared boundary layers (first and last) or
 * E = 0 (the fully recursive setting). Nothing is added per recursion. Sizes follow the paper's Algorithm 1 for a
 * target executed depth L: {@code P = ⌊(L − E)/R⌋}, {@code K = ⌊P/S⌋}, {@code P = S·K} and
 * {@code D_exec = E + R·S·K}, never deeper than the target.
 *
 * <p>Blocks are causal {@link TransformerBlock}s. Unique block u is registered as {@code "block" + u} with seed
 * {@code seed + 1000·u}: the first boundary layer, then the shared layers in order, then the last boundary layer.
 * Decoding gives every executed layer its own KV cache, since a shared layer sees different inputs on each
 * recursion; the paper does not discuss caching.
 */
public final class BlockRecursiveTransformer extends AbstractModule implements UnaryModule {
    private final List<TransformerBlock> unique = new ArrayList<>();
    private final int[] schedule;
    private final int shared, perBlock;

    public BlockRecursiveTransformer(ExecutionContext context, TransformerBlock.Config block, int targetDepth, int boundary,
                                     int recursions, int blocks, long seed) {
        this(context, block, targetDepth, boundary, recursions, blocks, seed, ParameterInitialization.DEFAULT);
    }

    public BlockRecursiveTransformer(ExecutionContext context, TransformerBlock.Config block, int targetDepth, int boundary,
                                     int recursions, int blocks, long seed, ParameterInitialization initialization) {
        super(context);
        if ((boundary != 0 && boundary != 2) || recursions <= 0 || blocks <= 0 || targetDepth <= boundary) {
            throw new IllegalArgumentException("Block recursion needs E of 0 or 2, positive R and S, and a target depth above E");
        }
        int p = (targetDepth - boundary) / recursions;
        perBlock = p / blocks;
        if (perBlock == 0) {
            throw new IllegalArgumentException("Too few shared layers for " + blocks + " blocks");
        }
        shared = blocks * perBlock;
        int uniqueCount = shared + boundary;
        var order = new ArrayList<Integer>();
        if (boundary == 2) {
            order.add(0);
        }
        int first = boundary / 2;
        for (int s = 0; s < blocks; s++) {
            for (int r = 0; r < recursions; r++) {
                for (int k = 0; k < perBlock; k++) order.add(first + s * perBlock + k);
            }
        }
        if (boundary == 2) {
            order.add(uniqueCount - 1);
        }
        schedule = order.stream().mapToInt(Integer::intValue).toArray();
        try {
            for (int u = 0; u < uniqueCount; u++) {
                unique.add(register("block" + u, new TransformerBlock(context, block, seed + 1000L * u, initialization)));
            }
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    /** Unique block indices in execution order; its length is the executed depth D_exec. */
    public int[] schedule() {
        return schedule.clone();
    }

    public int uniqueLayers() {
        return unique.size();
    }

    public int sharedLayers() {
        return shared;
    }

    public int layersPerBlock() {
        return perBlock;
    }

    public TransformerBlock block(int index) {
        return unique.get(index);
    }

    @Override
    public Tensor forward(Tensor input) {
        return forward(input, null);
    }

    public Tensor forward(Tensor input, Tensor allowed) {
        ensureOpen();
        Tensor state = input.retain();
        try {
            for (int u : schedule) {
                Tensor next = unique.get(u).forward(state, allowed);
                state.close();
                state = next;
            }
            Tensor result = state;
            state = null;
            return result;
        } finally {
            if (state != null) {
                state.close();
            }
        }
    }

    /** Cached decoding: {@code caches[i]} belongs to the i-th executed layer, one per entry of {@link #schedule()}. */
    public Tensor decode(Tensor input, KvCache[] caches, Tensor allowed) {
        ensureOpen();
        if (caches.length != schedule.length) {
            throw new IllegalArgumentException("Decoding needs one cache per executed layer: " + schedule.length);
        }
        Tensor state = input.retain();
        try {
            for (int i = 0; i < schedule.length; i++) {
                Tensor next = unique.get(schedule[i]).decode(state, caches[i], allowed);
                state.close();
                state = next;
            }
            Tensor result = state;
            state = null;
            return result;
        } finally {
            if (state != null) {
                state.close();
            }
        }
    }
}

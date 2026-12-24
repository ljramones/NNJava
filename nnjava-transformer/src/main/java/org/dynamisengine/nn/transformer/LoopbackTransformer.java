package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.Parameter;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.nn.UnaryModule;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

import java.util.ArrayList;
import java.util.List;

/**
 * The Loopback Transformer (Ouyang et al., "Loopback Transformer: Towards a Unified View of Residual Looped
 * Transformers", arXiv 2611.07226, 2026; checked against the authors' MIT-licensed {@code looped_transformer.py}):
 * {@code [P prefix blocks → K shared blocks × R → C coda blocks]}. Application s = rK + k runs shared block k on the
 * loop state, {@code δ_s = f_k(h_s) − h_s}, and the next state reads every update so far by attention over depth
 * (§4.2, Eq. 16):
 *
 * <pre>
 * key_i   = δ_i / √(mean(δ_i²) + ε)                         (RMS normalization without a gain, ε = 1e-6)
 * c_{s,i} = B_s · softmax_i(q_sᵀ key_i / √d + log c⁰_{s,i}),  c⁰_{s,i} = λ^(⌊(s+1)/K⌋ − ⌊i/K⌋),  B_s = Σ_i c⁰_{s,i}
 * h_{s+1} = h_0 + Σ_{i≤s} c_{s,i} δ_i
 * </pre>
 *
 * where h_0 is the prefix output, d the model width and q_s a learned query per read after the first (KR − 1 of them,
 * zero-initialized in the paper, which leaves the decay-only prior {@code h ← h_0 + λ(F(h) − h_0)} per iteration;
 * with λ = 1 too, the ordinary residual stream). The paper fixes λ = 1/4. The coda runs on h_{KR}.
 *
 * <p>Blocks are causal {@link TransformerBlock}s, registered as {@code prefix<i>}, {@code shared<k>} and
 * {@code coda<i>} with seeds {@code seed + 1000·(index in that order)}; {@code queries} is [KR − 1, d]. Decoding gives
 * every executed block its own KV cache; the depth history is per token and needs no cache, as the paper says. Extra
 * inference iterations beyond R are not supported.
 */
public final class LoopbackTransformer extends AbstractModule implements UnaryModule {
    private final List<TransformerBlock> prefix = new ArrayList<>(), shared = new ArrayList<>(), coda = new ArrayList<>();
    private final int recursions, width;
    private final double lambda;
    private final float epsilon;
    private final Parameter queries;

    public LoopbackTransformer(ExecutionContext context, TransformerBlock.Config block, int prefixBlocks, int sharedBlocks, int recursions,
                               int codaBlocks, double lambda, long seed) {
        this(context, block, prefixBlocks, sharedBlocks, recursions, codaBlocks, lambda, 0f, seed, ParameterInitialization.DEFAULT);
    }

    /** {@code queryDeviation} 0 gives the paper's zero-initialized queries; a positive value draws them from N(0, σ²). */
    public LoopbackTransformer(ExecutionContext context, TransformerBlock.Config block, int prefixBlocks, int sharedBlocks, int recursions,
                               int codaBlocks, double lambda, float queryDeviation, long seed, ParameterInitialization initialization) {
        super(context);
        if (prefixBlocks < 0 || sharedBlocks <= 0 || recursions <= 0 || codaBlocks < 0 || !(lambda > 0) || lambda > 1
                || !(queryDeviation >= 0) || !Float.isFinite(queryDeviation)) {
            throw new IllegalArgumentException("Invalid Loopback configuration");
        }
        this.recursions = recursions;
        this.lambda = lambda;
        this.width = block.attention().features();
        this.epsilon = 1e-6f;
        int index = 0;
        try {
            for (int i = 0; i < prefixBlocks; i++, index++) prefix.add(register("prefix" + i, new TransformerBlock(context, block, seed + 1000L * index, initialization)));
            for (int i = 0; i < sharedBlocks; i++, index++) shared.add(register("shared" + i, new TransformerBlock(context, block, seed + 1000L * index, initialization)));
            for (int i = 0; i < codaBlocks; i++, index++) coda.add(register("coda" + i, new TransformerBlock(context, block, seed + 1000L * index, initialization)));
            int reads = sharedBlocks * recursions - 1;
            if (reads == 0) {
                queries = null;
            } else if (queryDeviation == 0) {
                queries = constantParameter("queries", Shape.of(reads, width), 0f);
            } else {
                try (Tensor initial = initialization.normal(context, Shape.of(reads, width), seed + 1000L * index, queryDeviation)) {
                    queries = register("queries", initial);
                }
            }
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    /** c⁰_{s,i} = λ^(⌊(s+1)/K⌋ − ⌊i/K⌋), the decay-only prior. */
    public double prior(int step, int source) {
        int k = shared.size();
        return Math.pow(lambda, (step + 1) / k - source / k);
    }

    /** Executed blocks: prefix, K·R shared applications, coda. */
    public int executedBlocks() {
        return prefix.size() + shared.size() * recursions + coda.size();
    }

    public TransformerBlock block(String name) {
        return (TransformerBlock) children().get(name);
    }

    @Override
    public Tensor forward(Tensor input) {
        return run(input, null);
    }

    /** Cached decoding: {@code caches} has one cache per executed block, in execution order. */
    public Tensor decode(Tensor input, KvCache[] caches) {
        if (caches.length != executedBlocks()) {
            throw new IllegalArgumentException("Decoding needs one cache per executed block: " + executedBlocks());
        }
        return run(input, caches);
    }

    private Tensor run(Tensor input, KvCache[] caches) {
        ensureOpen();
        context.requireContext(input);
        int[] slot = {0};
        Tensor state = input.retain();
        List<Tensor> deltas = new ArrayList<>(), keys = new ArrayList<>();
        Tensor h0 = null;
        try {
            for (TransformerBlock block : prefix) state = advance(block, state, caches, slot);
            h0 = state.retain();
            int k = shared.size(), steps = k * recursions;
            for (int s = 0; s < steps; s++) {
                try (Tensor out = apply(shared.get(s % k), state, caches, slot)) {
                    Tensor delta = Ops.subtract(out, state);
                    deltas.add(delta);
                    keys.add(rmsKey(delta));
                }
                Tensor next = read(s, h0, deltas, keys);
                state.close();
                state = next;
            }
            for (TransformerBlock block : coda) state = advance(block, state, caches, slot);
            Tensor result = state;
            state = null;
            return result;
        } finally {
            if (state != null) {
                state.close();
            }
            if (h0 != null) {
                h0.close();
            }
            for (Tensor t : deltas) t.close();
            for (Tensor t : keys) t.close();
        }
    }

    private Tensor read(int s, Tensor h0, List<Tensor> deltas, List<Tensor> keys) {
        double total = 0;
        for (int i = 0; i <= s; i++) total += prior(s, i);
        Tensor[] weights;
        if (s == 0) {
            weights = new Tensor[]{null}; // one source: c = B_0, no query
        } else {
            Tensor[] logits = new Tensor[s + 1];
            try (Tensor q = queries.value(); Tensor row = Ops.slice(q, 0, s - 1, s); Tensor shaped = Ops.reshape(row, Shape.of(1, 1, width))) {
                for (int i = 0; i <= s; i++) {
                    try (Tensor product = Ops.multiply(keys.get(i), shaped); Tensor dot = Ops.sum(product, 2, true);
                         Tensor scaled = Ops.scale(dot, (float) (1 / Math.sqrt(width))); Tensor bias = context.full(Shape.of(), (float) Math.log(prior(s, i)))) {
                        logits[i] = Ops.add(scaled, bias);
                    }
                }
                try (Tensor stacked = Ops.concat(2, logits); Tensor soft = Ops.softmax(stacked, -1); Tensor mass = Ops.scale(soft, (float) total)) {
                    weights = new Tensor[s + 1];
                    for (int i = 0; i <= s; i++) weights[i] = Ops.slice(mass, 2, i, i + 1);
                }
            } finally {
                for (Tensor l : logits) if (l != null) l.close();
            }
        }
        Tensor sum = h0.retain();
        try {
            for (int i = 0; i <= s; i++) {
                try (Tensor term = weights[i] == null ? Ops.scale(deltas.get(i), (float) total) : Ops.multiply(deltas.get(i), weights[i])) {
                    Tensor next = Ops.add(sum, term);
                    sum.close();
                    sum = next;
                }
            }
            Tensor result = sum;
            sum = null;
            return result;
        } finally {
            if (sum != null) {
                sum.close();
            }
            for (Tensor w : weights) if (w != null) w.close();
        }
    }

    private Tensor rmsKey(Tensor delta) {
        try (Tensor squared = Ops.square(delta); Tensor meanSquare = Ops.mean(squared, 2, true);
             Tensor eps = context.full(Shape.of(), epsilon); Tensor shifted = Ops.add(meanSquare, eps); Tensor root = Ops.sqrt(shifted)) {
            return Ops.divide(delta, root);
        }
    }

    private static Tensor apply(TransformerBlock block, Tensor state, KvCache[] caches, int[] slot) {
        return caches == null ? block.forward(state) : block.decode(state, caches[slot[0]++], null);
    }

    private static Tensor advance(TransformerBlock block, Tensor state, KvCache[] caches, int[] slot) {
        try (state) {
            return apply(block, state, caches, slot);
        }
    }
}

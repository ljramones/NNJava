package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.Dropout;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.nn.RmsNorm;
import org.dynamisengine.nn.nn.UnaryModule;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Multi-head latent attention (MLA; DeepSeek-AI, "DeepSeek-V2", 2024, section 2.1). Keys and values are compressed into
 * one latent vector per token, {@code c_KV = W_DKV h}, and expanded per head: {@code k_C = W_UK c_KV},
 * {@code v = W_UV c_KV}. Queries may be compressed the same way: {@code c_Q = W_DQ h}, {@code q_C = W_UQ c_Q}. Rotary
 * positions are decoupled: each head has a rotated query part {@code q_R = RoPE(W_QR c_Q)}, and all heads share one
 * rotated key part {@code k_R = RoPE(W_KR h)}. Scores are {@code [q_C; q_R]·[k_C; k_R] / √(headFeatures + ropeFeatures)}.
 *
 * <p>Decoding caches only {@code c_KV} and {@code k_R}: {@code kvLatent + ropeFeatures} values per token, instead of
 * {@code 2 × kvHeads × headFeatures} for grouped-query attention. With {@code queryLatent} 0 the queries are not
 * compressed; with {@code ropeFeatures} 0 there is no positional part. {@code normalizeLatents} applies the RMS
 * normalization of {@code c_Q} and {@code c_KV} found in DeepSeek's released models; the paper's equations omit it.
 * Inputs and outputs are [batch,time,features].
 */
public final class LatentAttention extends AbstractModule implements UnaryModule {
    private final Config config;
    private final Linear queryDown, queryUp, queryRope, kvDown, keyUp, valueUp, keyRope, output;
    private final RmsNorm queryNorm, kvNorm;
    private final RotaryEmbedding rotary;
    private final Dropout dropout;

    public LatentAttention(ExecutionContext context, Config config, long seed) {
        this(context, config, seed, ParameterInitialization.DEFAULT);
    }

    public LatentAttention(ExecutionContext context, Config config, long seed, ParameterInitialization initialization) {
        super(context);
        this.config = config;
        int heads = config.heads, dh = config.headFeatures, dr = config.ropeFeatures;
        int queryInput = config.queryLatent > 0 ? config.queryLatent : config.features;
        try {
            queryDown = config.queryLatent > 0
                    ? register("queryDown", new Linear(context, config.features, config.queryLatent, seed, false, initialization)) : null;
            queryNorm = config.queryLatent > 0 && config.normalizeLatents
                    ? register("queryNorm", new RmsNorm(context, config.queryLatent, 1e-6f)) : null;
            queryUp = register("queryUp", new Linear(context, queryInput, (long) heads * dh, seed + 1, false, initialization));
            queryRope = dr > 0 ? register("queryRope", new Linear(context, queryInput, (long) heads * dr, seed + 2, false, initialization)) : null;
            kvDown = register("kvDown", new Linear(context, config.features, config.kvLatent, seed + 3, false, initialization));
            kvNorm = config.normalizeLatents ? register("kvNorm", new RmsNorm(context, config.kvLatent, 1e-6f)) : null;
            keyUp = register("keyUp", new Linear(context, config.kvLatent, (long) heads * dh, seed + 4, false, initialization));
            valueUp = register("valueUp", new Linear(context, config.kvLatent, (long) heads * dh, seed + 5, false, initialization));
            keyRope = dr > 0 ? register("keyRope", new Linear(context, config.features, dr, seed + 6, false, initialization)) : null;
            output = register("output", new Linear(context, (long) heads * dh, config.features, seed + 7, false, initialization));
            rotary = dr > 0 ? register("rotary", new RotaryEmbedding(context, config.rotaryBase, true)) : null;
            dropout = register("dropout", new Dropout(context, config.dropout, seed + 8));
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    /** The decoding cache: the latent {@code c_KV} [batch,time,kvLatent] and the rotated shared key [batch,1,time,ropeFeatures]. */
    public static final class LatentCache implements AutoCloseable {
        private Tensor latent, rope;

        public long length() {
            return latent == null ? 0 : latent.shape().dimension(1);
        }

        /** Cached values per token and batch row. */
        public long valuesPerToken() {
            return latent == null ? 0 : latent.shape().dimension(2) + (rope == null ? 0 : rope.shape().dimension(3));
        }

        private Tensor[] append(Tensor newLatent, Tensor newRope) {
            Tensor nextLatent = latent == null ? newLatent.retain() : Ops.concat(1, latent, newLatent);
            Tensor nextRope = null;
            try {
                nextRope = newRope == null ? null : rope == null ? newRope.retain() : Ops.concat(2, rope, newRope);
            } catch (RuntimeException | Error error) {
                nextLatent.close();
                throw error;
            }
            close();
            latent = nextLatent;
            rope = nextRope;
            return new Tensor[]{latent.retain(), rope == null ? null : rope.retain()};
        }

        @Override
        public void close() {
            try (Tensor a = latent; Tensor b = rope) {
                latent = null;
                rope = null;
            }
        }
    }

    @Override
    public Tensor forward(Tensor input) {
        return forward(input, null, true);
    }

    public Tensor forward(Tensor input, Tensor allowed, boolean causal) {
        return compute(input, allowed, causal, null);
    }

    /** Causal decoding that appends to {@code cache}; inference only. */
    public Tensor decode(Tensor input, LatentCache cache, Tensor allowed) {
        ensureOpen();
        if (context.activeTape() != null) {
            throw new IllegalStateException("Cached attention is inference-only");
        }
        return compute(input, allowed, true, java.util.Objects.requireNonNull(cache));
    }

    private Tensor compute(Tensor input, Tensor allowed, boolean causal, LatentCache cache) {
        ensureOpen();
        context.requireContext(input);
        AttentionWeights.requireSequence(input, config.features, "Latent attention input");
        long batch = input.shape().dimension(0), time = input.shape().dimension(1);
        long offset = cache == null ? 0 : cache.length();
        int heads = config.heads, dh = config.headFeatures, dr = config.ropeFeatures;
        try (Tensor compressedQuery = compressQuery(input);
             Tensor queryContent = split(queryUp.forward(compressedQuery), batch, time, heads, dh);
             Tensor query = dr == 0 ? queryContent.retain() : withRope(queryContent, compressedQuery, batch, time, offset);
             Tensor latent = compressKv(input);
             Tensor rope = dr == 0 ? null : rotatedKey(input, batch, time, offset)) {
            Tensor[] all = cache == null ? new Tensor[]{latent.retain(), rope == null ? null : rope.retain()} : cache.append(latent, rope);
            try (Tensor allLatent = all[0]; Tensor allRope = all[1]) {
                long keys = allLatent.shape().dimension(1);
                try (Tensor keyContent = split(keyUp.forward(allLatent), batch, keys, heads, dh);
                     Tensor value = split(valueUp.forward(allLatent), batch, keys, heads, dh);
                     Tensor key = dr == 0 ? keyContent.retain() : withSharedRope(keyContent, allRope, batch, keys);
                     Tensor attended = Attention.scaledDotProduct(query, key, value, allowed, causal, offset, dropout);
                     Tensor ordered = Ops.permute(attended, 0, 2, 1, 3);
                     Tensor packed = Ops.contiguous(ordered);
                     Tensor merged = Ops.reshape(packed, Shape.of(batch, time, (long) heads * dh))) {
                    return output.forward(merged);
                }
            }
        }
    }

    private Tensor compressQuery(Tensor input) {
        if (queryDown == null) {
            return input.retain();
        }
        try (Tensor down = queryDown.forward(input)) {
            return queryNorm == null ? down.retain() : queryNorm.forward(down);
        }
    }

    private Tensor compressKv(Tensor input) {
        try (Tensor down = kvDown.forward(input)) {
            return kvNorm == null ? down.retain() : kvNorm.forward(down);
        }
    }

    private Tensor withRope(Tensor content, Tensor compressedQuery, long batch, long time, long offset) {
        try (Tensor raw = split(queryRope.forward(compressedQuery), batch, time, config.heads, config.ropeFeatures);
             Tensor rotated = rotary.forward(raw, offset)) {
            return Ops.concat(3, content, rotated);
        }
    }

    private Tensor rotatedKey(Tensor input, long batch, long time, long offset) {
        try (Tensor raw = split(keyRope.forward(input), batch, time, 1, config.ropeFeatures)) {
            return rotary.forward(raw, offset);
        }
    }

    private Tensor withSharedRope(Tensor content, Tensor rope, long batch, long keys) {
        try (Tensor shared = Ops.broadcastTo(rope, Shape.of(batch, config.heads, keys, config.ropeFeatures));
             Tensor dense = Ops.contiguous(shared)) {
            return Ops.concat(3, content, dense);
        }
    }

    /** [batch,time,heads×width] (taking ownership) to [batch,heads,time,width]. */
    private static Tensor split(Tensor flat, long batch, long time, int heads, int width) {
        try (flat; Tensor shaped = Ops.reshape(flat, Shape.of(batch, time, heads, width))) {
            return Ops.permute(shaped, 0, 2, 1, 3);
        }
    }

    @Override
    protected java.util.Map<String, String> localConfiguration() {
        return java.util.Map.of("features", Integer.toString(config.features), "heads", Integer.toString(config.heads),
                "headFeatures", Integer.toString(config.headFeatures), "ropeFeatures", Integer.toString(config.ropeFeatures),
                "kvLatent", Integer.toString(config.kvLatent), "queryLatent", Integer.toString(config.queryLatent),
                "normalizeLatents", Boolean.toString(config.normalizeLatents));
    }

    /**
     * @param headFeatures content features per head (d_h)
     * @param ropeFeatures decoupled rotary features per head (d_R), even, or 0 for none
     * @param kvLatent     key/value latent width (d_c)
     * @param queryLatent  query latent width (d_c'), or 0 for uncompressed queries
     */
    public record Config(int features, int heads, int headFeatures, int ropeFeatures, int kvLatent, int queryLatent,
                         double rotaryBase, boolean normalizeLatents, float dropout) {
        public Config {
            if (features <= 0 || heads <= 0 || headFeatures <= 0 || ropeFeatures < 0 || ropeFeatures % 2 != 0
                    || kvLatent <= 0 || queryLatent < 0 || !Double.isFinite(rotaryBase) || rotaryBase <= 0
                    || !Float.isFinite(dropout) || dropout < 0 || dropout >= 1) {
                throw new IllegalArgumentException("Invalid latent attention configuration");
            }
        }
    }
}

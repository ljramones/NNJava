package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.*;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.CachedAttention;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Configurable self-attention building block; inputs and outputs are [batch,time,features].
 */
public final class MultiHeadAttention extends AbstractModule implements UnaryModule {
    private final Config config;
    private final Linear query, key, value, output;
    private final Dropout dropout;
    private final RotaryEmbedding rotary;

    public MultiHeadAttention(ExecutionContext context, int features, int heads, int kvHeads, long seed) {
        this(context, new Config(features, heads, kvHeads, false, true, 10000, 0), seed);
    }

    public MultiHeadAttention(ExecutionContext context, Config config, long seed) {
        this(context, config, seed, ParameterInitialization.DEFAULT);
    }

    public MultiHeadAttention(ExecutionContext context, Config config, long seed, ParameterInitialization initialization) {
        this(context, config, seed, initialization, InferenceWeights.none());
    }

    MultiHeadAttention(ExecutionContext context, Config config, long seed, ParameterInitialization initialization, InferenceWeights weights) {
        super(context);
        this.config = config;
        int kvFeatures = Math.multiplyExact(config.kvHeads, config.features / config.heads);
        try {
            query = register("query", weights.linear(context, "query", config.features, config.features, seed, config.bias, initialization));
            key = register("key", weights.linear(context, "key", config.features, kvFeatures, seed + 1, config.bias, initialization));
            value = register("value", weights.linear(context, "value", config.features, kvFeatures, seed + 2, config.bias, initialization));
            output = register("output", weights.linear(context, "output", config.features, config.features, seed + 3, config.bias, initialization));
            dropout = register("dropout", new Dropout(context, config.dropout, seed + 4));
            rotary = config.rotary ? register("rotary", new RotaryEmbedding(context, config.rotaryBase, config.rotaryFactorArray(), true)) : null;
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    @Override
    public Tensor forward(Tensor input) {
        return forward(input, null, true);
    }

    public Tensor forward(Tensor input, Tensor allowed, boolean causal) {
        return forward(input, allowed, causal, null);
    }

    /**
     * Explicit INT32 positions broadcast to [batch,heads,time], for packed document training.
     */
    public Tensor forward(Tensor input, Tensor allowed, boolean causal, Tensor positions) {
        return compute(input, allowed, causal, null, positions);
    }

    public Tensor decode(Tensor input, KvCache cache, Tensor allowed) {
        return decode(input, (CachedAttention) cache, allowed);
    }

    public Tensor decode(Tensor input, CachedAttention cache, Tensor allowed) {
        ensureOpen();
        if (context.activeTape() != null) {
            throw new IllegalStateException("Cached attention is inference-only");
        }
        return compute(input, allowed, true, cache, null);
    }

    private Tensor compute(Tensor input, Tensor allowed, boolean causal, CachedAttention cache, Tensor positions) {
        ensureOpen();
        context.requireContext(input);
        if (input.shape().rank() != 3 || input.shape().dimension(2) != config.features || input.shape().dimension(1) == 0) {
            throw new IllegalArgumentException("Attention input must be nonempty [batch,time,features]");
        }
        long batch = input.shape().dimension(0), time = input.shape().dimension(1);
        long position = cache == null ? 0 : cache.length();
        try (Tensor q = project(query, input, batch, time, config.heads);
             Tensor k = project(key, input, batch, time, config.kvHeads);
             Tensor v = project(value, input, batch, time, config.kvHeads);
             Tensor rq = rotate(q, positions, position);
             Tensor rk = rotate(k, positions, position)) {
            try (Tensor attended = cache == null ? Attention.scaledDotProduct(rq, rk, v, allowed, causal, position, dropout)
                    : cache instanceof KvCache fixed ? fixed.attend(rq, rk, v, allowed, dropout) : cache.attend(rq, rk, v, allowed);
                 Tensor ordered = Ops.permute(attended, 0, 2, 1, 3); Tensor packed = Ops.contiguous(ordered);
                 Tensor merged = Ops.reshape(packed, Shape.of(batch, time, config.features))) {
                return output.forward(merged);
            }
        }
    }

    private Tensor rotate(Tensor value, Tensor positions, long offset) {
        return rotary == null ? value.retain() : positions == null ? rotary.forward(value, offset) : rotary.forward(value, positions);
    }

    private Tensor project(Linear projection, Tensor input, long batch, long time, int heads) {
        try (Tensor values = projection.forward(input); Tensor split = Ops.reshape(values, Shape.of(batch, time, heads, config.features / config.heads))) {
            return Ops.permute(split, 0, 2, 1, 3);
        }
    }

    @Override
    protected java.util.Map<String, String> localConfiguration() {
        return java.util.Map.of("features", Integer.toString(config.features), "heads", Integer.toString(config.heads),
                "kvHeads", Integer.toString(config.kvHeads));
    }

    /**
     * @param rotaryFactors per-pair rotary frequency divisors (Llama 3.1 scaling), one per pair of a head; empty for
     *                      the standard frequencies
     */
    public record Config(int features, int heads, int kvHeads, boolean bias, boolean rotary, double rotaryBase,
                         float dropout, java.util.List<Float> rotaryFactors) {
        public Config {
            rotaryFactors = java.util.List.copyOf(rotaryFactors);
            if (features <= 0 || heads <= 0 || kvHeads <= 0 || features % heads != 0 || heads % kvHeads != 0
                    || rotary && features / heads % 2 != 0 || !Double.isFinite(rotaryBase) || rotaryBase <= 0
                    || !Float.isFinite(dropout) || dropout < 0 || dropout >= 1
                    || !rotaryFactors.isEmpty() && (!rotary || rotaryFactors.size() != features / heads / 2
                    || rotaryFactors.stream().anyMatch(f -> !(f > 0) || !Float.isFinite(f)))) {
                throw new IllegalArgumentException("Invalid attention configuration");
            }
        }

        /** Standard rotary frequencies. */
        public Config(int features, int heads, int kvHeads, boolean bias, boolean rotary, double rotaryBase, float dropout) {
            this(features, heads, kvHeads, bias, rotary, rotaryBase, dropout, java.util.List.of());
        }

        double[] rotaryFactorArray() {
            return rotaryFactors.isEmpty() ? null : rotaryFactors.stream().mapToDouble(Float::doubleValue).toArray();
        }
    }
}

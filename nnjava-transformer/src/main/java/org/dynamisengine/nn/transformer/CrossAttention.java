package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.Dropout;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Multi-head cross-attention: queries from the input [batch,queries,features], keys and values from a memory
 * [batch,keys,memoryFeatures] such as encoder output or another modality. Key/value heads may be grouped as in
 * {@link MultiHeadAttention}. Cross-attention is not causal and uses no rotary positions.
 *
 * <p>{@link #memory} projects the keys and values once, so a decoder can reuse them at every step: the encoder-decoder
 * form of a KV cache. Masks are BOOL, true where allowed, and broadcast to [batch,heads,queries,keys].
 */
public final class CrossAttention extends AbstractModule {
    private final Config config;
    private final Linear query, key, value, output;
    private final Dropout dropout;

    public CrossAttention(ExecutionContext context, Config config, long seed) {
        this(context, config, seed, ParameterInitialization.DEFAULT);
    }

    /** Parameters use the seeds of {@link MultiHeadAttention}: query, key, value and output from {@code seed}. */
    public CrossAttention(ExecutionContext context, Config config, long seed, ParameterInitialization initialization) {
        super(context);
        this.config = config;
        int kvFeatures = Math.multiplyExact(config.kvHeads, config.features / config.heads);
        try {
            query = register("query", new Linear(context, config.features, config.features, seed, config.bias, initialization));
            key = register("key", new Linear(context, config.memoryFeatures, kvFeatures, seed + 1, config.bias, initialization));
            value = register("value", new Linear(context, config.memoryFeatures, kvFeatures, seed + 2, config.bias, initialization));
            output = register("output", new Linear(context, config.features, config.features, seed + 3, config.bias, initialization));
            dropout = register("dropout", new Dropout(context, config.dropout, seed + 4));
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    /** Projected keys and values of a memory, [batch,kvHeads,keys,headFeatures] each. Close after the last use. */
    public static final class Memory implements AutoCloseable {
        private final Tensor key, value;

        private Memory(Tensor key, Tensor value) {
            this.key = key;
            this.value = value;
        }

        public long length() {
            return key.shape().dimension(2);
        }

        @Override
        public void close() {
            try (key; value) {
                // Release both projections.
            }
        }
    }

    public Memory memory(Tensor memory) {
        ensureOpen();
        context.requireContext(memory);
        AttentionWeights.requireSequence(memory, config.memoryFeatures, "Cross-attention memory");
        long batch = memory.shape().dimension(0), time = memory.shape().dimension(1);
        Tensor k = project(key, memory, batch, time, config.kvHeads);
        try {
            return new Memory(k, project(value, memory, batch, time, config.kvHeads));
        } catch (RuntimeException | Error error) {
            k.close();
            throw error;
        }
    }

    public Tensor forward(Tensor input, Tensor memory, Tensor allowed) {
        try (Memory projected = memory(memory)) {
            return forward(input, projected, allowed);
        }
    }

    public Tensor forward(Tensor input, Memory memory, Tensor allowed) {
        ensureOpen();
        context.requireContext(input);
        AttentionWeights.requireSequence(input, config.features, "Cross-attention input");
        long batch = input.shape().dimension(0), time = input.shape().dimension(1);
        if (memory.key.shape().dimension(0) != batch) {
            throw new IllegalArgumentException("Input and memory must share the batch size");
        }
        try (Tensor q = project(query, input, batch, time, config.heads);
             Tensor attended = Attention.scaledDotProduct(q, memory.key, memory.value, allowed, false, 0, dropout);
             Tensor ordered = Ops.permute(attended, 0, 2, 1, 3);
             Tensor packed = Ops.contiguous(ordered);
             Tensor merged = Ops.reshape(packed, Shape.of(batch, time, config.features))) {
            return output.forward(merged);
        }
    }

    private Tensor project(Linear projection, Tensor input, long batch, long time, int heads) {
        try (Tensor values = projection.forward(input);
             Tensor split = Ops.reshape(values, Shape.of(batch, time, heads, config.features / config.heads))) {
            return Ops.permute(split, 0, 2, 1, 3);
        }
    }

    @Override
    protected java.util.Map<String, String> localConfiguration() {
        return java.util.Map.of("features", Integer.toString(config.features), "memoryFeatures",
                Integer.toString(config.memoryFeatures), "heads", Integer.toString(config.heads),
                "kvHeads", Integer.toString(config.kvHeads));
    }

    public record Config(int features, int memoryFeatures, int heads, int kvHeads, boolean bias, float dropout) {
        public Config {
            if (features <= 0 || memoryFeatures <= 0 || heads <= 0 || kvHeads <= 0 || features % heads != 0
                    || heads % kvHeads != 0 || !Float.isFinite(dropout) || dropout < 0 || dropout >= 1) {
                throw new IllegalArgumentException("Invalid cross-attention configuration");
            }
        }
    }
}

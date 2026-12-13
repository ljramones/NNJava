package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.backend.Operation;
import org.dynamisengine.nn.backend.PagedAttentionState;
import org.dynamisengine.nn.model.ComponentSpec;
import org.dynamisengine.nn.nn.*;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.CachedAttention;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.runtime.PagedAttentionCache;
import org.dynamisengine.nn.runtime.RecordedExecution;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

/**
 * Generic causal decoder composition. Applications supply token IDs, masks, data, and recipes.
 */
public final class CausalLanguageModel extends AbstractModule implements UnaryModule {
    private final Definition definition;
    private final boolean inferenceOnly;
    private final long frozenWeightBytes;
    private final Embedding embedding;
    private final Dropout embeddingDropout;
    private final List<TransformerBlock> blocks = new ArrayList<>();
    private final UnaryModule finalNorm;
    private final Linear output;
    private ActivationCheckpointing activationCheckpointing = ActivationCheckpointing.disabled();

    private CausalLanguageModel(ExecutionContext context, Definition definition, ParameterInitialization initialization) {
        this(context, definition, initialization, InferenceWeights.none(), false);
    }

    private CausalLanguageModel(ExecutionContext context, Definition definition, ParameterInitialization initialization, InferenceWeights weights, boolean inferenceOnly) {
        super(context);
        this.definition = definition;
        this.inferenceOnly = inferenceOnly;
        frozenWeightBytes = weights.residentBytes();
        try {
            embedding = register("embedding", weights.embedding(context, "embedding", definition.vocabularySize, definition.modelWidth,
                    ModelBuild.seed(definition.seed, "embedding"), initialization));
            embeddingDropout = register("embeddingDropout", new Dropout(context, definition.embeddingDropout,
                    ModelBuild.seed(definition.seed, "embeddingDropout")));
            for (int i = 0; i < definition.blockCount; i++) {
                String name = "block" + i;
                blocks.add(register(name, new TransformerBlock(context, definition.block, ModelBuild.seed(definition.seed, name), initialization, weights.scope(name))));
            }
            finalNorm = !definition.finalNormalization ? null : register("finalNorm",
                    definition.block.normalization() == NormalizationKind.RMS
                            ? new RmsNorm(context, definition.modelWidth, definition.block.epsilon())
                            : new LayerNorm(context, definition.modelWidth, definition.block.epsilon()));
            output = register("output", definition.tieInputOutputEmbeddings
                    ? embedding.tiedProjection()
                    : weights.linear(context, "output", definition.modelWidth, definition.vocabularySize, ModelBuild.seed(definition.seed, "output"), false, initialization));
            if (inferenceOnly) {
                training(false);
            }
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    @Override
    public void training(boolean value) {
        ensureOpen();
        if (inferenceOnly && value) {
            throw new IllegalStateException("Frozen inference models cannot enter training mode");
        }
        super.training(value);
    }

    public Definition definition() {
        ensureOpen();
        return definition;
    }

    public ActivationCheckpointing activationCheckpointing() {
        ensureOpen();
        return activationCheckpointing;
    }

    /**
     * Configure before binding a Trainer, outside recording and with no outstanding saved values.
     */
    public CausalLanguageModel activationCheckpointing(ActivationCheckpointing policy) {
        ensureOpen();
        java.util.Objects.requireNonNull(policy);
        if (inferenceOnly && policy.enabled()) {
            throw new UnsupportedOperationException("Frozen inference models cannot checkpoint training activations");
        }
        if (context.activeTape() != null) {
            throw new IllegalStateException("Configure activation checkpointing outside a tape");
        }
        for (var parameter : namedParameters().values()) {
            try (var value = parameter.value()) {
                org.dynamisengine.nn.tensor.TensorAccess.validateTrainability(value);
            }
        }
        activationCheckpointing = policy;
        return this;
    }

    @Override
    public Map<String, String> trainingConfiguration() {
        var values = new java.util.LinkedHashMap<>(super.trainingConfiguration());
        if (activationCheckpointing.enabled()) {
            values.put("activationCheckpointing.blocksPerSegment", Integer.toString(activationCheckpointing.blocksPerSegment()));
        }
        return Map.copyOf(values);
    }

    /**
     * Unique persistent weight payload. Excludes caches, gradients, object headers and provider workspace.
     */
    public long weightStorageBytes() {
        ensureOpen();
        var seen = new java.util.HashSet<Long>();
        long bytes = frozenWeightBytes;
        for (var parameter : namedParameters().values()) {
            try (var value = parameter.value()) {
                if (seen.add(value.id())) {
                    bytes = Math.addExact(bytes, context.tensorAllocationBytes(value.dtype(), value.shape().elements()));
                }
            }
        }
        return bytes;
    }

    /**
     * Borrowed execution context, for adapters using this model's public inference API.
     */
    public ExecutionContext executionContext() {
        ensureOpen();
        return context;
    }

    @Override
    public Tensor forward(Tensor tokens) {
        return forward(tokens, null);
    }

    public Tensor forward(Tensor tokens, Tensor allowed) {
        return forward(tokens, allowed, null);
    }

    /**
     * Training/full-sequence positions are INT32 [batch,1,time]; inference sessions retain their own offsets.
     */
    public Tensor forward(Tensor tokens, Tensor allowed, Tensor positions) {
        validateForward(tokens, allowed, positions);
        return compute(tokens, allowed, null, positions);
    }

    /**
     * Full FP32 decoder context with projection only at selected flattened [batch,time] rows.
     * Indexes are INT32 [N], nonempty, strictly increasing and within tokens.shape().elements().
     * Returns owned FP32 [N,vocabulary]; original token positions and attention remain unchanged.
     */
    public Tensor forwardSelected(Tensor tokens, Tensor allowed, Tensor positions, Tensor selectedRows) {
        validateForward(tokens, allowed, positions);
        context.requireContext(selectedRows);
        if (inferenceOnly) throw new UnsupportedOperationException("Selected readout requires an FP32 parameter model");
        if (selectedRows.dtype() != DType.INT32 || selectedRows.shape().rank() != 1 || selectedRows.shape().elements() == 0
                || selectedRows.shape().elements() > tokens.shape().elements()) {
            throw new IllegalArgumentException("Selected rows must be nonempty INT32 [N] within the flattened token grid");
        }
        int previous = -1;
        for (int row : selectedRows.toIntArray()) {
            if (row <= previous || row >= tokens.shape().elements()) throw new IllegalArgumentException("Selected rows must be ordered, unique and in range");
            previous = row;
        }
        if (!context.supports(Operation.GATHER, DType.FP32)
                || context.activeTape() != null && !context.supports(Operation.SCATTER_ADD, DType.FP32)) {
            throw new UnsupportedOperationException("Selected readout requires gather and its training scatter-add capability");
        }
        return compute(tokens, allowed, null, positions, selectedRows);
    }

    private void validateForward(Tensor tokens, Tensor allowed, Tensor positions) {
        validateTokens(tokens);
        validateMask(allowed, tokens.shape().dimension(0), tokens.shape().dimension(1), tokens.shape().dimension(1));
        if (positions != null) {
            context.requireContext(positions);
            if (positions.dtype() != DType.INT32 || !positions.shape().equals(Shape.of(tokens.shape().dimension(0), 1, tokens.shape().dimension(1)))) {
                throw new IllegalArgumentException("Positions must be INT32 [batch,1,time]");
            }
            for (int value : positions.toIntArray()) {
                if (value < 0 || value >= definition.contextLength) {
                    throw new IllegalArgumentException("Position outside model context");
                }
            }
        }
    }

    /**
     * The caller explicitly selects evaluation mode; this method never changes shared model mode.
     */
    public InferenceSession newSession(int batchSize) {
        return newSession(batchSize, InferenceOptions.defaults());
    }

    public InferenceSession newSession(int batchSize, InferenceOptions options) {
        return new InferenceSession(this, batchSize, options);
    }

    private void validateTokens(Tensor tokens) {
        ensureOpen();
        context.requireContext(tokens);
        if (inferenceOnly && (isTraining() || context.activeTape() != null)) {
            throw new IllegalStateException("Frozen models require inference without a gradient tape");
        }
        if (tokens.dtype() != DType.INT32 || tokens.shape().rank() != 2
                || tokens.shape().dimension(0) <= 0 || tokens.shape().dimension(1) <= 0
                || tokens.shape().dimension(1) > definition.contextLength) {
            throw new IllegalArgumentException(definition.name + ": tokens must be nonempty INT32 [batch,time] within contextLength");
        }
    }

    private void validateMask(Tensor allowed, long batch, long queries, long keys) {
        if (allowed == null) {
            return;
        }
        context.requireContext(allowed);
        Shape scores = Shape.of(batch, definition.block.attention().heads(), queries, keys);
        if (allowed.dtype() != DType.BOOL || !Shape.broadcast(allowed.shape(), scores).equals(scores)) {
            throw new IllegalArgumentException(definition.name + ": allowed mask must be BOOL and broadcast to " + scores);
        }
    }

    private Tensor compute(Tensor tokens, Tensor allowed, CachedAttention[] caches) {
        return compute(tokens, allowed, caches, null);
    }

    private Tensor compute(Tensor tokens, Tensor allowed, CachedAttention[] caches, Tensor positions) {
        return compute(tokens, allowed, caches, positions, null);
    }

    private Tensor compute(Tensor tokens, Tensor allowed, CachedAttention[] caches, Tensor positions, Tensor selectedRows) {
        try (Tensor embedded = embedding.forward(tokens)) {
            Tensor hidden = embeddingDropout.forward(embedded);
            try {
                for (int i = 0; i < blocks.size(); ) {
                    int count = caches == null && context.activeTape() != null && activationCheckpointing.enabled()
                            ? Math.min(activationCheckpointing.blocksPerSegment(), blocks.size() - i) : 1;
                    Tensor next = caches != null ? blocks.get(i).decode(hidden, caches[i], allowed)
                            : context.activeTape() != null && activationCheckpointing.enabled() ? checkpoint(i, i + count, hidden, allowed, positions)
                            : blocks.get(i).forward(hidden, allowed, positions);
                    hidden.close();
                    hidden = next;
                    i += count;
                }
                try (Tensor normalized = finalNorm == null ? hidden.retain() : finalNorm.forward(hidden)) {
                    if (selectedRows != null) {
                        try (var packed = Ops.contiguous(normalized);
                             var flat = Ops.reshape(packed, Shape.of(tokens.shape().elements(), definition.modelWidth));
                             var selected = Ops.gather(flat, 0, selectedRows)) {
                            return output.forward(selected);
                        }
                    }
                    return output.forward(normalized);
                }
            } finally {
                hidden.close();
            }
        }
    }

    private Tensor checkpoint(int start, int end, Tensor hidden, Tensor allowed, Tensor positions) {
        var inputs = new ArrayList<Tensor>();
        inputs.add(hidden);
        if (allowed != null) {
            inputs.add(allowed);
        }
        if (positions != null) {
            inputs.add(positions);
        }
        boolean hasMask = allowed != null, hasPositions = positions != null;
        return Recomputation.apply(blocks.subList(start, end), inputs, values -> {
            Tensor current = values.getFirst().retain();
            try {
                for (int i = start; i < end; i++) {
                    Tensor next = blocks.get(i).forward(current, hasMask ? values.get(1) : null, hasPositions ? values.get(hasMask ? 2 : 1) : null);
                    current.close();
                    current = next;
                }
                Tensor result = current;
                current = null;
                return result;
            } finally {
                if (current != null) {
                    current.close();
                }
            }
        });
    }

    @Override
    protected Map<String, String> localConfiguration() {
        var values = new java.util.LinkedHashMap<>(ModelBuild.configuration(definition.specification()));
        if (inferenceOnly) {
            values.put("inferenceOnly", "true");
        }
        return Map.copyOf(values);
    }

    @Override
    protected void validateLocalState(Map<String, Long> state) {
        if (inferenceOnly && state.get("$training") != 0) {
            throw new IllegalArgumentException("Frozen inference models cannot restore training mode");
        }
    }

    public record Definition(String name, int vocabularySize, int modelWidth, int blockCount, int contextLength,
                             TransformerBlock.Config block, boolean finalNormalization,
                             boolean tieInputOutputEmbeddings, float embeddingDropout, long seed)
            implements ModelDefinition<CausalLanguageModel> {
        public Definition {
            ModelBuild.name(name);
            java.util.Objects.requireNonNull(block);
            if (vocabularySize <= 0 || modelWidth <= 0 || blockCount <= 0 || contextLength <= 0) {
                throw new IllegalArgumentException(name + ": vocabularySize, modelWidth, blockCount and contextLength must be positive");
            }
            if (block.attention().features() != modelWidth) {
                throw new IllegalArgumentException(name + ": attention width differs from modelWidth");
            }
            new Layers.DropoutSpec(embeddingDropout);
        }

        public static Definition fromSpec(ComponentSpec spec) {
            spec.require("nnjava.causalLanguageModel", 1, "vocabularySize", "modelWidth", "blockCount", "contextLength",
                    "finalNormalization", "tieInputOutputEmbeddings", "embeddingDropout", "seed");
            if (spec.children().size() != 1 || !spec.children().getFirst().name().equals("block")) {
                throw new IllegalArgumentException(spec.name() + ": expected one decoder block template");
            }
            return new Definition(spec.name(), spec.intValue("vocabularySize"), spec.intValue("modelWidth"), spec.intValue("blockCount"),
                    spec.intValue("contextLength"), TransformerBlock.Config.fromSpec(spec.children().getFirst()),
                    spec.booleanValue("finalNormalization"), spec.booleanValue("tieInputOutputEmbeddings"),
                    spec.floatValue("embeddingDropout"), spec.longValue("seed"));
        }

        @Override
        public void validate(ExecutionContext context) {
            validate(context, ParameterInitialization.DEFAULT);
        }

        @Override
        public void validate(ExecutionContext context, ParameterInitialization initialization) {
            ModelBuild.context(context);
            java.util.Objects.requireNonNull(initialization).validate(context, name + ".embedding.weight", Shape.of(vocabularySize, modelWidth));
            ModelBuild.require(context, name + ".embedding", DType.FP32, Operation.GATHER, Operation.SCATTER_ADD, Operation.COPY, Operation.FILL);
            for (int i = 0; i < blockCount; i++) {
                block.validate(context, name + ".block" + i, initialization);
            }
            new Layers.DropoutSpec(embeddingDropout).validate(context, Shape.of(modelWidth), name + ".embeddingDropout");
            if (finalNormalization) {
                new Layers.Normalization(block.normalization(), block.epsilon()).validate(context, Shape.of(modelWidth), name + ".finalNorm");
            }
            if (!tieInputOutputEmbeddings) {
                initialization.validate(context, name + ".output.weight", Shape.of(vocabularySize, modelWidth));
            }
        }

        @Override
        public CausalLanguageModel build(ExecutionContext context) {
            return build(context, ParameterInitialization.DEFAULT);
        }

        @Override
        public CausalLanguageModel build(ExecutionContext context, ParameterInitialization initialization) {
            validate(context, initialization);
            return new CausalLanguageModel(context, this, initialization);
        }

        /**
         * Canonical matrix bindings only; returned model owns retained handles and starts in evaluation mode.
         */
        public CausalLanguageModel buildInference(ExecutionContext context, Map<String, org.dynamisengine.nn.runtime.QuantizedWeights> matrices) {
            var weights = InferenceWeights.of(matrices);
            weights.validate(context, matrixShapes());
            validate(context, ParameterInitialization.ZEROS);
            return new CausalLanguageModel(context, this, ParameterInitialization.ZEROS, weights, true);
        }

        public Map<String, Shape> matrixShapes() {
            var shapes = new java.util.LinkedHashMap<String, Shape>();
            shapes.put("embedding.weight", Shape.of(vocabularySize, modelWidth));
            if (!tieInputOutputEmbeddings) {
                shapes.put("output.weight", Shape.of(vocabularySize, modelWidth));
            }
            int kv = block.attention().kvHeads() * (modelWidth / block.attention().heads());
            for (int i = 0; i < blockCount; i++) {
                String prefix = "block" + i + ".";
                for (String projection : List.of("query", "key", "value", "output")) {
                    shapes.put(prefix + "attention." + projection + ".weight", Shape.of(
                            projection.equals("key") || projection.equals("value") ? kv : modelWidth, modelWidth));
                }
                shapes.put(prefix + "feedForward.up.weight", Shape.of(block.hiddenWidth(), modelWidth));
                shapes.put(prefix + "feedForward.down.weight", Shape.of(modelWidth, block.hiddenWidth()));
                if (block.feedForward() == FeedForwardKind.SWIGLU) {
                    shapes.put(prefix + "feedForward.gate.weight", Shape.of(block.hiddenWidth(), modelWidth));
                }
            }
            return java.util.Collections.unmodifiableMap(shapes);
        }

        /**
         * Canonical FP32 parameter geometry; tied readout is represented only by embedding.weight.
         */
        public Map<String, Shape> parameterShapes() {
            var shapes = new java.util.LinkedHashMap<>(matrixShapes());
            int kv = block.attention().kvHeads() * (modelWidth / block.attention().heads());
            for (int i = 0; i < blockCount; i++) {
                String prefix = "block" + i + ".";
                for (String norm : List.of("attentionNorm", "feedForwardNorm")) {
                    shapes.put(prefix + norm + ".weight", Shape.of(modelWidth));
                    if (block.normalization() == NormalizationKind.LAYER) {
                        shapes.put(prefix + norm + ".bias", Shape.of(modelWidth));
                    }
                }
                if (block.attention().bias()) {
                    for (String projection : List.of("query", "key", "value", "output")) {
                        shapes.put(prefix + "attention." + projection + ".bias", Shape.of(projection.equals("key") || projection.equals("value") ? kv : modelWidth));
                    }
                }
            }
            if (finalNormalization) {
                shapes.put("finalNorm.weight", Shape.of(modelWidth));
                if (block.normalization() == NormalizationKind.LAYER) {
                    shapes.put("finalNorm.bias", Shape.of(modelWidth));
                }
            }
            return java.util.Collections.unmodifiableMap(shapes);
        }

        @Override
        public ComponentSpec specification() {
            return new ComponentSpec("nnjava.causalLanguageModel", 1, name, Map.of("vocabularySize", Integer.toString(vocabularySize),
                    "modelWidth", Integer.toString(modelWidth), "blockCount", Integer.toString(blockCount), "contextLength", Integer.toString(contextLength),
                    "finalNormalization", Boolean.toString(finalNormalization), "tieInputOutputEmbeddings", Boolean.toString(tieInputOutputEmbeddings),
                    "embeddingDropout", Float.toHexString(embeddingDropout), "seed", Long.toString(seed)), List.of(block.specification("block")));
        }
    }

    public static final class Builder {
        private final AttentionBuilder attention = new AttentionBuilder();
        private final FeedForwardBuilder feedForward = new FeedForwardBuilder();
        private String name = "decoder";
        private int vocabularySize, modelWidth = 128, blockCount = 2, contextLength = 512;
        private long seed;
        private boolean finalNormalization = true, tieEmbeddings = true;
        private float epsilon = 1e-5f, embeddingDropout, residualDropout;
        private NormalizationKind normalization = NormalizationKind.RMS;

        private Builder() {
        }

        public Builder name(String value) {
            ModelBuild.name(value);
            name = value;
            return this;
        }

        public Builder vocabularySize(int value) {
            vocabularySize = value;
            return this;
        }

        public Builder modelWidth(int value) {
            modelWidth = value;
            return this;
        }

        public Builder blockCount(int value) {
            blockCount = value;
            return this;
        }

        public Builder contextLength(int value) {
            contextLength = value;
            return this;
        }

        public Builder seed(long value) {
            seed = value;
            return this;
        }

        public Builder attention(Consumer<AttentionBuilder> settings) {
            settings.accept(attention);
            return this;
        }

        public Builder feedForward(Consumer<FeedForwardBuilder> settings) {
            settings.accept(feedForward);
            return this;
        }

        public Builder normalization(NormalizationKind value) {
            normalization = java.util.Objects.requireNonNull(value);
            return this;
        }

        public Builder normalizationEpsilon(float value) {
            epsilon = value;
            return this;
        }

        public Builder finalNormalization(boolean value) {
            finalNormalization = value;
            return this;
        }

        public Builder tieInputOutputEmbeddings(boolean value) {
            tieEmbeddings = value;
            return this;
        }

        public Builder embeddingDropout(float value) {
            embeddingDropout = value;
            return this;
        }

        public Builder residualDropout(float value) {
            residualDropout = value;
            return this;
        }

        public Definition define() {
            MultiHeadAttention.Config config;
            try {
                config = new MultiHeadAttention.Config(modelWidth, attention.queryHeads,
                        attention.keyValueHeads == 0 ? attention.queryHeads : attention.keyValueHeads,
                        attention.bias, attention.rotary, attention.rotaryBase, attention.dropout, attention.rotaryFactors);
            } catch (IllegalArgumentException error) {
                throw new IllegalArgumentException(name + ".attention: check head divisibility, rotary dimensions, and dropout", error);
            }
            int hidden = feedForward.hiddenWidth == 0 ? Math.multiplyExact(modelWidth, 4) : feedForward.hiddenWidth;
            var block = new TransformerBlock.Config(config, hidden, feedForward.kind, normalization, epsilon, residualDropout);
            return new Definition(name, vocabularySize, modelWidth, blockCount, contextLength, block, finalNormalization,
                    tieEmbeddings, embeddingDropout, seed);
        }

        public CausalLanguageModel build(ExecutionContext context) {
            return define().build(context);
        }

        public CausalLanguageModel build(ExecutionContext context, ParameterInitialization initialization) {
            return define().build(context, initialization);
        }

        public CausalLanguageModel buildInference(ExecutionContext context, Map<String, org.dynamisengine.nn.runtime.QuantizedWeights> matrices) {
            return define().buildInference(context, matrices);
        }
    }

    public static final class AttentionBuilder {
        private int queryHeads = 4, keyValueHeads;
        private boolean bias, rotary = true;
        private double rotaryBase = 10_000;
        private java.util.List<Float> rotaryFactors = java.util.List.of();
        private float dropout;

        private AttentionBuilder() {
        }

        public AttentionBuilder queryHeads(int value) {
            queryHeads = value;
            return this;
        }

        public AttentionBuilder keyValueHeads(int value) {
            if (value <= 0) {
                throw new IllegalArgumentException("keyValueHeads must be positive");
            }
            keyValueHeads = value;
            return this;
        }

        public AttentionBuilder bias(boolean value) {
            bias = value;
            return this;
        }

        public AttentionBuilder rotaryPositions() {
            rotary = true;
            return this;
        }

        public AttentionBuilder rotaryPositions(boolean value) {
            rotary = value;
            return this;
        }

        public AttentionBuilder rotaryBase(double value) {
            rotaryBase = value;
            return this;
        }

        /** Per-pair divisors of the rotary frequencies (Llama 3.1 {@code rope_freqs}); none gives the standard frequencies. */
        public AttentionBuilder rotaryFrequencyFactors(float... factors) {
            var list = new java.util.ArrayList<Float>(factors.length);
            for (float factor : factors) {
                list.add(factor);
            }
            rotaryFactors = java.util.List.copyOf(list);
            return this;
        }

        public AttentionBuilder dropout(float value) {
            dropout = value;
            return this;
        }
    }

    public static final class FeedForwardBuilder {
        private int hiddenWidth;
        private FeedForwardKind kind = FeedForwardKind.SWIGLU;

        private FeedForwardBuilder() {
        }

        public FeedForwardBuilder hiddenWidth(int value) {
            if (value <= 0) {
                throw new IllegalArgumentException("hiddenWidth must be positive");
            }
            hiddenWidth = value;
            return this;
        }

        public FeedForwardBuilder swiGlu() {
            kind = FeedForwardKind.SWIGLU;
            return this;
        }

        public FeedForwardBuilder gelu() {
            kind = FeedForwardKind.GELU;
            return this;
        }

        public FeedForwardBuilder silu() {
            kind = FeedForwardKind.SILU;
            return this;
        }

        public FeedForwardBuilder relu() {
            kind = FeedForwardKind.RELU;
            return this;
        }
    }

    /**
     * Owns caches and borrows model weights. Failed compute invalidates this session.
     */
    public static final class InferenceSession implements AutoCloseable {
        private final CausalLanguageModel model;
        private final int batchSize;
        private final CachedAttention[] caches;
        private final KvCache[] fixed;
        private final PagedAttentionCache paged;
        private final InferenceOptions options;
        private final Parameter[] parameters;
        private final long[] versions;
        private final long structureVersion;
        private RecordedExecution recording;
        private Tensor tokenInput;
        private int recordingTokens, recordings, runs;
        private long recordingGeneration;
        private long length;
        private boolean closed, failed;

        private InferenceSession(CausalLanguageModel model, int batchSize, InferenceOptions options) {
            this.model = model;
            model.ensureOpen();
            structureVersion = model.structureVersion();
            if (batchSize <= 0) {
                throw new IllegalArgumentException("Session batch size must be positive");
            }
            this.batchSize = batchSize;
            this.options = java.util.Objects.requireNonNull(options);
            requireInference();
            var config = model.definition.block.attention();
            Shape shape = Shape.of(batchSize, config.kvHeads(), model.definition.contextLength, config.features() / config.heads());
            ModelBuild.parameter(model.context, model.definition.name + ".cache", shape, false);
            caches = new CachedAttention[model.blocks.size()];
            parameters = model.namedParameters().values().toArray(Parameter[]::new);
            versions = new long[parameters.length];
            refreshVersions();
            if (options.cachePrecision() == InferenceOptions.CachePrecision.FP16_PAGED) {
                if (batchSize != 1) {
                    throw new UnsupportedOperationException("Paged FP16 sessions currently require batchSize=1");
                }
                if (options.recordDecode() && !model.context.supportsCommandRecording()) {
                    throw new UnsupportedOperationException("Provider cannot record decoding");
                }
                var dimensions = new PagedAttentionState.Config(caches.length, config.heads(), config.kvHeads(),
                        config.features() / config.heads(), model.definition.contextLength, options.pageSize());
                paged = model.context.pagedAttention(dimensions);
                fixed = null;
                for (int i = 0; i < caches.length; i++) {
                    caches[i] = paged.layer(i);
                }
                return;
            }
            paged = null;
            fixed = new KvCache[caches.length];
            try {
                for (int i = 0; i < caches.length; i++) {
                    fixed[i] = new KvCache(model.context, batchSize, config.kvHeads(), model.definition.contextLength, config.features() / config.heads());
                    caches[i] = fixed[i];
                }
            } catch (RuntimeException | Error error) {
                for (KvCache cache : fixed) {
                    if (cache != null) {
                        cache.close();
                    }
                }
                throw error;
            }
        }

        public long length() {
            ensureOpen();
            return length;
        }

        public long capacity() {
            ensureOpen();
            return model.definition.contextLength;
        }

        public InferenceOptions options() {
            ensureOpen();
            return options;
        }

        public ReplayStats replayStats() {
            ensureOpen();
            return new ReplayStats(recordings, runs, recording == null ? 0 : recording.dispatches());
        }

        public Tensor prefill(Tensor tokens) {
            return prefill(tokens, null);
        }

        public Tensor prefill(Tensor tokens, Tensor allowed) {
            ensureOpen();
            if (length != 0) {
                throw new IllegalStateException("Reset the session before prefill");
            }
            return append(tokens, allowed);
        }

        public Tensor decode(Tensor tokens) {
            return decode(tokens, null);
        }

        public Tensor decode(Tensor tokens, Tensor allowed) {
            ensureOpen();
            if (length == 0) {
                throw new IllegalStateException("Prefill the session before decode");
            }
            return append(tokens, allowed);
        }

        private Tensor append(Tensor tokens, Tensor allowed) {
            ensureOpen();
            requireInference();
            model.validateTokens(tokens);
            if (tokens.shape().dimension(0) != batchSize) {
                throw new IllegalArgumentException("Session batch size mismatch");
            }
            long next = Math.addExact(length, tokens.shape().dimension(1));
            if (next > capacity()) {
                throw new IllegalArgumentException("Session context capacity exceeded");
            }
            model.validateMask(allowed, batchSize, tokens.shape().dimension(1), next);
            if (paged != null && allowed != null) {
                throw new UnsupportedOperationException("Paged sessions currently support causal attention without an additional mask");
            }
            if (options.recordDecode() && length > 0 && tokens.shape().dimension(1) != 1) {
                throw new IllegalArgumentException("Recorded decode requires exactly one token; prefill accepts multiple tokens");
            }
            for (int i = 0; i < parameters.length; i++) {
                if (parameters[i].mutationVersion() != versions[i]) {
                    throw new IllegalStateException("Model weights changed; reset the session before continuing");
                }
            }
            try {
                if (paged != null) {
                    if (next > paged.reservedTokens()) {
                        closeRecording();
                    }
                    paged.prepare(Math.toIntExact(next));
                    if (recording != null && paged.poolGeneration() != recordingGeneration) {
                        closeRecording();   // the pools were replaced (grown): the recording binds the old ones
                    }
                }
                Tensor result;
                if (options.recordDecode() && length > 0) {
                    if (tokenInput == null) {
                        tokenInput = model.context.empty(DType.INT32, Shape.of(1, 1));
                    }
                    model.context.assign(tokenInput, tokens);
                    model.context.synchronize();
                    if (recording == null) {
                        recording = model.context.record(() -> model.compute(tokenInput, null, caches));
                        recordingTokens = paged.reservedTokens();
                        recordingGeneration = paged.poolGeneration();
                        recordings++;
                    }
                    if (recordingTokens != paged.reservedTokens()) {
                        throw new IllegalStateException("Recording page domain changed");
                    }
                    if (recordingGeneration != paged.poolGeneration()) {
                        throw new IllegalStateException("Recording bound to replaced KV pools");
                    }
                    recording.run(Math.toIntExact(length));
                    runs++;
                    try (Tensor logits = recording.output()) {
                        result = Ops.copy(logits);
                    }
                } else {
                    result = model.compute(tokens, allowed, caches);
                }
                if (paged != null) {
                    try {
                        model.context.synchronize();
                        paged.commit(Math.toIntExact(next));
                    } catch (RuntimeException | Error error) {
                        result.close();
                        throw error;
                    }
                }
                length = next;
                return result;
            } catch (RuntimeException | Error error) {
                failed = true;
                throw error;
            }
        }

        public void reset() {
            ensureOpen();
            requireInference();
            closeRecording();
            if (paged != null) {
                paged.reset();
            } else {
                for (KvCache cache : fixed) {
                    cache.reset();
                }
            }
            length = 0;
            refreshVersions();
        }

        private void refreshVersions() {
            for (int i = 0; i < parameters.length; i++) {
                versions[i] = parameters[i].mutationVersion();
            }
        }

        private void requireInference() {
            if (model.isTraining() || model.context.activeTape() != null) {
                throw new IllegalStateException("Inference sessions require model.training(false) and no active gradient tape");
            }
        }

        private void ensureOpen() {
            model.ensureOpen();
            if (structureVersion != model.structureVersion()) {
                throw new IllegalStateException("Model structure changed; create a new inference session");
            }
            if (closed || failed) {
                throw new IllegalStateException(failed ? "Inference session failed; close it and create another" : "Inference session is closed");
            }
        }

        @Override
        public void close() {
            model.context.checkThread();
            if (!closed) {
                closed = true;
                try {
                    closeRecording();
                } finally {
                    if (tokenInput != null) {
                        tokenInput.close();
                    }
                    if (paged != null) {
                        paged.close();
                    } else {
                        for (KvCache cache : fixed) {
                            cache.close();
                        }
                    }
                }
            }
        }

        private void closeRecording() {
            if (recording != null) {
                try {
                    recording.close();
                } finally {
                    recording = null;
                }
            }
        }

        public record ReplayStats(int recordings, int runs, int dispatches) {
        }
    }
}

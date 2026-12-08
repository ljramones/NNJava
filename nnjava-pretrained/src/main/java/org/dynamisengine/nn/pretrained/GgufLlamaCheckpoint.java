package org.dynamisengine.nn.pretrained;

import org.dynamisengine.nn.backend.QuantizedWeightState;
import org.dynamisengine.nn.formats.*;
import org.dynamisengine.nn.io.WeightLoader;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.runtime.QuantizedWeights;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.transformer.CausalLanguageModel;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Local Llama GGUF v3, including Llama 3.1 rotary frequency factors. Q4_0, Q4_K and Q6_K matrices stay quantized as
 * frozen weights (on providers that support them); F32/F16 matrices and norms expand to FP32.
 */
public final class GgufLlamaCheckpoint {
    private final Path path;
    private final LlamaConfig configuration;

    private GgufLlamaCheckpoint(Path path, LlamaConfig configuration) {
        this.path = path;
        this.configuration = configuration;
    }

    /** Llama 3.1 per-pair rotary frequency divisors, stored as one F32 vector. */
    static final String ROPE_FREQUENCIES = "rope_freqs.weight";

    public static GgufLlamaCheckpoint open(Path path) throws IOException {
        try (var file = Gguf.open(path)) {
            var config = configuration(file);
            plan(file, config);
            return new GgufLlamaCheckpoint(path.toAbsolutePath().normalize(), config);
        } catch (IllegalArgumentException | ArithmeticException failure) {
            throw new IOException("Invalid Llama GGUF: " + path, failure);
        }
    }

    private static QuantizedWeightState.Spec spec(TensorDescriptor tensor) {
        return new QuantizedWeightState.Spec(WeightStoragePlan.quantized(tensor.type()),
                Math.toIntExact(tensor.shape().getFirst()), Math.toIntExact(tensor.shape().getLast()));
    }

    private static Map<String, String> plan(TensorFile file, LlamaConfig config) throws IOException {
        boolean factors = !config.rotaryFrequencyFactors().isEmpty();
        long count = 9L * config.blockCount() + (config.tiedEmbeddings() ? 2 : 3) + (factors ? 1 : 0);
        if (file.tensors().size() != count) { throw new IOException("Llama GGUF tensor count differs from configuration"); }
        var mappings = new LinkedHashMap<String, String>();
        mappings.put("token_embd.weight", "embedding.weight");
        mappings.put("output_norm.weight", "finalNorm.weight");
        if (!config.tiedEmbeddings()) {
            mappings.put("output.weight", "output.weight");
        }
        for (int i = 0; i < config.blockCount(); i++) {
            String source = "blk." + i + ".", target = "block" + i + ".";
            mappings.put(source + "attn_norm.weight", target + "attentionNorm.weight");
            mappings.put(source + "ffn_norm.weight", target + "feedForwardNorm.weight");
            for (String[] pair : new String[][]{{"q", "query"}, {"k", "key"}, {"v", "value"}, {"output", "output"}}) {
                mappings.put(source + "attn_" + pair[0] + ".weight", target + "attention." + pair[1] + ".weight");
            }
            for (String name : List.of("gate", "up", "down")) {
                mappings.put(source + "ffn_" + name + ".weight", target + "feedForward." + name + ".weight");
            }
        }
        var modelTensors = new java.util.HashSet<>(file.tensors().keySet());
        if (factors) {
            modelTensors.remove(ROPE_FREQUENCIES);
        }
        if (!mappings.keySet().equals(modelTensors)) {
            throw new IOException("Missing or unexpected Llama GGUF tensors; expected " + mappings.keySet());
        }
        var matrices = config.definition().matrixShapes();
        for (var entry : mappings.entrySet()) {
            var tensor = file.tensors().get(entry.getKey());
            Shape matrix = matrices.get(entry.getValue());
            Shape expected = matrix == null ? Shape.of(config.modelWidth()) : matrix;
            if (!expected.equals(Shape.of(tensor.dimensions())) || tensor.elements() > Integer.MAX_VALUE) {
                throw new IOException("Llama GGUF shape or per-tensor budget mismatch: " + tensor.name());
            }
            if (tensor.type() != TensorType.F32 && tensor.type() != TensorType.F16 && !(matrix != null && WeightStoragePlan.quantized(tensor.type()) != null)) {
                throw new IOException("Unsupported Llama GGUF type " + tensor.type() + " for " + tensor.name() + "; supported: Q4_0, Q4_K and Q6_K matrices, F32/F16 matrices and norms");
            }
        }
        return mappings;
    }

    private static LlamaConfig configuration(TensorFile file) throws IOException {
        var m = file.metadata();
        if (!"llama".equals(m.get("general.architecture"))) {
            throw new IOException("Expected GGUF general.architecture=llama");
        }
        int width = integer(m, "llama.embedding_length"), heads = integer(m, "llama.attention.head_count");
        if (heads <= 0 || width % heads != 0) {
            throw new IOException("Invalid Llama GGUF head dimensions");
        }
        int dim = width / heads;
        for (String key : List.of("llama.rope.dimension_count", "llama.attention.key_length", "llama.attention.value_length")) {
            if (integer(m, key, dim) != dim) {
                throw new IOException("Unsupported Llama GGUF dimension: " + key);
            }
        }
        if (!"none".equals(m.getOrDefault("llama.rope.scaling.type", "none"))
                || number(m, "llama.rope.scaling.factor", 1) != 1
                || integer(m, "llama.attention.sliding_window", 0) != 0
                || !Boolean.TRUE.equals(m.getOrDefault("llama.attention.causal", true))) {
            throw new IOException("Unsupported GGUF rotary scaling, sliding window or noncausal attention");
        }
        var embedding = file.tensors().get("token_embd.weight");
        if (embedding == null || embedding.shape().size() != 2) {
            throw new IOException("Missing Llama embedding matrix");
        }
        int vocabulary = Math.toIntExact(embedding.shape().getFirst());
        if (integer(m, "llama.vocab_size", vocabulary) != vocabulary
                || m.get("tokenizer.ggml.tokens") instanceof List<?> tokens && tokens.size() != vocabulary) {
            throw new IOException("GGUF vocabulary metadata differs from embedding rows");
        }
        var factors = rotaryFrequencyFactors(file, dim);
        Integer bos = m.containsKey("tokenizer.ggml.bos_token_id") ? integer(m, "tokenizer.ggml.bos_token_id") : null;
        var eos = m.containsKey("tokenizer.ggml.eos_token_id") ? List.of(integer(m, "tokenizer.ggml.eos_token_id")) : List.<Integer>of();
        try {
            return new LlamaConfig(vocabulary, width, integer(m, "llama.block_count"), integer(m, "llama.context_length"),
                    heads, integer(m, "llama.attention.head_count_kv", heads), integer(m, "llama.feed_forward_length"),
                    (float) number(m, "llama.attention.layer_norm_rms_epsilon", 1e-5), number(m, "llama.rope.freq_base", 10_000),
                    !file.tensors().containsKey("output.weight"), bos, eos, factors);
        } catch (IllegalArgumentException | ArithmeticException failure) {
            throw new IOException("Invalid Llama GGUF configuration", failure);
        }
    }

    private static List<Float> rotaryFrequencyFactors(TensorFile file, int headDimension) throws IOException {
        var tensor = file.tensors().get(ROPE_FREQUENCIES);
        if (tensor == null) {
            return List.of();
        }
        if (tensor.type() != TensorType.F32 || !tensor.shape().equals(List.of((long) headDimension / 2))) {
            throw new IOException("Llama GGUF rope_freqs.weight must be F32 with one factor per rotary pair");
        }
        var data = file.data(ROPE_FREQUENCIES);
        var factors = new java.util.ArrayList<Float>(headDimension / 2);
        for (int i = 0; i < headDimension / 2; i++) {
            float value = data.getAtIndex(java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(java.nio.ByteOrder.LITTLE_ENDIAN), i);
            if (!(value > 0) || !Float.isFinite(value)) {
                throw new IOException("Llama GGUF rope_freqs.weight holds an invalid factor");
            }
            factors.add(value);
        }
        return List.copyOf(factors);
    }

    private static int integer(Map<String, Object> metadata, String key) throws IOException {
        return Math.toIntExact(JsonDocuments.integer(metadata.get(key), key));
    }

    private static int integer(Map<String, Object> metadata, String key, int fallback) throws IOException {
        return metadata.containsKey(key) ? integer(metadata, key) : fallback;
    }

    private static double number(Map<String, Object> metadata, String key, double fallback) throws IOException {
        if (!metadata.containsKey(key)) {
            return fallback;
        }
        if (!(metadata.get(key) instanceof Number value) || !Double.isFinite(value.doubleValue())) {
            throw new IOException("Expected finite GGUF number: " + key);
        }
        return value.doubleValue();
    }

    public Path path() {
        return path;
    }

    public LlamaConfig configuration() {
        return configuration;
    }

    /**
     * The checkpoint's {@code tokenizer.*} metadata (vocabulary, merges, token types, special token IDs), as read
     * from the file. Lists and strings are immutable.
     */
    public Map<String, Object> tokenizerMetadata() throws IOException {
        try (var file = Gguf.open(path)) {
            var result = new LinkedHashMap<String, Object>();
            for (var entry : file.metadata().entrySet()) {
                if (entry.getKey().startsWith("tokenizer.")) {
                    result.put(entry.getKey(), entry.getValue() instanceof List<?> list ? List.copyOf(list) : entry.getValue());
                }
            }
            return java.util.Collections.unmodifiableMap(result);
        }
    }

    /**
     * Owns returned model and its retained weights; source mapping closes before return. No tokenizer inference.
     */
    public CausalLanguageModel load(ExecutionContext context, int capacity) throws IOException {
        return load(context, capacity, WeightLoadLimits.defaults());
    }

    public WeightStoragePlan storagePlan() throws IOException {
        try (var file = Gguf.open(path)) {
            if (!configuration.equals(configuration(file))) {
                throw new IOException("GGUF configuration changed after open");
            }
            return storagePlan(file, plan(file, configuration));
        }
    }

    private WeightStoragePlan storagePlan(TensorFile file, Map<String, String> mappings) {
        var definition = configuration.definition();
        Set<String> ignored = file.tensors().containsKey(ROPE_FREQUENCIES) ? Set.of(ROPE_FREQUENCIES) : Set.of();
        return WeightStoragePlan.create(file, mappings, definition.parameterShapes(), ignored, definition.matrixShapes().keySet());
    }

    public CausalLanguageModel load(ExecutionContext context, int capacity, WeightLoadLimits limits) throws IOException {
        return load(context, capacity, limits, false);
    }

    /**
     * As {@link #load(ExecutionContext, int, WeightLoadLimits)}; with {@code retainEncodedBlocks}, each quantized matrix
     * also keeps a host copy of its GGML blocks ({@code QuantizedWeights.encodedBlocks()}), in this model's row order:
     * query and key rows in the split-half rotary layout. Costs host memory equal to the quantized payload.
     */
    public CausalLanguageModel load(ExecutionContext context, int capacity, WeightLoadLimits limits, boolean retainEncodedBlocks)
            throws IOException {
        var definition = configuration.definition(capacity);
        try (var file = Gguf.open(path)) {
            if (!configuration.equals(configuration(file))) {
                throw new IOException("GGUF configuration changed after open");
            }
            var mappings = plan(file, configuration);
            // Complete structural, source-size, and provider capability validation precedes device allocation.
            definition.validate(context, org.dynamisengine.nn.nn.ParameterInitialization.ZEROS);
            storagePlan(file, mappings).validate(context, limits);
            try (var imported = new ImportedWeights(new LinkedHashMap<>())) {
                var weights = imported.values;
                var loader = WeightLoader.builder().expandFloatingPointToFp32(true).maxTensorBytes(Math.max(1, limits.maxTensorBytes()));
                if (file.tensors().containsKey(ROPE_FREQUENCIES)) {
                    loader.ignoreSource(ROPE_FREQUENCIES); // configuration, not a weight
                }
                for (var entry : mappings.entrySet()) {
                    var tensor = file.tensors().get(entry.getKey());
                    if (WeightStoragePlan.quantized(tensor.type()) != null) {
                        weights.put(entry.getValue(), context.quantizedWeights(spec(tensor), ordered(file, tensor), retainEncodedBlocks));
                        loader.ignoreSource(tensor.name());
                    } else {
                        loader.map(tensor.name(), entry.getValue());
                    }
                }
                var model = definition.buildInference(context, weights);
                try {
                    loader.build().load(new TensorFile() {
                        public Map<String, Object> metadata() {
                            return file.metadata();
                        }

                        public Map<String, TensorDescriptor> tensors() {
                            return file.tensors();
                        }

                        public MemorySegment data(String name) {
                            return ordered(file, file.tensors().get(name));
                        }

                        public void close() {
                        } // borrowed mapping
                    }, model);
                    return model;
                } catch (RuntimeException | Error failure) {
                    try {
                        model.close();
                    } catch (RuntimeException | Error cleanup) {
                        if (failure != cleanup) {
                            failure.addSuppressed(cleanup);
                        }
                    }
                    throw failure;
                }
            }
        }
    }

    /**
     * GGUF Llama Q/K rows are interleaved; NNJava/HF split the two rotary halves. Copy complete rows, never requantize.
     */
    private MemorySegment ordered(TensorFile file, TensorDescriptor tensor) {
        var bytes = file.data(tensor.name());
        boolean query = tensor.name().endsWith(".attn_q.weight"), key = tensor.name().endsWith(".attn_k.weight");
        if (!query && !key) {
            return bytes;
        }
        int heads = query ? configuration.queryHeads() : configuration.keyValueHeads();
        int headDim = configuration.modelWidth() / configuration.queryHeads(), half = headDim / 2;
        long rowBytes = tensor.byteSize() / tensor.shape().getFirst();
        var output = MemorySegment.ofArray(new byte[Math.toIntExact(bytes.byteSize())]);
        for (int head = 0; head < heads; head++) {
            for (int part = 0; part < 2; part++) {
                for (int i = 0; i < half; i++) {
                    long source = (long) (head * headDim + 2 * i + part) * rowBytes;
                    long target = (long) (head * headDim + part * half + i) * rowBytes;
                    MemorySegment.copy(bytes, source, output, target, rowBytes);
                }
            }
        }
        return output;
    }

    private record ImportedWeights(Map<String, QuantizedWeights> values) implements AutoCloseable {
        @Override
        public void close() {
            RuntimeException failure = null;
            for (var weight : values.values()) {
                try {
                    weight.close();
                } catch (RuntimeException error) {
                    if (failure == null) {
                        failure = error;
                    } else if (failure != error) {
                        failure.addSuppressed(error);
                    }
                }
            }
            if (failure != null) {
                throw failure;
            }
        }
    }
}

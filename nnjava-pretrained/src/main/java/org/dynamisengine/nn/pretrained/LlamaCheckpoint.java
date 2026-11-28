package org.dynamisengine.nn.pretrained;

import org.dynamisengine.nn.formats.Safetensors;
import org.dynamisengine.nn.formats.TensorFile;
import org.dynamisengine.nn.io.WeightLoader;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.transformer.CausalLanguageModel;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Local standard Llama safetensors checkpoint; no downloads, remote code or tokenizer assumptions.
 */
public final class LlamaCheckpoint {
    private final Path directory;
    private final LlamaConfig configuration;

    private LlamaCheckpoint(Path directory, LlamaConfig configuration) {
        this.directory = directory;
        this.configuration = configuration;
    }

    public static LlamaCheckpoint open(Path directory) throws IOException {
        return new LlamaCheckpoint(directory.toAbsolutePath().normalize(), LlamaConfig.read(directory.resolve("config.json")));
    }

    /**
     * Explicit HF names, with no transpose: both layouts are [out,in]. Extra source tensors are rejected.
     */
    public static WeightLoader weightLoader(LlamaConfig config, TensorFile file) {
        return weightLoader(config, file, WeightLoadLimits.defaults());
    }

    private static WeightLoader weightLoader(LlamaConfig config, TensorFile file, WeightLoadLimits limits) {
        long count = 9L * config.blockCount() + (config.tiedEmbeddings() ? 2 : 3)
                + (config.tiedEmbeddings() && file.tensors().containsKey("lm_head.weight") ? 1 : 0);
        if (file.tensors().size() != count) { throw new IllegalArgumentException("Llama checkpoint tensor count differs from configuration"); }
        var builder = WeightLoader.builder().expandFloatingPointToFp32(true).maxTensorBytes(Math.max(1, limits.maxTensorBytes()));
        mappings(config).forEach(builder::map);
        if (config.tiedEmbeddings() && file.tensors().containsKey("lm_head.weight")) {
            var embedding = file.tensors().get("model.embed_tokens.weight");
            var head = file.tensors().get("lm_head.weight");
            if (embedding == null || head.type() != embedding.type() || !head.shape().equals(embedding.shape())
                    || file.data("lm_head.weight").mismatch(file.data("model.embed_tokens.weight")) != -1) {
                throw new IllegalArgumentException("Tied checkpoint head differs from embedding storage");
            }
            builder.ignoreSource("lm_head.weight");
        }
        return builder.build();
    }

    private static java.util.Map<String, String> mappings(LlamaConfig config) {
        var mappings = new java.util.LinkedHashMap<String, String>();
        mappings.put("model.embed_tokens.weight", "embedding.weight");
        mappings.put("model.norm.weight", "finalNorm.weight");
        for (int i = 0; i < config.blockCount(); i++) {
            String source = "model.layers." + i + ".", target = "block" + i + ".";
            mappings.put(source + "input_layernorm.weight", target + "attentionNorm.weight");
            mappings.put(source + "post_attention_layernorm.weight", target + "feedForwardNorm.weight");
            for (String[] pair : new String[][]{{"q_proj", "query"}, {"k_proj", "key"}, {"v_proj", "value"}, {"o_proj", "output"}}) {
                mappings.put(source + "self_attn." + pair[0] + ".weight", target + "attention." + pair[1] + ".weight");
            }
            for (String projection : new String[]{"gate", "up", "down"}) {
                mappings.put(source + "mlp." + projection + "_proj.weight", target + "feedForward." + projection + ".weight");
            }
        }
        if (!config.tiedEmbeddings()) {
            mappings.put("lm_head.weight", "output.weight");
        }
        return mappings;
    }

    public LlamaConfig configuration() {
        return configuration;
    }

    public Path directory() {
        return directory;
    }

    /**
     * Returns an owned model in its default training mode. The caller explicitly selects evaluation mode.
     */
    public CausalLanguageModel load(ExecutionContext context, int contextCapacity) throws IOException {
        return load(context, contextCapacity, WeightLoadLimits.defaults());
    }

    public CausalLanguageModel load(ExecutionContext context, int contextCapacity, WeightLoadLimits limits) throws IOException {
        var definition = configuration.definition(contextCapacity);
        context.ensureOpen();
        if (context.activeTape() != null) { throw new IllegalStateException("Load weights outside a gradient tape"); }
        try (var file = openWeights()) {
            var loader = weightLoader(configuration, file, limits);
            storagePlan(file).validate(context, limits);
            return loader.build(file, definition, context);
        }
    }

    /**
     * Metadata-only plan; the mapping is closed before return.
     */
    public WeightStoragePlan storagePlan() throws IOException {
        try (var file = openWeights()) {
            weightLoader(configuration, file);
            return storagePlan(file);
        }
    }

    private WeightStoragePlan storagePlan(TensorFile file) {
        var ignored = configuration.tiedEmbeddings() && file.tensors().containsKey("lm_head.weight") ? java.util.Set.of("lm_head.weight") : java.util.Set.<String>of();
        return WeightStoragePlan.create(file, mappings(configuration), configuration.definition().parameterShapes(), ignored, java.util.Set.of());
    }

    public TensorFile openWeights() throws IOException {
        Path single = directory.resolve("model.safetensors"), index = directory.resolve("model.safetensors.index.json");
        if (Files.exists(single) == Files.exists(index)) {
            throw new IOException("Expected exactly one model.safetensors or model.safetensors.index.json");
        }
        return Files.exists(single) ? Safetensors.open(single) : Safetensors.openIndex(index);
    }
}

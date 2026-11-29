package org.dynamisengine.nn.examples;

import org.dynamisengine.nn.backend.BackendProvider;
import org.dynamisengine.nn.generation.GenerationSession;
import org.dynamisengine.nn.inference.InferenceLimits;
import org.dynamisengine.nn.inference.TextModel;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.runtime.TensorAllocationLimit;
import org.dynamisengine.nn.tokenizers.TokenizerAssets;

import java.nio.file.Path;
import java.util.ServiceLoader;

/**
 * Offline standard Llama plus a compatible GPT-2/ByteLevel tokenizer.json; no training or downloads.
 */
public final class TextInferenceExample {
    private TextInferenceExample() {
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 4 || args.length > 5) {
            throw new IllegalArgumentException("Usage: text-inference safetensors|gguf CHECKPOINT TOKENIZER.json PROMPT [PROVIDER_ID]");
        }
        String provider = args.length == 5 ? args[4] : "vectrix";
        String device = provider.equals("vectrix") ? "cpu" : ServiceLoader.load(BackendProvider.class).stream()
                .map(ServiceLoader.Provider::get).filter(p -> p.id().equals(provider)).flatMap(p -> p.devices().stream()).findFirst().orElseThrow().id();
        var builder = TextModel.builder().tokenizer(Path.of(args[2]), TokenizerAssets.Options.gpt2()).contextLength(1024)
                .limits(InferenceLimits.builder().maxWeightBytes(2L * 1024 * 1024 * 1024).maxKvCacheBytes(512L * 1024 * 1024)
                        .maxLogitsBytes(128L * 1024 * 1024).maxPromptTokens(960).maxNewTokens(64).build());
        switch (args[0]) {
            case "safetensors" -> builder.safetensors(Path.of(args[1]));
            case "gguf" -> builder.gguf(Path.of(args[1]));
            default -> throw new IllegalArgumentException("Choose safetensors or gguf");
        }
        try (var context = ExecutionContext.open(provider, device, new TensorAllocationLimit(128L * 1024 * 1024)); var model = builder.build(context)) {
            var generation = model.generation().maxNewTokens(64).sampling(s -> s.temperature(0));
            if (provider.equals("vectrix")) {
                generation.hostSampling();
            } else {
                generation.providerSampling();
            }
            try (var session = generation.build()) {
                System.out.println("Known weight/cache/output payload: " + session.memoryPlan(args[3]).knownPayloadBytes() + " bytes");
                var result = session.generate(args[3], chunk -> {
                    System.out.print(chunk.text());
                    return GenerationSession.Decision.CONTINUE;
                });
                System.out.println();
                System.out.println("Stopped: " + result.reason() + "; generated tokens: " + result.tokens().size());
            }
        }
    }
}

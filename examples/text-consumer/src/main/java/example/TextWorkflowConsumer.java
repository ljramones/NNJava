package example;

import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;
import java.util.concurrent.Executors;

import org.dynamisengine.nn.backend.BackendProvider;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.generation.GenerationSession;
import org.dynamisengine.nn.inference.*;
import org.dynamisengine.nn.pretrained.*;
import org.dynamisengine.nn.runtime.*;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tokenizers.*;
import org.dynamisengine.nn.transformer.*;
import org.dynamisengine.nn.nn.ParameterInitialization;

/**
 * Packaged optional text workflow, with CPU/GPU sampling explicitly selected and no training/data modules.
 */
public final class TextWorkflowConsumer {
    public static void main(String[] args) throws Exception {
        if (ModuleLayer.boot().findModule("org.dynamisengine.nn.training").isPresent() || ModuleLayer.boot().findModule("org.dynamisengine.nn.data").isPresent()) {
            throw new AssertionError("Text workflow should not resolve training/data modules");
        }
        if (args.length == 1 && args[0].equals("--self-test")) {
            selfTest();
            return;
        }
        if (args.length != 6) {
            throw new IllegalArgumentException("Usage: TextWorkflowConsumer safetensors|gguf CHECKPOINT TOKENIZER.json REFERENCE.json REPORT.json PROVIDER");
        }
        String format = args[0], provider = args[5];
        boolean deviceSampling = !provider.equals("vectrix");
        if (!provider.equals("vectrix") && ModuleLayer.boot().findModule("org.dynamisengine.nn.backend.vectrix").isPresent()) {
            throw new AssertionError("GPU text acceptance must omit the CPU provider");
        }
        Path checkpoint = Path.of(args[1]), tokenizerPath = Path.of(args[2]), referencePath = Path.of(args[3]), reportPath = Path.of(args[4]);
        var reference = JsonDocuments.read(referencePath);
        List<?> prompt, expected;
        String text = "The capital of France is";
        if (format.equals("gguf")) {
            if (!sha256(checkpoint).equals(reference.get("gguf_sha256"))) {
                throw new IllegalArgumentException("GGUF hash mismatch");
            }
            prompt = (List<?>) reference.get("prompt");
            expected = (List<?>) reference.get("generated_ids");
        } else if (format.equals("safetensors")) {
            var files = (Map<?, ?>) reference.get("files");
            for (String name : List.of("model.safetensors", "config.json")) {
                if (!sha256(checkpoint.resolve(name)).equals(files.get(name))) {
                    throw new IllegalArgumentException("Checkpoint hash mismatch: " + name);
                }
            }
            var test = (Map<?, ?>) ((List<?>) reference.get("cases")).getFirst();
            text = (String) test.get("text");
            prompt = (List<?>) test.get("ids");
            expected = (List<?>) test.get("generated_ids");
        } else {
            throw new IllegalArgumentException("Choose safetensors or gguf");
        }
        int[] expectedIds = ids(expected), promptIds = ids(prompt);
        var source = format.equals("gguf") ? (Map<?, ?>) reference.get("source") : reference;
        var expectedFiles = (Map<?, ?>) source.get("files");
        String tokenizerHash = (String) expectedFiles.get("tokenizer.json");
        if (!sha256(tokenizerPath).equals(tokenizerHash)) {
            throw new IllegalArgumentException("Reference tokenizer hash mismatch");
        }
        String device = provider.equals("vectrix") ? "cpu" : ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get)
                .filter(p -> p.id().equals(provider)).flatMap(p -> p.devices().stream()).filter(d -> d.id().startsWith("METAL:")).findFirst().orElseThrow().id();
        var builder = TextModel.builder().tokenizer(tokenizerPath, TokenizerAssets.Options.gpt2()).tokenizerSha256(tokenizerHash)
                .contextLength(promptIds.length + expectedIds.length);
        if (format.equals("gguf")) {
            builder.gguf(checkpoint);
        } else {
            builder.safetensors(checkpoint);
        }
        var policies = provider.equals("dynamis-gpu-throughput") ? List.of(InferenceOptions.defaults(), InferenceOptions.pagedFp16(), InferenceOptions.pagedFp16().withRecordedDecode())
                : List.of(InferenceOptions.defaults());
        var results = new ArrayList<String>();
        var memory = new ArrayList<InferenceMemoryPlan>();
        try (var context = ExecutionContext.open(provider, device, new TensorAllocationLimit(128L * 1024 * 1024))) {
            var storage = format.equals("gguf") ? GgufLlamaCheckpoint.open(checkpoint).storagePlan() : LlamaCheckpoint.open(checkpoint).storagePlan();
            var definition = format.equals("gguf") ? GgufLlamaCheckpoint.open(checkpoint).configuration().definition(promptIds.length + expectedIds.length)
                    : LlamaCheckpoint.open(checkpoint).configuration().definition(promptIds.length + expectedIds.length);
            var summary = storage.summarize(context);
            try {
                builder.limits(InferenceLimits.builder().maxWeightBytes(summary.weightBytes() - 1).build()).build(context);
                throw new AssertionError("Under-budget model load succeeded");
            } catch (MemoryLimitException expectedFailure) {
                if (context.liveAllocations() != 0) {
                    throw new AssertionError("Preflight load allocated tensors");
                }
            }
            long cacheBudget = 0, logitsBudget = 0;
            for (var policy : policies) {
                var plan = InferenceMemoryPlan.forDefinition(definition, summary.weightBytes(), context, policy, promptIds.length, expectedIds.length);
                cacheBudget = Math.max(cacheBudget, plan.kvCacheBytes());
                logitsBudget = Math.max(logitsBudget, Math.max(plan.prefillLogitsBytes(), plan.decodeLogitsBytes()));
            }
            builder.limits(InferenceLimits.builder().maxWeightBytes(summary.weightBytes()).maxKvCacheBytes(cacheBudget).maxLogitsBytes(logitsBudget)
                    .maxImportTensorBytes(summary.largestImportedTensorBytes()).maxContextTokens(definition.contextLength())
                    .maxPromptTokens(promptIds.length).maxNewTokens(expectedIds.length).build());
            try (var model = builder.build(context)) {
                if (model.model().weightStorageBytes() != summary.weightBytes()) {
                    throw new AssertionError("Planned and actual weight payload differ");
                }
                var rejected = model.generation().maxNewTokens(1).sampling(s -> s.temperature(0)).limits(InferenceLimits.builder().maxKvCacheBytes(0).build());
                if (deviceSampling) {
                    rejected.providerSampling();
                } else {
                    rejected.hostSampling();
                }
                try {
                    rejected.build();
                    throw new AssertionError("Under-budget cache succeeded");
                } catch (MemoryLimitException expectedFailure) {
                }

                equal(promptIds, model.tokenizer().encode(text));
                int baseline = context.liveAllocations();
                for (var policy : policies) {
                    var generation = model.generation().inferenceOptions(policy).maxNewTokens(expectedIds.length).sampling(s -> s.temperature(0));
                    if (deviceSampling) {
                        generation.providerSampling();
                    } else {
                        generation.hostSampling();
                    }
                    try (var session = generation.build(); var executor = Executors.newSingleThreadExecutor()) {
                        var plan = session.memoryPlan(text);
                        memory.add(plan);
                        if (context.liveAllocations() != baseline) {
                            throw new AssertionError("Memory planning allocated tensors");
                        }
                        var streamed = new StringBuilder();
                        var output = session.generate(text, chunk -> {
                            streamed.append(chunk.text());
                            return GenerationSession.Decision.CONTINUE;
                        });
                        equal(expectedIds, output.tokenIds());
                        if (!output.text().equals(streamed.toString()) || !output.text().equals(model.tokenizer().decode(expectedIds))) {
                            throw new AssertionError("Text stream/result mismatch");
                        }
                        var stopped = session.generate(text, chunk -> chunk.index() == 0 ? GenerationSession.Decision.STOP : GenerationSession.Decision.CONTINUE);
                        if (stopped.tokens().size() != 1 || stopped.reason() != GenerationSession.StopReason.CALLBACK) {
                            throw new AssertionError("Callback stop failed");
                        }
                        var cancelled = session.generate(text, chunk -> {
                            if (!chunk.terminal()) {
                                try {
                                    executor.submit(session::cancel).get();
                                } catch (Exception error) {
                                    throw new AssertionError(error);
                                }
                            }
                            return GenerationSession.Decision.CONTINUE;
                        });
                        if (cancelled.tokens().size() != 1 || cancelled.reason() != GenerationSession.StopReason.CANCELLED) {
                            throw new AssertionError("Cross-thread cancellation failed");
                        }
                        session.cancel();
                        var before = session.generate(text);
                        if (!before.tokens().isEmpty() || before.reason() != GenerationSession.StopReason.CANCELLED) {
                            throw new AssertionError("Pre-request cancellation failed");
                        }
                        equal(expectedIds, session.generate(text).tokenIds());
                    }
                    var stop = model.generation().inferenceOptions(policy).maxNewTokens(expectedIds.length).sampling(s -> s.temperature(0)).stopTokenIds(expectedIds[0]);
                    if (deviceSampling) {
                        stop.providerSampling();
                    } else {
                        stop.hostSampling();
                    }
                    try (var session = stop.build()) {
                        var output = session.generate(text);
                        if (output.tokens().size() != 1 || output.reason() != GenerationSession.StopReason.STOP_TOKEN) {
                            throw new AssertionError("Stop token failed");
                        }
                    }
                    context.synchronize();
                    if (context.liveAllocations() != baseline) {
                        throw new AssertionError("Request leaked tensor allocations");
                    }
                    results.add(policy.toString());
                }
            }
            context.synchronize();
            if (context.liveAllocations() != 0) {
                throw new AssertionError("Owned model leaked allocations");
            }
        }
        try (var json = new com.fasterxml.jackson.core.JsonFactory().createGenerator(Files.newOutputStream(reportPath)).useDefaultPrettyPrinter()) {
            json.writeStartObject();
            json.writeBooleanField("passed", true);
            json.writeStringField("provider", provider);
            json.writeStringField("device", device);
            json.writeStringField("sampling", deviceSampling ? "provider" : "host");
            json.writeStringField("verified_at", java.time.Instant.now().toString());
            json.writeStringField("java", System.getProperty("java.version"));
            json.writeStringField("format", format);
            json.writeStringField("tokenizer_sha256", sha256(tokenizerPath));
            json.writeStringField("reference_sha256", sha256(referencePath));
            json.writeStringField("weights_sha256", sha256(format.equals("gguf") ? checkpoint : checkpoint.resolve("model.safetensors")));
            json.writeFieldName("expected_ids");
            json.writeArray(expectedIds, 0, expectedIds.length);
            json.writeArrayFieldStart("policies");
            for (String policy : results) {
                json.writeString(policy);
            }
            json.writeEndArray();
            json.writeBooleanField("preflight_weight_rejection", true);
            json.writeBooleanField("preflight_cache_rejection", true);
            json.writeNumberField("tensor_allocation_limit_bytes", 128L * 1024 * 1024);
            json.writeArrayFieldStart("memory_plans");
            for (var plan : memory) {
                json.writeStartObject();
                json.writeNumberField("weight_bytes", plan.weightBytes());
                json.writeNumberField("kv_cache_bytes", plan.kvCacheBytes());
                json.writeNumberField("prefill_logits_bytes", plan.prefillLogitsBytes());
                json.writeNumberField("decode_logits_bytes", plan.decodeLogitsBytes());
                json.writeNumberField("context_tokens", plan.contextTokens());
                json.writeNumberField("allocated_cache_tokens", plan.allocatedCacheTokens());
                json.writeNumberField("known_payload_bytes", plan.knownPayloadBytes());
                json.writeEndObject();
            }
            json.writeEndArray();
            json.writeBooleanField("stream_matches_result", true);
            json.writeBooleanField("callback_stop", true);
            json.writeBooleanField("stop_token", true);
            json.writeBooleanField("cross_thread_cancel", true);
            json.writeBooleanField("reuse_after_cancel", true);
            json.writeBooleanField("allocation_cleanup", true);
            json.writeObjectFieldStart("artifact_sha256");
            for (var module : ModuleLayer.boot().configuration().modules().stream().sorted(Comparator.comparing(java.lang.module.ResolvedModule::name)).toList()) {
                if (module.name().startsWith("org.dynamisengine.")) {
                    var location = module.reference().location();
                    if (location.isPresent() && location.get().getScheme().equals("file")) {
                        var artifact = Path.of(location.get());
                        if (Files.isRegularFile(artifact)) {
                            json.writeStringField(module.name(), sha256(artifact));
                        }
                    }
                }
            }
            json.writeEndObject();
            json.writeEndObject();
        }
        System.out.println("Text workflow JPMS consumer passed: " + format + ", " + provider + ", " + results.size() + " policies");
    }

    private static void selfTest() throws Exception {
        try (var context = ExecutionContext.cpu(); var tokenizer = BytePairTokenizer.builder().build();
             var model = CausalLanguageModel.builder().vocabularySize(256).modelWidth(8).blockCount(1).contextLength(8).attention(a -> a.queryHeads(2))
                     .build(context, ParameterInitialization.ZEROS)) {
            model.training(false);
            try (var text = TextModel.builder().model(model).tokenizer(tokenizer).build();
                 var generation = text.generation().hostSampling().sampling(s -> s.temperature(0)).maxNewTokens(1).build()) {
                equal(new int[]{0}, generation.generate("a").tokenIds());
            }
        }
        System.out.println("Optional text workflow JPMS consumer passed without training/data/GPU modules");
    }

    private static int[] ids(List<?> values) {
        return values.stream().mapToInt(v -> ((Number) v).intValue()).toArray();
    }

    private static void equal(int[] expected, int[] actual) {
        if (!Arrays.equals(expected, actual)) {
            throw new AssertionError("Token mismatch: " + Arrays.toString(actual));
        }
    }

    private static String sha256(Path path) throws Exception {
        var digest = MessageDigest.getInstance("SHA-256");
        try (var stream = Files.newInputStream(path)) {
            byte[] bytes = new byte[65536];
            int n;
            while ((n = stream.read(bytes)) != -1) {
                digest.update(bytes, 0, n);
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }
}

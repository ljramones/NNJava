package example;

import com.fasterxml.jackson.core.JsonFactory;
import com.fasterxml.jackson.core.JsonGenerator;

import java.nio.file.*;
import java.security.MessageDigest;
import java.time.Instant;
import java.util.*;

import org.dynamisengine.nn.backend.BackendProvider;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.generation.DeviceGenerationSession;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.ops.SamplingOptions;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.dynamisengine.nn.transformer.InferenceOptions;

/**
 * Independent packaged-module GGUF acceptance. Caller supplies local weights and reference; never downloads assets.
 */
public final class GgufConsumer {
    private static double maximumError;
    private static long checked;
    private static long violations;
    private static long strictFp32Violations;

    public static void main(String[] args) throws Exception {
        if (args.length < 2 || args.length > 3) {
            throw new IllegalArgumentException("Usage: GgufConsumer MODEL.gguf REFERENCE.json [REPORT.json]");
        }
        Path path = Path.of(args[0]), referencePath = Path.of(args[1]);
        var reference = JsonDocuments.read(referencePath);
        if (!sha256(path).equals(reference.get("gguf_sha256"))) {
            throw new IllegalArgumentException("GGUF/reference SHA-256 mismatch");
        }
        String device = ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get)
                .filter(p -> p.id().equals("dynamis-gpu-throughput")).flatMap(p -> p.devices().stream())
                .filter(d -> d.id().startsWith("METAL:")).findFirst().orElseThrow().id();
        var results = new ArrayList<Map<String, Object>>();
        var checkpoint = GgufLlamaCheckpoint.open(path);
        int[] tokens = ids(reference.get("input_ids")), prompt = ids(reference.get("prompt")), expected = ids(reference.get("generated_ids"));
        int capacity = Math.max(tokens.length, prompt.length + expected.length);
        long parameterElements;
        try (var context = ExecutionContext.open("dynamis-gpu-throughput", device)) {
            try (var model = checkpoint.load(context, capacity); var input = context.tensor(tokens, Shape.of(1, tokens.length));
                 var full = model.forward(input)) {
                parameterElements = model.namedParameters().values().stream().mapToLong(p -> {
                    try (var value = p.value()) {
                        return value.shape().elements();
                    }
                }).sum();
                float[] actual = full.toFloatArray();
                int vocabulary = checkpoint.configuration().vocabularySize();
                var rows = (List<?>) reference.get("logits");
                boolean halfActivations = model.hasFrozenWeights();
                maximumError = 0;
                checked = 0;
                violations = 0;
                strictFp32Violations = 0;
                for (int row = 0; row < rows.size(); row++) {
                    compare((List<?>) rows.get(row), actual, row * vocabulary, halfActivations);
                }
                results.add(Map.of("policy", "full-fp32-kv", "activation_precision", halfActivations ? "FP16" : "FP32",
                        "checked_values", checked, "maximum_absolute_error", maximumError, "gate_violations", violations, "strict_fp32_violations", strictFp32Violations));
                for (var options : List.of(InferenceOptions.defaults(), InferenceOptions.pagedFp16(), InferenceOptions.pagedFp16().withRecordedDecode())) {
                    maximumError = 0;
                    checked = 0;
                    violations = 0;
                    strictFp32Violations = 0;
                    try (var session = model.newSession(1, options); var prefix = context.tensor(prompt, Shape.of(1, prompt.length))) {
                        var logits = session.prefill(prefix);
                        try {
                            var generationRows = (List<?>) reference.get("generation_logits");
                            for (int step = 0; step < expected.length; step++) {
                                var layout = logits.shape();
                                try (var last = Ops.slice(logits, 1, layout.dimension(1) - 1, layout.dimension(1));
                                     var selected = Ops.sample(last, SamplingOptions.greedy(), step)) {
                                    compare((List<?>) generationRows.get(step), last.toFloatArray(), 0, halfActivations || options.cachePrecision() == InferenceOptions.CachePrecision.FP16_PAGED);
                                    if (selected.toIntArray()[0] != expected[step]) {
                                        throw new AssertionError("Greedy GGUF token mismatch at " + step);
                                    }
                                    var next = session.decode(selected);
                                    logits.close();
                                    logits = next;
                                }
                            }
                            int recordings = session.replayStats().recordings();
                            session.reset();
                            try (var reset = session.prefill(prefix)) {
                                compare((List<?>) generationRows.getFirst(), reset.toFloatArray(), (prompt.length - 1) * vocabulary,
                                        halfActivations || options.cachePrecision() == InferenceOptions.CachePrecision.FP16_PAGED);
                            }
                            results.add(Map.of("policy", options.cachePrecision().name() + (options.recordDecode() ? "-recorded" : ""),
                                    "checked_values", checked, "maximum_absolute_error", maximumError, "generated_ids", expected,
                                    "recordings", recordings, "gate_violations", violations, "strict_fp32_violations", strictFp32Violations,
                                    "activation_precision", halfActivations ? "FP16" : "FP32"));
                        } finally {
                            logits.close();
                        }
                    }
                    try (var generation = DeviceGenerationSession.builder().model(model, options).maxNewTokens(expected.length)
                            .sampling(s -> s.temperature(0)).build()) {
                        var streamed = new ArrayList<Integer>();
                        var output = generation.generate(prompt, token -> {
                            streamed.add(token.tokenId());
                            return org.dynamisengine.nn.generation.GenerationSession.Decision.CONTINUE;
                        });
                        if (!Arrays.equals(expected, output.tokenIds()) || !Arrays.equals(expected, streamed.stream().mapToInt(Integer::intValue).toArray())) {
                            throw new AssertionError("GGUF generation/streaming adapter mismatch");
                        }
                    }
                }
            }
            context.synchronize();
            if (context.liveAllocations() != 0) {
                throw new AssertionError("GGUF model leaked tensor allocations");
            }
        }
        var report = new LinkedHashMap<String, Object>();
        report.put("schema", 1);
        report.put("verified_at", Instant.now().toString());
        report.put("java", System.getProperty("java.version"));
        report.put("device", device);
        report.put("provider", "dynamis-gpu-throughput");
        report.put("vectrix", "4.1.0");
        report.put("dynamis_gpu", "1.17.0");
        report.put("gguf_sha256", sha256(path));
        report.put("gguf_bytes", Files.size(path));
        report.put("reference_sha256", sha256(referencePath));
        report.put("reference_versions", reference.get("versions"));
        report.put("source", reference.get("source"));
        report.put("fp32_gate", Map.of("absolute", .003, "relative", .0003));
        report.put("fp16_gate", Map.of("absolute", .03, "relative", .003));
        var artifacts = new TreeMap<String, String>();
        for (var module : ModuleLayer.boot().configuration().modules()) {
            if (module.name().startsWith("org.dynamisengine.")) {
                var location = module.reference().location();
                if (location.isPresent() && location.get().getScheme().equals("file")) {
                    var artifact = Path.of(location.get());
                    if (Files.isRegularFile(artifact)) {
                        artifacts.put(module.name(), sha256(artifact));
                    }
                }
            }
        }
        report.put("artifact_sha256", artifacts);
        report.put("vocabulary", checkpoint.configuration().vocabularySize());
        report.put("blocks", checkpoint.configuration().blockCount());
        report.put("fp32_parameter_elements", parameterElements);
        report.put("cases", results);
        boolean passed = results.stream().allMatch(item -> ((Number) item.get("gate_violations")).longValue() == 0);
        report.put("passed", passed);
        if (args.length == 3) {
            try (var generator = new JsonFactory().createGenerator(Files.newOutputStream(Path.of(args[2]))).useDefaultPrettyPrinter()) {
                write(generator, report);
            }
        }
        if (!passed) {
            throw new AssertionError("GGUF numerical acceptance failed: " + results);
        }
        long checkedValues = results.stream().mapToLong(item -> ((Number) item.get("checked_values")).longValue()).sum();
        System.out.println("GGUF JPMS verification passed: " + checkedValues + " logit values, " + results.size()
                + " execution paths; greedy generation and streaming match the independent reference");
    }

    private static int[] ids(Object value) {
        return ((List<?>) value).stream().mapToInt(v -> ((Number) v).intValue()).toArray();
    }

    private static void compare(List<?> expected, float[] actual, int offset, boolean half) {
        for (int i = 0; i < expected.size(); i++) {
            double value = ((Number) expected.get(i)).doubleValue(), error = Math.abs(actual[offset + i] - value);
            double tolerance = half ? .03 + .003 * Math.abs(value) : .003 + .0003 * Math.abs(value);
            if (!Double.isFinite(error) || error > .003 + .0003 * Math.abs(value)) {
                strictFp32Violations++;
            }
            if (!Double.isFinite(error) || error > tolerance) {
                violations++;
            }
            maximumError = Math.max(maximumError, error);
            checked++;
        }
    }

    private static String sha256(Path path) throws Exception {
        var digest = MessageDigest.getInstance("SHA-256");
        try (var input = Files.newInputStream(path)) {
            byte[] bytes = new byte[65536];
            int n;
            while ((n = input.read(bytes)) != -1) {
                digest.update(bytes, 0, n);
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    private static void write(JsonGenerator generator, Object value) throws Exception {
        if (value instanceof Map<?, ?> map) {
            generator.writeStartObject();
            for (var entry : map.entrySet()) {
                generator.writeFieldName(entry.getKey().toString());
                write(generator, entry.getValue());
            }
            generator.writeEndObject();
        } else if (value instanceof List<?> list) {
            generator.writeStartArray();
            for (var entry : list) {
                write(generator, entry);
            }
            generator.writeEndArray();
        } else if (value instanceof int[] ids) {
            generator.writeArray(ids, 0, ids.length);
        } else if (value instanceof Double n) {
            generator.writeNumber(n);
        } else if (value instanceof Number n) {
            generator.writeNumber(n.longValue());
        } else if (value instanceof Boolean flag) {
            generator.writeBoolean(flag);
        } else if (value == null) {
            generator.writeNull();
        } else {
            generator.writeString(value.toString());
        }
    }
}

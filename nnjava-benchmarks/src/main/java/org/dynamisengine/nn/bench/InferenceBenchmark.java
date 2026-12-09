package org.dynamisengine.nn.bench;

import java.lang.management.ManagementFactory;
import java.nio.file.Path;
import java.time.Instant;
import java.util.*;

import org.dynamisengine.nn.backend.*;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.ops.SamplingOptions;
import org.dynamisengine.nn.pretrained.LlamaCheckpoint;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.*;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.dynamisengine.nn.transformer.InferenceOptions;
import org.dynamisengine.nn.cpu.Sampler;

/**
 * One fresh-JVM benchmark worker. The Python launcher controls variants, forks and aggregation.
 */
public final class InferenceBenchmark {
    /**
     * DynamisGPU's reproducible mode (KitOptions): every primitive is compiled with its fixed-order algorithm. For the
     * throughput provider it selects the exact tier; attention then keeps FP32 unnormalized probabilities.
     */
    static final String REPRODUCIBLE_PROPERTY = "dynamisgpu.reproducible";
    /**
     * Documented bound of the throughput tier's Q4_0 paged FP16 path against the original FP32-attention oracle
     * (Q4-FP16-LONG decision, 2026-12-08). Its Metal matrix prefill rounds unnormalized probabilities to FP16.
     */
    static final double THROUGHPUT_Q4_PAGED_BOUND = .0398;
    /**
     * Documented bound of the throughput provider's Q4_0 path with fixed FP32 KV against the same oracle (owner decision,
     * 2026-12-09; docs/q4-fixed-fp32-kv-2026-12-09.md). Since DynamisGPU 1.15.0 the m = 1 decode value product runs the
     * SKINNY GEMM (16 lanes and a fixed tree), about 3.6 times more accurate per operation than the sequential SMALL order
     * it replaced, yet it lands the 512+40 trajectory further from this one FP32 order: max 0.042257, 18 relative-gate
     * violations.
     */
    static final double THROUGHPUT_Q4_FIXED_BOUND = .0423;

    private InferenceBenchmark() {
    }

    /**
     * Acceptance gate for one validation. Relative gates allow no violation. A bounded gate instead caps the maximum
     * absolute error and records, without failing, the violations of its relative gate.
     */
    record Gate(String name, String tier, double absolute, double relative, double maximumAbsolute) {
        static final Gate FP32 = new Gate("fp32-relative", null, .003, .0003, Double.NaN);
        static final Gate HALF = new Gate("fp16-relative", null, .03, .003, Double.NaN);
        static final Gate THROUGHPUT_Q4_PAGED = new Gate("throughput-q4-paged-bound", "throughput", .03, .003, THROUGHPUT_Q4_PAGED_BOUND);
        static final Gate THROUGHPUT_Q4_FIXED = new Gate("throughput-q4-fixed-bound", "throughput", .03, .003, THROUGHPUT_Q4_FIXED_BOUND);
        static final Gate EXACT_Q4_PAGED = new Gate("exact-q4-paged-precision-matched", "exact", .03, .003, Double.NaN);

        boolean bounded() {
            return !Double.isNaN(maximumAbsolute);
        }
    }

    /** Fixed per tier; neither the reference file nor the command line can widen a gate. */
    static Gate gate(boolean quantized, boolean precisionMatched, String provider, InferenceOptions options, boolean reproducible) {
        boolean paged = options.cachePrecision() == InferenceOptions.CachePrecision.FP16_PAGED;
        boolean throughputProvider = provider.equals("dynamis-gpu-throughput");
        if (precisionMatched) {
            if (!(quantized && paged && throughputProvider && reproducible)) {
                throw new IllegalArgumentException("The precision-matched reference belongs to the exact tier's Q4_0 paged FP16 gate");
            }
            return Gate.EXACT_Q4_PAGED;
        }
        if (quantized && throughputProvider && !reproducible) {
            return paged ? Gate.THROUGHPUT_Q4_PAGED : Gate.THROUGHPUT_Q4_FIXED;
        }
        return quantized || paged ? Gate.HALF : Gate.FP32;
    }

    public static void main(String[] arguments) throws Exception {
        var args = arguments(arguments);
        Path directory = Path.of(required(args, "model-dir")), referencePath = Path.of(required(args, "reference"));
        Path output = Path.of(required(args, "output"));
        String provider = required(args, "provider"), policy = required(args, "policy"), phase = required(args, "phase");
        if (!Set.of("vectrix", "vectrix-gpu-exact", "dynamis-gpu-throughput").contains(provider)) {
            throw new IllegalArgumentException("Unknown provider");
        }
        if (!Set.of("timing", "diagnostics").contains(phase)) {
            throw new IllegalArgumentException("Unknown phase");
        }
        InferenceOptions options = options(policy);
        Path gguf = args.containsKey("gguf") ? Path.of(args.get("gguf")) : null;
        if (gguf != null && !provider.equals("dynamis-gpu-throughput")) {
            throw new IllegalArgumentException("Q4_0 requires the throughput GPU provider");
        }
        if (!policy.equals("fp32") && !provider.equals("dynamis-gpu-throughput")) {
            throw new IllegalArgumentException("Paged policy requires throughput mode");
        }
        int warmups = Integer.parseInt(required(args, "warmups")), iterations = Integer.parseInt(required(args, "iterations"));
        if (warmups < 1 || iterations < 3) {
            throw new IllegalArgumentException("At least one warm-up and three measured iterations required");
        }
        boolean gpu = !provider.equals("vectrix");
        boolean reproducible = gpu && Boolean.getBoolean(REPRODUCIBLE_PROPERTY);
        long verificationStarted = System.nanoTime();
        var reference = new BenchmarkReference(directory, referencePath, gguf, reproducible && provider.equals("dynamis-gpu-throughput")
                && options.cachePrecision() == InferenceOptions.CachePrecision.FP16_PAGED);
        long verificationNanos = System.nanoTime() - verificationStarted;
        var gate = gate(reference.quantized, reference.precisionMatched, provider, options, reproducible);
        String deviceId = provider.equals("vectrix") ? "cpu" : ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get).filter(p -> p.id().equals(provider))
                .flatMap(p -> p.devices().stream()).filter(d -> d.id().startsWith("METAL:")).findFirst().orElseThrow().id();
        var diagnostics = phase.equals("diagnostics") ? new BenchmarkDiagnostics() : null;
        long opened = System.nanoTime();
        Backend backend = diagnostics == null ? BackendProviders.open(provider, deviceId) : diagnostics.open(provider, deviceId);
        var results = new ArrayList<Map<String, Object>>();
        Map<String, Object> report;
        try (var context = ExecutionContext.create(backend)) {
            long openNanos = System.nanoTime() - opened, loadStart = System.nanoTime();
            try (var model = gguf == null ? LlamaCheckpoint.open(directory).load(context, reference.capacity)
                    : GgufLlamaCheckpoint.open(gguf).load(context, reference.capacity)) {
                context.synchronize();
                long loadNanos = System.nanoTime() - loadStart;
                model.training(false);
                if (model.definition().vocabularySize() != reference.vocabulary) {
                    throw new IllegalArgumentException("Model/reference vocabulary mismatch");
                }
                for (var test : reference.cases) {
                    Map<String, Object> item;
                    if (diagnostics == null) {
                        var first = request(model, context, test.prompt(), test.generated().length, options, gpu);
                        equal(test.generated(), first.ids());
                        var correctness = validate(model, context, test, reference, options, gate);
                        for (int i = 0; i < warmups; i++) {
                            equal(test.generated(), request(model, context, test.prompt(), test.generated().length, options, gpu).ids());
                        }
                        var samples = new ArrayList<Map<String, Object>>();
                        for (int i = 0; i < iterations; i++) {
                            var sample = request(model, context, test.prompt(), test.generated().length, options, gpu);
                            equal(test.generated(), sample.ids());
                            samples.add(sample.report(test.prompt().length, i));
                            System.out.printf(Locale.ROOT, "%s/%s length=%d sample=%d prefill=%.2f tok/s decode=%.2f tok/s%n", provider, policy,
                                    test.prompt().length, i, test.prompt().length * 1e9 / sample.prefillNanos(), (test.generated().length - 1) * 1e9 / sample.decodeNanos());
                        }
                        item = BenchmarkReports.map("prompt_tokens", test.prompt().length, "correctness", correctness,
                                "first_shape_request", first.report(test.prompt().length, -1), "samples", samples);
                    } else {
                        var correctness = validate(model, context, test, reference, options, gate);
                        diagnostics.start();
                        Request sample;
                        Map<String, Object> observed;
                        try {
                            sample = request(model, context, test.prompt(), test.generated().length, options, gpu);
                        } finally {
                            observed = diagnostics.stop();
                        }
                        equal(test.generated(), sample.ids());
                        item = BenchmarkReports.map("prompt_tokens", test.prompt().length, "correctness", correctness,
                                "diagnostics", observed, "recordings", sample.recordings(), "replay_runs", sample.replayRuns());
                        System.out.println("Diagnostics complete: " + provider + "/" + policy + " length=" + test.prompt().length);
                    }
                    results.add(item);
                }
                report = BenchmarkReports.map("schema", 1, "created_utc", Instant.now().toString(), "phase", phase,
                        "provider", provider, "policy", policy, "dynamisgpu_reproducible", reproducible, "acceptance_tier", gate.tier(),
                        "acceptance_gate", gate.name(), "reference_precision_matched", reference.precisionMatched,
                        "device", context.device().toString(), "simd", ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent(),
                        "model", reference.document.get("model"), "model_revision", reference.document.get("revision"), "asset_hashes", reference.document.get("files"),
                        "reference_metadata_sha256", BenchmarkReference.hash(referencePath), "reference_logits_sha256", reference.digest,
                        "weight_format", reference.quantized ? "gguf-q4_0" : "safetensors-fp32", "weight_sha256", reference.weightDigest,
                        "weight_storage_bytes", model.weightStorageBytes(), "reference_weight_contract", reference.document.get("weights"),
                        "vectrix", "5.0.0", "dynamisgpu", gpu ? "2.0.0" : null, "java", System.getProperty("java.runtime.version"),
                        "jvm_arguments", ManagementFactory.getRuntimeMXBean().getInputArguments(), "os", System.getProperty("os.name"), "arch", System.getProperty("os.arch"),
                        "available_processors", Runtime.getRuntime().availableProcessors(), "max_heap_bytes", Runtime.getRuntime().maxMemory(),
                        "collectors", ManagementFactory.getGarbageCollectorMXBeans().stream().map(bean -> bean.getName()).toList(),
                        "context_capacity", reference.capacity, "warmups", warmups, "iterations", iterations,
                        "asset_verification_ns", verificationNanos, "context_open_ns", openNanos, "model_load_ns", loadNanos,
                        "loop_contract", "N greedy tokens, N-1 decodes; final sampled token is not decoded. First-token latency ends at scalar selection; request includes cache/prompt setup and cleanup. Timing workers contain no diagnostic proxies.",
                        "cold_policy", "Weights/assets may be in OS cache after hash verification. First shape request precedes correctness/warm-up; only the first case has fresh model kernels.",
                        "cases", results);
            }
            context.synchronize();
            if (context.liveAllocations() != 0) {
                throw new IllegalStateException("Benchmark model leaked allocations");
            }
        }
        BenchmarkReports.write(output, report);
    }

    static InferenceOptions options(String policy) {
        return switch (policy) {
            case "fp32" -> InferenceOptions.defaults();
            case "paged-fp16" -> InferenceOptions.pagedFp16();
            case "paged-fp16-replay" -> InferenceOptions.pagedFp16().withRecordedDecode();
            default -> throw new IllegalArgumentException("Unknown inference policy: " + policy);
        };
    }

    static Request request(CausalLanguageModel model, ExecutionContext context, int[] prompt, int count, InferenceOptions options, boolean gpu) {
        if (count < 2 || prompt.length < 1 || (long) prompt.length + count - 1 > model.definition().contextLength()) {
            throw new IllegalArgumentException("Invalid benchmark trajectory length");
        }
        int baseline = context.liveAllocations();
        int[] ids = new int[count];
        long[] gaps = new long[count - 1], decodes = new long[count - 1];
        long started = System.nanoTime(), setupNanos, prefillNanos, firstNanos = 0, previous = 0, last = 0;
        int recordings, runs;
        try (var session = model.newSession(1, options); var input = context.tensor(prompt, Shape.of(1, prompt.length))) {
            context.synchronize();
            long prefillStart = System.nanoTime();
            setupNanos = prefillStart - started;
            Tensor logits = session.prefill(input);
            try {
                context.synchronize();
                prefillNanos = System.nanoTime() - prefillStart;
                for (int step = 0; step < count; step++) {
                    try (var row = last(logits); var selected = gpu ? Ops.sample(row, SamplingOptions.greedy(), step) : null) {
                        ids[step] = gpu ? selected.toIntArray()[0] : Sampler.argmax(row.toFloatArray(), 0, model.definition().vocabularySize());
                        last = System.nanoTime();
                        if (step == 0) {
                            firstNanos = last - started;
                        } else {
                            gaps[step - 1] = last - previous;
                        }
                        previous = last;
                        if (step + 1 < count) {
                            long decodeStart = System.nanoTime();
                            try (var token = gpu ? Ops.reshape(selected, Shape.of(1, 1)) : context.tensor(new int[]{ids[step]}, Shape.of(1, 1))) {
                                Tensor next = session.decode(token);
                                logits.close();
                                logits = next;
                                context.synchronize();
                                decodes[step] = System.nanoTime() - decodeStart;
                            }
                        }
                    }
                }
                if (session.length() != prompt.length + count - 1) {
                    throw new IllegalStateException("Cache commit length mismatch");
                }
                var stats = session.replayStats();
                recordings = stats.recordings();
                runs = stats.runs();
            } finally {
                logits.close();
            }
        }
        context.synchronize();
        if (context.liveAllocations() != baseline) {
            throw new IllegalStateException("Benchmark request leaked allocations");
        }
        return new Request(ids, setupNanos, prefillNanos, firstNanos, last - started - firstNanos,
                System.nanoTime() - started, gaps, decodes, recordings, runs);
    }

    static Map<String, Object> validate(CausalLanguageModel model, ExecutionContext context, BenchmarkReference.Case test,
                                        BenchmarkReference reference, InferenceOptions options, Gate gate) {
        var agreement = new Agreement(gate);
        int baseline = context.liveAllocations();
        try (var session = model.newSession(1, options); var prompt = context.tensor(test.prompt(), Shape.of(1, test.prompt().length))) {
            Tensor logits = session.prefill(prompt);
            float[] initial = null;
            try {
                for (int step = 0; step < test.generated().length; step++) {
                    float[] values;
                    try (var row = last(logits)) {
                        values = row.toFloatArray();
                    }
                    if (step == 0) {
                        initial = values;
                    }
                    agreement.compare(values, reference.row(test.rows()[step]), "prompt=" + test.prompt().length + " step=" + step);
                    if (Sampler.argmax(values, 0, values.length) != test.generated()[step]) {
                        throw new IllegalStateException("Reference greedy token mismatch");
                    }
                    if (step + 1 < test.generated().length) {
                        try (var token = context.tensor(new int[]{test.generated()[step]}, Shape.of(1, 1))) {
                            var next = session.decode(token);
                            logits.close();
                            logits = next;
                        }
                    }
                }
            } finally {
                logits.close();
            }
            session.reset();
            try (var again = session.prefill(prompt); var row = last(again)) {
                if (!Arrays.equals(initial, row.toFloatArray())) {
                    throw new IllegalStateException("Reset prefill differs");
                }
            }
        }
        context.synchronize();
        if (context.liveAllocations() != baseline) {
            throw new IllegalStateException("Validation leaked allocations");
        }
        var result = agreement.finish();
        result.put("greedy_ids_match", true);
        result.put("reset_verified", true);
        return result;
    }

    /** Logit agreement with a reference under one gate. Strict gates fail at the first violation. */
    static final class Agreement {
        private final Gate gate;
        private long compared, violations, fp32Violations;
        private double maximum, squared;
        private String first;

        Agreement(Gate gate) {
            this.gate = gate;
        }

        void compare(float[] values, float[] expected, String position) {
            if (values.length != expected.length) {
                throw new IllegalStateException("Logit width differs from reference: " + position);
            }
            for (int i = 0; i < values.length; i++) {
                if (!Float.isFinite(values[i]) || !Float.isFinite(expected[i])) {
                    throw new IllegalStateException("Nonfinite logit: " + position + " logit=" + i);
                }
                double error = Math.abs((double) values[i] - expected[i]);
                if (error > gate.absolute() + gate.relative() * Math.abs(expected[i])) {
                    violations++;
                    if (first == null) {
                        first = position + " logit=" + i + " error=" + error;
                    }
                    if (!gate.bounded()) {
                        throw new IllegalStateException("Reference mismatch: " + first);
                    }
                }
                maximum = Math.max(maximum, error);
                if (error > .003 + .0003 * Math.abs(expected[i])) {
                    fp32Violations++;
                }
                squared += error * error;
                compared++;
            }
        }

        Map<String, Object> finish() {
            if (compared == 0) {
                throw new IllegalStateException("No logits compared");
            }
            if (gate.bounded() && !(maximum <= gate.maximumAbsolute())) {
                throw new IllegalStateException("Reference bound exceeded: maximum absolute error " + maximum + " > " + gate.maximumAbsolute()
                        + " (" + violations + " relative-gate violations; first " + first + ")");
            }
            return BenchmarkReports.map("passed", true, "compared_logits", compared, "maximum_absolute_error", maximum,
                    "rms_error", Math.sqrt(squared / compared), "absolute_gate", gate.absolute(), "relative_gate", gate.relative(),
                    "acceptance_gate", gate.name(), "maximum_absolute_bound", gate.bounded() ? gate.maximumAbsolute() : null,
                    "relative_gate_violations", violations, "first_relative_gate_violation", first,
                    "fp32_gate_violations", fp32Violations);
        }
    }

    private static Tensor last(Tensor logits) {
        try (var row = Ops.slice(logits, 1, logits.shape().dimension(1) - 1, logits.shape().dimension(1))) {
            return Ops.reshape(row, Shape.of(logits.shape().dimension(2)));
        }
    }

    static void equal(int[] expected, int[] actual) {
        if (!Arrays.equals(expected, actual)) {
            throw new IllegalStateException("Generated trajectory differs from reference");
        }
    }

    private static Map<String, String> arguments(String[] args) {
        var values = new LinkedHashMap<String, String>();
        for (int i = 0; i < args.length; i += 2) {
            if (i + 1 == args.length || !args[i].startsWith("--") || values.put(args[i].substring(2), args[i + 1]) != null) {
                throw new IllegalArgumentException("Expected unique --name value arguments");
            }
        }
        if (!Set.of("model-dir", "reference", "output", "provider", "policy", "phase", "warmups", "iterations", "gguf").containsAll(values.keySet())) {
            throw new IllegalArgumentException("Unknown argument");
        }
        return values;
    }

    private static String required(Map<String, String> arguments, String name) {
        return Objects.requireNonNull(arguments.get(name), "Missing --" + name);
    }

    record Request(int[] ids, long setupNanos, long prefillNanos, long firstTokenNanos, long decodeNanos,
                   long totalNanos, long[] interTokenNanos, long[] decodeCallNanos, int recordings, int replayRuns) {
        Map<String, Object> report(int prompt, int iteration) {
            return BenchmarkReports.map("prompt_tokens", prompt, "iteration", iteration, "generated_ids", ids,
                    "setup_ns", setupNanos, "prefill_ns", prefillNanos, "first_token_ns", firstTokenNanos,
                    "decode_ns", decodeNanos, "request_ns", totalNanos, "inter_token_ns", interTokenNanos,
                    "decode_call_ns", decodeCallNanos, "recordings", recordings, "replay_runs", replayRuns,
                    "prefill_tokens_per_second", prompt * 1e9 / prefillNanos,
                    "decode_tokens_per_second", (ids.length - 1) * 1e9 / decodeNanos);
        }
    }
}

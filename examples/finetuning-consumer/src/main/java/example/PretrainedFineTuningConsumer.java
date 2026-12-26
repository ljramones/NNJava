package example;

import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.lang.management.ManagementFactory;
import java.time.Instant;
import java.util.*;
import java.util.concurrent.atomic.AtomicReference;

import org.dynamisengine.nn.backend.*;
import org.dynamisengine.nn.data.*;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.io.*;
import org.dynamisengine.nn.nn.*;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.pretrained.LlamaCheckpoint;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.state.TensorSnapshot;
import org.dynamisengine.nn.state.ComponentState;
import org.dynamisengine.nn.tensor.*;
import org.dynamisengine.nn.training.*;
import org.dynamisengine.nn.transformer.*;

/**
 * External public-API qualification application. Models, text recipes and measurements stay outside the library.
 */
public final class PretrainedFineTuningConsumer {
    private static final Set<String> PROVIDERS = Set.of("vectrix", "vectrix-gpu-exact", "dynamis-gpu-throughput");

    private PretrainedFineTuningConsumer() {
    }

    private static void verifyAssets(Path directory, Map<String, Object> manifest) throws Exception {
        var files = JsonDocuments.object(manifest.get("files"), "files");
        if (!files.keySet().equals(Set.of("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"))) {
            throw new IllegalArgumentException("Unexpected checkpoint asset set");
        }
        for (var item : files.entrySet()) {
            requireHash(directory.resolve(item.getKey()), (String) item.getValue());
        }
    }

    private static void requireHash(Path path, String expected) throws Exception {
        if (!Reports.hash(path).equals(expected)) {
            throw new IllegalArgumentException("SHA-256 mismatch: " + path);
        }
    }

    private static void prepare(Map<String, String> args, Path output) throws Exception {
        Path directory = Path.of(required(args, "--model-dir"));
        var manifest = JsonDocuments.read(Path.of(required(args, "--manifest")));
        verifyAssets(directory, manifest);
        int sequence = Integer.parseInt(args.getOrDefault("--sequence", "32")), steps = Integer.parseInt(args.getOrDefault("--steps", "8"));
        int rank = Integer.parseInt(args.getOrDefault("--rank", "4"));
        float dropout = Float.parseFloat(args.getOrDefault("--dropout", "0.05"));
        float rate = Float.parseFloat(args.getOrDefault("--learning-rate", "0.003"));
        if (sequence < 2 || sequence > 256 || steps < 2 || steps > 100 || rank < 1 || rank > 64 || !Float.isFinite(rate) || rate <= 0) {
            throw new IllegalArgumentException("Unbounded qualification configuration");
        }
        var checkpoint = LlamaCheckpoint.open(directory);
        var data = FineTuningData.tokenize(directory, Path.of(required(args, "--data")), checkpoint.configuration().vocabularySize(), sequence,
                args.get("--tokenizer-provider"), args.get("--tokenizer-profile"));
        var prepared = Reports.map("schema", 1, "kind", "nnjava.pretrained-finetuning.v1", "manifest", manifest, "data", data, "sequence", sequence,
                "vocabulary", checkpoint.configuration().vocabularySize(), "steps", steps, "accumulation", 2, "learning_rate", rate, "rank", rank, "alpha", 2 * rank, "dropout", dropout, "seed", 42);
        var dataMetrics = new LinkedHashMap<String, Object>();
        for (String split : List.of("train", "validation")) {
            long inputPairs = 0, targets = 0;
            var lengths = new HashSet<Integer>();
            var examples = JsonDocuments.array(data.get(split), split);
            for (var value : examples) {
                var row = JsonDocuments.object(value, "example");
                int p = FineTuningData.ints(row.get("prompt_ids")).length, r = FineTuningData.ints(row.get("response_ids")).length;
                inputPairs += p + r - 1;
                targets += r;
                lengths.add(r);
            }
            dataMetrics.put(split, Reports.map("examples", examples.size(), "supervised_tokens", targets, "real_input_tokens", inputPairs, "padded_input_slots", (long) examples.size() * sequence,
                    "padding_fraction", 1 - (double) inputPairs / (examples.size() * sequence)));
            if (split.equals("train") && lengths.size() == 1) {
                prepared.put("uniform_supervised_tokens_per_update", 2 * lengths.iterator().next());
            }
        }
        prepared.put("data_metrics", dataMetrics);
        String selected = args.getOrDefault("--selected-targets", "false");
        if (!Set.of("true", "false").contains(selected)) throw new IllegalArgumentException("selected-targets must be true or false");
        if (selected.equals("true")) prepared.put("selected_targets", true);
        try (var context = ExecutionContext.cpu(); var model = checkpoint.load(context, sequence)) {
            model.training(false);
            var plan = Lora.builder(model).targetSuffixes("attention.query", "attention.value").rank(rank).alpha(2 * rank).dropout(dropout).seed(42).apply();
            LoraAdapters.save(output.resolve("initial-adapter.nnj"), plan);
            prepared.put("base_fingerprint", LoraAdapters.read(output.resolve("initial-adapter.nnj")).baseFingerprint());
            prepared.put("base_parameter_values", uniqueValues(plan.baseParameters()));
            prepared.put("adapter_parameter_values", uniqueValues(plan.adapterParameters()));
            prepared.put("initial_adapter_sha256", Reports.hash(output.resolve("initial-adapter.nnj")));
        }
        try (var train = FineTuningData.dataset(prepared, "train"); var validation = FineTuningData.dataset(prepared, "validation")) {
            if (train.size() % 2 != 0) {
                throw new IllegalArgumentException("Qualification needs complete two-microbatch windows");
            }
            prepared.put("train_identity", train.checkpointIdentity());
            prepared.put("validation_identity", validation.checkpointIdentity());
        }
        Reports.write(output.resolve("prepared.json"), prepared);
        System.out.println("Prepared pinned model, original text splits and Vectrix-initialized portable LoRA: " + prepared.get("adapter_parameter_values") + " trainable values");
    }

    private static long uniqueValues(Map<String, Parameter> parameters) {
        var ids = new HashSet<Long>();
        long values = 0;
        for (var parameter : parameters.values()) {
            try (var value = parameter.value()) {
                if (ids.add(value.id())) {
                    values += value.shape().elements();
                }
            }
        }
        return values;
    }

    private static StateArchive.Loaded snapshot(Run run, double loss) {
        var values = new TreeMap<String, TensorSnapshot>();
        run.plan.adapterParameters().forEach((name, parameter) -> {
            try (var value = parameter.value(); var gradient = value.gradient()) {
                values.put("weight." + name, TensorSnapshot.capture(value));
                values.put("gradient." + name, TensorSnapshot.capture(gradient));
            }
        });
        var state = run.optimizer.state();
        state.tensors().forEach((name, value) -> values.put("optimizer." + name, value));
        return new StateArchive.Loaded(new StateDict(values, Map.of(), run.model.trainingState(), run.model.configuration()), new ComponentState(state.kind(), state.configuration(), state.counters(), Map.of()),
                Map.of("kind", "nnjava.finetuning-reference.v1", "loss", Double.toHexString(loss), "steps", Long.toString(run.trainer.progress().steps()),
                        "batches", Long.toString(run.trainer.progress().batches())));
    }

    private static Map<String, Object> evaluation(Trainer.Evaluation value) {
        return Reports.map("loss", value.loss(), "perplexity", value.perplexity(), "accuracy", value.score(), "supervised_tokens", value.weight());
    }

    private static float[] logits(CausalLanguageModel model, SupervisedTokenDataset data) {
        try (var batch = data.batch(model.executionContext(), new int[]{0}); var tokens = batch.get("tokens"); var mask = batch.get("allowed"); var positions = batch.get("positions"); var result = model.forward(tokens, mask, positions)) {
            return result.toFloatArray();
        }
    }

    private static void logitsEqual(float[] expected, float[] actual, boolean merge, String provider) {
        if (expected.length != actual.length) {
            throw new IllegalStateException("Logit size differs");
        }
        for (int i = 0; i < expected.length; i++) {
            double bound = merge ? .003 + .0003 * Math.abs(expected[i]) : 0;
            if (!Float.isFinite(expected[i]) || !Float.isFinite(actual[i]) || (bound == 0 ? Float.floatToIntBits(expected[i]) != Float.floatToIntBits(actual[i]) : Math.abs((double) expected[i] - actual[i]) > bound)) {
                throw new IllegalStateException("Adapter inference rejected at " + i + " on " + provider);
            }
        }
    }

    private static Map<String, Object> exportFloats(Path directory, String file, Map<String, TensorSnapshot> tensors) throws Exception {
        var descriptions = new TreeMap<String, Object>();
        long offset = 0;
        ByteBuffer bytes = ByteBuffer.allocate(64 * 1024).order(ByteOrder.LITTLE_ENDIAN);
        try (var output = new BufferedOutputStream(Files.newOutputStream(directory.resolve(file), StandardOpenOption.CREATE_NEW))) {
            for (var entry : new TreeMap<>(tensors).entrySet()) {
                var value = entry.getValue();
                descriptions.put(entry.getKey(), Reports.map("shape", value.shape().dimensions(), "offset", offset, "elements", value.shape().elements()));
                for (float x : value.floats()) {
                    if (bytes.remaining() < 4) {
                        output.write(bytes.array(), 0, bytes.position());
                        bytes.clear();
                    }
                    bytes.putFloat(x);
                    offset += 4;
                }
            }
            output.write(bytes.array(), 0, bytes.position());
        }
        return Reports.map("file", file, "sha256", Reports.hash(directory.resolve(file)), "tensors", descriptions);
    }

    private static Map<String, Object> independentExport(Run run, SupervisedTokenDataset data, Path output) throws Exception {
        run.optimizer.zeroGrad();
        run.model.training(false);
        var weights = new TreeMap<String, TensorSnapshot>();
        var gradients = new TreeMap<String, TensorSnapshot>();
        TensorSnapshot logits;
        double objective;
        int[] selectedIndices = null;
        try (var batch = data.batch(run.context, new int[]{0}); var labels = batch.get(run.selected ? "selected_labels" : "labels");
             var tape = run.context.gradientTape(); var prediction = run.predict(batch); var loss = Losses.crossEntropy(prediction, labels)) {
            if (run.selected) try (var indices = batch.get("selected_indices")) { selectedIndices = indices.toIntArray(); }
            logits = TensorSnapshot.capture(prediction);
            objective = loss.item();
            tape.backward(loss);
        }
        run.plan.adapterParameters().forEach((name, parameter) -> {
            try (var value = parameter.value(); var gradient = value.gradient()) {
                weights.put(name, TensorSnapshot.capture(value));
                gradients.put(name, TensorSnapshot.capture(gradient));
            }
        });
        var result = Reports.map("adapters", exportFloats(output, "final-adapter.f32", weights), "gradients", exportFloats(output, "eval-gradients.f32", gradients),
                "logits", exportFloats(output, "eval-logits.f32", Map.of("logits", logits)), "loss", objective, "example_split", "train", "example_index", 0, "dropout", "disabled for independent mathematical reference; training uses configured dropout");
        if (selectedIndices != null) result.put("selected_indices", selectedIndices);
        return result;
    }

    private static Map<String, Object> qualify(Settings settings, ExecutionContext context, int segments, String provider, Path output, Path reference, boolean oracle, Errors errors) throws Exception {
        Path partial = output.resolve("partial.nnj"), a = output.resolve("final-a.nnj"), b = output.resolve("final-b.nnj"), adapter = output.resolve("adapter.nnj");
        var losses = new ArrayList<Double>();
        var persistence = new LinkedHashMap<String, Long>();
        long checkpointBytes = 0;
        Map<String, Object> beforeTrain, beforeValidation, afterTrain, afterValidation;
        float[] expectedLogits;
        String finalHash;
        Map<String, Object> independent = null;
        try (var data = FineTuningData.dataset(settings.document, "train"); var validation = FineTuningData.dataset(settings.document, "validation")) {
            try (var run = new Run(context, settings, segments, data, validation)) {
                beforeTrain = evaluation(run.trainer.evaluate(run.training));
                beforeValidation = evaluation(run.trainer.evaluate(run.validation));
                for (int step = 1; step <= settings.steps; step++) {
                    double loss = run.step(settings.accumulation).training().loss();
                    losses.add(loss);
                    System.out.printf("%s checkpoint=%d qualification update %d/%d loss %.6f%n", provider, segments, step, settings.steps, loss);
                    if (step == 1 || step == settings.steps) {
                        String name = "step-" + step + ".nnjr";
                        if (oracle) {
                            StateArchive.write(output.resolve(name), snapshot(run, loss));
                        } else {
                            errors.snapshot(StateArchive.read(reference.resolve(name)), run, loss);
                        }
                    }
                    if (step == settings.steps / 2) {
                        long start = System.nanoTime();
                        run.trainer.save(partial, run.training);
                        persistence.put("partial_save", System.nanoTime() - start);
                        checkpointBytes = Files.size(partial);
                    }
                }
                long start = System.nanoTime();
                run.trainer.save(a, run.training);
                persistence.put("final_save", System.nanoTime() - start);
                finalHash = Reports.hash(a);
                run.frozen();
                afterTrain = evaluation(run.trainer.evaluate(run.training));
                afterValidation = evaluation(run.trainer.evaluate(run.validation));
                if (((Number) afterTrain.get("loss")).doubleValue() >= ((Number) beforeTrain.get("loss")).doubleValue()) {
                    throw new IllegalStateException("Training fixture did not learn");
                }
                start = System.nanoTime();
                LoraAdapters.save(adapter, run.plan);
                persistence.put("adapter_save_including_base_fingerprint", System.nanoTime() - start);
                if (!settings.document.get("base_fingerprint").equals(LoraAdapters.read(adapter).baseFingerprint())) {
                    throw new IllegalStateException("Frozen base bits changed");
                }
                expectedLogits = logits(run.model, validation);
            }
            try (var resumed = new Run(context, settings, segments, data, validation)) {
                long start = System.nanoTime();
                resumed.trainer.restore(partial, resumed.training);
                persistence.put("full_restore", System.nanoTime() - start);
                for (int step = settings.steps / 2; step < settings.steps; step++) {
                    resumed.step(settings.accumulation);
                }
                start = System.nanoTime();
                resumed.trainer.save(b, resumed.training);
                persistence.put("resumed_final_save", System.nanoTime() - start);
                if (Files.mismatch(a, b) != -1) {
                    throw new IllegalStateException("Full training resume is not byte-identical");
                }
                if (oracle) {
                    independent = independentExport(resumed, data, output);
                }
            }
            try (var model = LlamaCheckpoint.open(settings.model).load(context, settings.sequence)) {
                var plan = LoraAdapters.read(adapter).attachTo(model);
                model.training(false);
                logitsEqual(expectedLogits, logits(model, validation), false, provider);
                plan.merge();
                logitsEqual(expectedLogits, logits(model, validation), true, provider);
                plan.unmerge();
                logitsEqual(expectedLogits, logits(model, validation), false, provider);
                LoraAdapters.save(output.resolve("unmerged-adapter.nnj"), plan);
                if (!settings.document.get("base_fingerprint").equals(LoraAdapters.read(output.resolve("unmerged-adapter.nnj")).baseFingerprint())) {
                    throw new IllegalStateException("Unmerge changed base bits");
                }
                if (!oracle) {
                    LoraAdapters.read(reference.resolve("adapter.nnj")).restore(plan);
                    // Cross-provider portability uses the same published FP32 inference bound as the independent model checks.
                    float[] cpu = readFloatPayload(reference.resolve("validation-logits.f32"));
                    logitsEqual(cpu, logits(model, validation), true, provider);
                }
            }
            if (oracle) {
                exportFloats(output, "validation-logits.f32", Map.of("logits", new TensorSnapshot(Shape.of(expectedLogits.length), expectedLogits)));
            }
        } finally {
            for (var file : List.of(partial, a, b)) {
                Files.deleteIfExists(file);
            }
        }
        return Reports.map("losses", losses, "training_before", beforeTrain, "training_after", afterTrain, "validation_before", beforeValidation, "validation_after", afterValidation,
                "frozen_base_unchanged", true, "frozen_gradients_absent", true, "byte_identical_resume", true, "final_checkpoint_sha256", finalHash,
                "adapter_reload", true, "cross_provider_cpu_adapter_reload", !oracle, "merge_parity", true, "bit_exact_unmerge", true, "adapter_sha256", Reports.hash(adapter), "checkpoint_bytes", checkpointBytes, "persistence_ns", persistence, "independent_export", independent);
    }

    private static float[] readFloatPayload(Path path) throws Exception {
        byte[] data = Files.readAllBytes(path);
        if (data.length % 4 != 0) {
            throw new IllegalArgumentException("Invalid FP32 payload");
        }
        float[] values = new float[data.length / 4];
        ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(values);
        return values;
    }

    private static Map<String, Object> measure(Settings settings, ExecutionContext context, int segments, String provider, String phase, Path reference, int warmups, int iterations, TrainingDiagnostics diagnostics, Errors errors) throws Exception {
        var expected = JsonDocuments.object(JsonDocuments.read(reference.resolve("report.json")).get("qualification"), "qualification");
        var losses = JsonDocuments.array(expected.get("losses"), "losses");
        var samples = new ArrayList<Map<String, Object>>();
        Map<String, Object> observed = null;
        int count = phase.equals("diagnostics") ? 1 : iterations;
        if (warmups < 1 || iterations < 3 || warmups + count > losses.size()) {
            throw new IllegalArgumentException("Timing must fit the bounded CPU reference trajectory");
        }
        try (var data = FineTuningData.dataset(settings.document, "train"); var validation = FineTuningData.dataset(settings.document, "validation"); var run = new Run(context, settings, segments, data, validation)) {
            for (int step = 0; step < warmups + count; step++) {
                boolean measured = step >= warmups;
                if (measured && diagnostics != null) {
                    diagnostics.start();
                }
                long start = System.nanoTime();
                var result = run.step(settings.accumulation);
                long nanos = System.nanoTime() - start;
                if (measured && diagnostics != null) {
                    observed = diagnostics.stop();
                    observed.put("projected_positions", run.projectedPositions);
                    observed.put("supervised_tokens", result.training().weight());
                    observed.put("processed_token_slots", (long) settings.sequence * settings.accumulation);
                }
                errors.values(new float[]{((Number) losses.get(step)).floatValue()}, new float[]{(float) result.training().loss()}, false);
                if (measured && diagnostics == null) {
                    samples.add(Reports.map("step", step + 1, "step_ns", nanos, "supervised_tokens", result.training().weight(),
                            "supervised_tokens_per_second", result.training().weight() * 1e9 / nanos, "processed_token_slots", (long) settings.sequence * settings.accumulation,
                            "projected_positions", run.projectedPositions, "loss", result.training().loss()));
                }
            }
            run.frozen();
            if (warmups + count == settings.steps) {
                errors.snapshot(StateArchive.read(reference.resolve("step-" + settings.steps + ".nnjr")), run, ((Number) losses.get(settings.steps - 1)).doubleValue());
            }
        }
        return Reports.map("samples", samples, "diagnostics", observed);
    }

    private static String required(Map<String, String> args, String name) {
        return Objects.requireNonNull(args.get(name), "Missing " + name);
    }

    private static void selfTest(Path modelDirectory, Path output) throws Exception {
        var rows = List.of(Reports.map("prompt_ids", new int[]{1, 2}, "response_ids", new int[]{3, 0}), Reports.map("prompt_ids", new int[]{2, 3}, "response_ids", new int[]{4, 0}),
                Reports.map("prompt_ids", new int[]{3, 4}, "response_ids", new int[]{5, 0}), Reports.map("prompt_ids", new int[]{4, 5}, "response_ids", new int[]{6, 0}));
        var prepared = Reports.map("vocabulary", 7, "sequence", 4, "data", Reports.map("padding", 0, "train", rows, "validation", rows));
        try (var context = ExecutionContext.cpu(); var model = LlamaCheckpoint.open(modelDirectory).load(context, 4)) {
            model.training(false);
            var plan = Lora.builder(model).targetSuffixes("attention.query", "attention.value").rank(2).alpha(4).dropout(.1f).seed(42).apply();
            LoraAdapters.save(output.resolve("initial-adapter.nnj"), plan);
            prepared.put("base_fingerprint", LoraAdapters.read(output.resolve("initial-adapter.nnj")).baseFingerprint());
        }
        var settings = new Settings(output.resolve("prepared.json"), prepared, modelDirectory, output.resolve("initial-adapter.nnj"), 4, 4, 2, .003f, "self-test");
        Path reference = output.resolve("reference");
        Files.createDirectories(reference);
        try (var context = ExecutionContext.cpu()) {
            var result = qualify(settings, context, 2, "vectrix", reference, reference, true, new Errors("vectrix"));
            if (!Boolean.TRUE.equals(result.get("byte_identical_resume"))) {
                throw new AssertionError("Resume failed");
            }
            if (context.liveAllocations() != 0) {
                throw new AssertionError("Consumer leaked tensors");
            }
        }
        try (var context = ExecutionContext.cpu(); var data = FineTuningData.dataset(prepared, "train"); var validation = FineTuningData.dataset(prepared, "validation"); var run = new Run(context, settings, 2, data, validation)) {
            for (int i = 0; i < 3; i++) {
                if (run.step(2).training().weight() != 4) {
                    throw new AssertionError("Window metrics used cumulative epoch targets");
                }
            }
        }
        System.out.println("Pretrained fine-tuning JPMS consumer self-test passed: loading, masks, LoRA, reference snapshots, resume and adapter merge/unmerge");
    }

    public static void main(String[] arguments) throws Exception {
        var args = new HashMap<String, String>();
        var names = Set.of("--phase", "--model-dir", "--manifest", "--data", "--output", "--prepared", "--reference", "--provider", "--checkpoint-blocks", "--sequence", "--steps", "--rank", "--dropout", "--learning-rate", "--warmups", "--iterations", "--selected-targets",
                "--tokenizer-provider", "--tokenizer-profile");
        if (arguments.length % 2 != 0) {
            throw new IllegalArgumentException("Expected --name value pairs");
        }
        for (int i = 0; i < arguments.length; i += 2) {
            if (!names.contains(arguments[i]) || args.put(arguments[i], arguments[i + 1]) != null) {
                throw new IllegalArgumentException("Unknown or duplicate option");
            }
        }
        String phase = required(args, "--phase");
        if (!Set.of("prepare", "reference", "initial-reference", "verify", "timing", "diagnostics", "self-test").contains(phase)) {
            throw new IllegalArgumentException("Unknown phase");
        }
        Path output = Path.of(required(args, "--output"));
        Files.createDirectories(output);
        try (var paths = Files.list(output)) {
            if (paths.findAny().isPresent()) {
                throw new IllegalArgumentException("Choose an empty output directory");
            }
        }
        if (phase.equals("self-test")) {
            selfTest(Path.of(required(args, "--model-dir")), output);
            return;
        }
        if (phase.equals("prepare")) {
            prepare(args, output);
            return;
        }
        String provider = args.getOrDefault("--provider", "vectrix");
        if (!PROVIDERS.contains(provider)) {
            throw new IllegalArgumentException("Unknown provider");
        }
        int segments = Integer.parseInt(args.getOrDefault("--checkpoint-blocks", "0"));
        if (segments < 0) {
            throw new IllegalArgumentException("Negative segment size");
        }
        boolean gpu = !provider.equals("vectrix");
        if (gpu && (BackendProviders.available().contains("vectrix") || ModuleLayer.boot().findModule("org.dynamisengine.nn.backend.vectrix").isPresent())) {
            throw new IllegalStateException("GPU consumer must not resolve the CPU backend");
        }
        boolean cpuReference = phase.equals("reference") || phase.equals("initial-reference");
        if (cpuReference && (gpu || segments != 0)) {
            throw new IllegalArgumentException("Reference requires ordinary CPU execution");
        }
        var settings = Settings.read(Path.of(required(args, "--prepared")), Path.of(required(args, "--model-dir")));
        Path reference = cpuReference ? output : Path.of(required(args, "--reference"));
        if (!cpuReference) {
            var identity = JsonDocuments.read(reference.resolve("report.json"));
            if (!settings.hash.equals(identity.get("prepared_sha256")) || !Boolean.TRUE.equals(identity.get("accepted"))) {
                throw new IllegalArgumentException("Reference cohort mismatch");
            }
        }
        String device = gpu ? ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get).filter(p -> p.id().equals(provider)).flatMap(p -> p.devices().stream()).filter(d -> d.id().startsWith("METAL:")).findFirst().orElseThrow().id() : "cpu";
        var diagnostics = phase.equals("diagnostics") ? new TrainingDiagnostics() : null;
        Backend backend = diagnostics == null ? BackendProviders.open(provider, device) : diagnostics.open(provider, device);
        var errors = new Errors(provider);
        Map<String, Object> report;
        try (var context = ExecutionContext.create(backend)) {
            report = Reports.map("schema", 1, "accepted", true, "created_utc", Instant.now().toString(), "provider", provider, "phase", phase, "checkpoint_blocks", segments, "prepared_sha256", settings.hash,
                    "device", context.device().toString(), "simd", ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent(), "cpu_backend_present", BackendProviders.available().contains("vectrix"),
                    "vectrix", "4.1.0", "dynamisgpu", gpu ? "1.17.0" : null, "java", System.getProperty("java.runtime.version"), "jvm_arguments", ManagementFactory.getRuntimeMXBean().getInputArguments(),
                    "configuration", Reports.map("sequence", settings.sequence, "steps", settings.steps, "accumulation", settings.accumulation, "learning_rate", settings.rate,
                            "selected_targets", FineTuningData.selected(settings.document), "supervised_tokens_per_update", settings.document.get("uniform_supervised_tokens_per_update")),
                    "scope", "Bounded response-only adaptation of a real pretrained model on an original tiny fixture; not general model-quality or large-corpus training qualification.");
            if (phase.equals("initial-reference")) {
                try (var data = FineTuningData.dataset(settings.document, "train"); var validation = FineTuningData.dataset(settings.document, "validation");
                     var run = new Run(context, settings, segments, data, validation)) {
                    report.put("qualification", Reports.map("independent_export", independentExport(run, data, output))); run.frozen();
                }
            } else if (phase.equals("reference") || phase.equals("verify")) {
                report.put("qualification", qualify(settings, context, segments, provider, output, reference, phase.equals("reference"), errors));
            } else {
                report.putAll(measure(settings, context, segments, provider, phase, reference, Integer.parseInt(args.getOrDefault("--warmups", "3")), Integer.parseInt(args.getOrDefault("--iterations", "5")), diagnostics, errors));
            }
            context.synchronize();
            if (context.liveAllocations() != 0) {
                throw new IllegalStateException("Fine-tuning consumer leaked tensor allocations");
            }
            report.put("correctness", errors.report());
        }
        Reports.write(output.resolve("report.json"), report);
        System.out.println("Accepted pretrained fine-tuning: " + provider + ", " + phase + ", checkpoint=" + segments);
    }

    record Settings(Path path, Map<String, Object> document, Path model, Path initial, int sequence, int steps,
                            int accumulation, float rate, String hash) {
        static Settings read(Path path, Path model) throws Exception {
            var data = JsonDocuments.read(path);
            if (FineTuningData.number(data, "schema") != 1 || !"nnjava.pretrained-finetuning.v1".equals(data.get("kind"))) {
                throw new IllegalArgumentException("Unknown preparation schema");
            }
            verifyAssets(model, JsonDocuments.object(data.get("manifest"), "manifest"));
            Path initial = path.toAbsolutePath().getParent().resolve("initial-adapter.nnj");
            requireHash(initial, (String) data.get("initial_adapter_sha256"));
            return new Settings(path, data, model, initial, FineTuningData.number(data, "sequence"), FineTuningData.number(data, "steps"), FineTuningData.number(data, "accumulation"),
                    ((Number) data.get("learning_rate")).floatValue(), Reports.hash(path));
        }
    }

    static final class Run implements AutoCloseable {
        final ExecutionContext context;
        final CausalLanguageModel model;
        final Lora plan;
        final DataLoader training, validation;
        final Trainer trainer;
        final Optimizer optimizer;
        final boolean selected;
        long projectedPositions;
        private final Number uniformTokens;
        private Trainer.Evaluation window;

        Run(ExecutionContext context, Settings settings, int segments, SupervisedTokenDataset train, SupervisedTokenDataset validationData) throws Exception {
            this.context = context;
            selected = FineTuningData.selected(settings.document);
            uniformTokens = (Number) settings.document.get("uniform_supervised_tokens_per_update");
            model = LlamaCheckpoint.open(settings.model).load(context, settings.sequence);
            DataLoader builtTrain = null, builtValidation = null;
            Trainer builtTrainer = null;
            try {
                plan = LoraAdapters.read(settings.initial).attachTo(model);
                model.training(false);
                model.activationCheckpointing(new ActivationCheckpointing(segments));
                builtTrain = DataLoader.builder(context, train).batchSize(1).shuffle(true).seed(123).build();
                builtValidation = DataLoader.builder(context, validationData).batchSize(1).build();
                var bound = new AtomicReference<Optimizer>();
                var definition = Optimizers.adamW().learningRate(settings.rate).epsilon(1e-4f).weightDecay(.01f).define();
                builtTrainer = Trainer.builder().model(model).fields("tokens", selected ? "selected_labels" : "labels").accumulationSteps(settings.accumulation)
                        .forward(selected ? "pretrained-sft-selected:v1" : "pretrained-sft-packed:v1", this::predict)
                        .optimizer(parameters -> {
                            var result = definition.build(parameters);
                            bound.set(result);
                            return result;
                        }).clipGlobalNorm(1)
                        .callback(event -> {
                            if (event.kind() == Trainer.EventKind.STEP) {
                                window = event.evaluation();
                            }
                            return Trainer.Decision.CONTINUE;
                        }).build();
                training = builtTrain;
                validation = builtValidation;
                trainer = builtTrainer;
                optimizer = bound.get();
            } catch (Exception | Error error) {
                if (builtTrainer != null) {
                    builtTrainer.close();
                }
                if (builtTrain != null) {
                    builtTrain.close();
                }
                if (builtValidation != null) {
                    builtValidation.close();
                }
                model.close();
                throw error;
            }
        }

        Step step(int microbatches) throws Exception {
            window = null;
            projectedPositions = 0;
            long before = trainer.progress().steps();
            var result = trainer.fit(training, null, 1, microbatches);
            context.synchronize();
            if (trainer.progress().steps() != before + 1 || window == null || window.weight() < 1) {
                throw new IllegalStateException("Incomplete optimizer window");
            }
            if (uniformTokens != null && window.weight() != uniformTokens.longValue()) {
                throw new IllegalStateException("Update metrics contain cumulative epoch targets");
            }
            return new Step(window, result.progress());
        }

        Tensor predict(org.dynamisengine.nn.data.Batch batch) {
            try (var tokens = batch.get("tokens"); var mask = batch.get("allowed"); var positions = batch.get("positions")) {
                if (selected) try (var indices = batch.get("selected_indices")) {
                    projectedPositions += indices.shape().elements();
                    return model.forwardSelected(tokens, mask, positions, indices);
                }
                projectedPositions += tokens.shape().elements();
                return model.forward(tokens, mask, positions);
            }
        }

        void frozen() {
            plan.baseParameters().forEach((name, parameter) -> {
                try (var value = parameter.value()) {
                    if (value.requiresGrad() || value.hasGradient()) {
                        throw new IllegalStateException("Frozen base has a gradient: " + name);
                    }
                }
            });
        }

        @Override
        public void close() {
            try {
                trainer.close();
            } finally {
                try {
                    training.close();
                    validation.close();
                } finally {
                    model.close();
                }
            }
        }
    }

    record Step(Trainer.Evaluation training, Trainer.Progress progress) {
    }

    static final class Errors {
        final boolean exact;
        long compared;
        double maximum, maxGradientRelative;
        double minimumGradientCosine = 1;

        Errors(String provider) {
            exact = !provider.equals("dynamis-gpu-throughput");
        }

        void values(float[] expected, float[] actual, boolean gradient) {
            if (expected.length != actual.length) {
                throw new IllegalStateException("Reference tensor size changed");
            }
            double norm = 0, actualNorm = 0, differenceNorm = 0, dot = 0;
            for (int i = 0; i < expected.length; i++) {
                double difference = Math.abs((double) expected[i] - actual[i]);
                maximum = Math.max(maximum, difference);
                compared++;
                if (!Float.isFinite(expected[i]) || !Float.isFinite(actual[i]) || (exact ? Float.floatToIntBits(expected[i]) != Float.floatToIntBits(actual[i]) : difference > 3e-4 * Math.max(1, Math.abs(expected[i])))) {
                    throw new IllegalStateException("FP32 training comparison rejected element " + i + ": " + expected[i] + " vs " + actual[i]);
                }
                norm += (double) expected[i] * expected[i];
                actualNorm += (double) actual[i] * actual[i];
                dot += (double) expected[i] * actual[i];
                differenceNorm += difference * difference;
            }
            if (gradient && norm > 1e-20) {
                double relative = Math.sqrt(differenceNorm / norm), cosine = actualNorm == 0 ? 0 : dot / Math.sqrt(norm * actualNorm);
                maxGradientRelative = Math.max(maxGradientRelative, relative);
                minimumGradientCosine = Math.min(minimumGradientCosine, cosine);
                if (relative > .003 || cosine < .9999) {
                    throw new IllegalStateException("Gradient direction/relative-L2 gate rejected: " + relative + ", " + cosine);
                }
            }
        }

        void snapshot(StateArchive.Loaded expected, Run actual, double loss) {
            var observed = PretrainedFineTuningConsumer.snapshot(actual, loss);
            if (!expected.model().trainingState().equals(observed.model().trainingState()) || !expected.model().configuration().equals(observed.model().configuration())
                    || !expected.model().tensors().keySet().equals(observed.model().tensors().keySet()) || !expected.metadata().get("steps").equals(observed.metadata().get("steps"))
                    || !Objects.equals(expected.auxiliary(), observed.auxiliary()) || !expected.metadata().get("batches").equals(observed.metadata().get("batches"))) {
                throw new IllegalStateException("Reference training state/bindings differ");
            }
            expected.model().tensors().forEach((name, value) -> values(value.floats(), observed.model().tensors().get(name).floats(), name.startsWith("gradient.")));
            values(new float[]{(float) Double.valueOf(expected.metadata().get("loss")).doubleValue()}, new float[]{(float) loss}, false);
        }

        Map<String, Object> report() {
            return Reports.map("passed", true, "compared_values", compared, "max_absolute_error", maximum, "max_gradient_relative_l2", maxGradientRelative,
                    "minimum_gradient_cosine", minimumGradientCosine, "gate", exact ? "ordinary CPU FP32 bits" : "abs <= 3e-4 * max(1,abs(ref)); nontrivial gradient relative L2 <= .003 and cosine >= .9999");
        }
    }
}

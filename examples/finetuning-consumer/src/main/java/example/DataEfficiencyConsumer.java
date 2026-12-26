package example;

import org.dynamisengine.nn.backend.*;
import org.dynamisengine.nn.data.*;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.io.*;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.state.*;
import org.dynamisengine.nn.tensor.*;
import org.dynamisengine.nn.training.*;
import org.dynamisengine.nn.transformer.*;

import java.lang.management.ManagementFactory;
import java.nio.*;
import java.nio.file.*;
import java.time.Instant;
import java.util.*;
import java.util.concurrent.atomic.AtomicReference;

/** Public-API configurable decoder qualification; application-owned data, vocabulary and recipes. */
public final class DataEfficiencyConsumer {
    static final List<String> COHORTS = List.of("unpacked-fixed", "packed-preserve", "unpacked-budget");
    static final List<String> SELECTED_CONTROL = List.of("all-dense", "all-selected");
    private DataEfficiencyConsumer() { }
    static boolean selected(String cohort) { return cohort.equals("all-selected"); }
    static List<String> cohorts(Map<String, Object> prepared) { return "all-supervised".equals(prepared.get("cohort_family")) ? SELECTED_CONTROL : COHORTS; }

    static CausalLanguageModel.Definition definition(Map<String, Object> prepared) {
        return CausalLanguageModel.builder().name("data-efficiency-decoder")
                .vocabularySize(FineTuningData.number(prepared, "vocabulary")).modelWidth(32).blockCount(2)
                .contextLength(FineTuningData.number(prepared, "sequence")).normalizationEpsilon(1e-5f)
                .attention(a -> a.queryHeads(4).keyValueHeads(2).rotaryPositions().rotaryBase(10_000))
                .feedForward(f -> f.hiddenWidth(64).swiGlu()).embeddingDropout(.05f).residualDropout(.05f)
                .tieInputOutputEmbeddings(true).seed(42).define();
    }

    static SupervisedTokenDataset dataset(Map<String, Object> prepared, String split, String cohort) throws Exception {
        var data = JsonDocuments.object(prepared.get("data"), "data");
        var builder = SupervisedTokenDataset.builder().sequenceLength(FineTuningData.number(prepared, "sequence"))
                .vocabularySize(FineTuningData.number(prepared, "vocabulary")).paddingToken(FineTuningData.number(data, "padding"))
                .packing(cohort.equals("packed-preserve") ? TokenPacking.PRESERVE_CONTEXT : TokenPacking.NONE).selectedTargets(selected(cohort));
        if (SELECTED_CONTROL.contains(cohort)) {
            int width = FineTuningData.number(prepared, "sequence"), vocabulary = FineTuningData.number(prepared, "vocabulary");
            int documents = split.equals("train") ? 8 : 4, first = split.equals("train") ? 0 : 8;
            for (int document = first; document < first + documents; document++) {
                int[] tokens = new int[width + 1]; boolean[] targets = new boolean[tokens.length]; Arrays.fill(targets, true);
                for (int position = 0; position < tokens.length; position++) tokens[position] = 1 + (document * 7 + position * 3) % (vocabulary - 1);
                builder.example(tokens, targets);
            }
            return builder.build();
        }
        for (Object value : JsonDocuments.array(data.get(split), split)) {
            var row = JsonDocuments.object(value, "example");
            builder.example(FineTuningData.ints(row.get("prompt_ids")), FineTuningData.ints(row.get("response_ids")));
        }
        return builder.build();
    }

    static Tensor predict(CausalLanguageModel model, Batch batch, String cohort) {
        try (var tokens = batch.get("tokens"); var allowed = batch.get("allowed"); var positions = batch.get("positions")) {
            if (selected(cohort)) try (var indices = batch.get("selected_indices")) { return model.forwardSelected(tokens, allowed, positions, indices); }
            return model.forward(tokens, allowed, positions);
        }
    }

    static DataLoader loader(ExecutionContext context, Dataset dataset, String cohort, boolean shuffle) {
        var builder = DataLoader.builder(context, dataset).batchSize(4).shuffle(shuffle).seed(123);
        if (cohort.equals("unpacked-budget")) builder.tokenBudget(64).lengthBucketSize(16);
        return builder.build();
    }

    static Map<String, Object> export(Path directory, String file, Map<String, TensorSnapshot> tensors) throws Exception {
        var descriptions = new TreeMap<String, Object>(); int elements = 0;
        for (var value : tensors.values()) elements = Math.addExact(elements, Math.toIntExact(value.shape().elements()));
        var bytes = ByteBuffer.allocate(Math.multiplyExact(elements, 4)).order(ByteOrder.LITTLE_ENDIAN);
        for (var entry : new TreeMap<>(tensors).entrySet()) {
            var value = entry.getValue(); descriptions.put(entry.getKey(), Reports.map("shape", value.shape().dimensions(), "offset", bytes.position(), "elements", value.shape().elements()));
            for (float x : value.floats()) bytes.putFloat(x);
        }
        Files.write(directory.resolve(file), bytes.array(), StandardOpenOption.CREATE_NEW);
        return Reports.map("file", file, "sha256", Reports.hash(directory.resolve(file)), "tensors", descriptions);
    }

    static void clear(CausalLanguageModel model) { model.namedParameters().values().forEach(p -> p.clearGradient()); }

    static Map<String, TensorSnapshot> gradients(CausalLanguageModel model) {
        var result = new TreeMap<String, TensorSnapshot>(); var seen = new HashSet<Long>();
        model.namedParameters().forEach((name, parameter) -> {
            try (var value = parameter.value()) { if (seen.add(value.id())) try (var gradient = value.gradient()) { result.put(name, TensorSnapshot.capture(gradient)); } }
        });
        return result;
    }

    static Map<String, Object> math(Map<String, Object> prepared, CausalLanguageModel model, String cohort, Path output,
                                    Map<String, TensorSnapshot> expected, Errors errors) throws Exception {
        Files.createDirectory(output); clear(model); model.training(false);
        var batches = new ArrayList<Map<String, Object>>(); double sum = 0; long weight = 0;
        try (var data = dataset(prepared, "train", cohort); var loader = loader(model.executionContext(), data, cohort, false)) {
            int index = 0;
            while (loader.hasNext()) {
                try (var batch = loader.next(); var t = batch.get("tokens"); var y = batch.get(selected(cohort) ? "selected_labels" : "labels"); var a = batch.get("allowed"); var p = batch.get("positions")) {
                    long count = 0; for (int label : y.toIntArray()) if (label != -100) count++;
                    if (count == 0) continue;
                    String input = "batch-" + index + ".json", logits = "logits-" + index + ".f32";
                    var inputs = Reports.map("rows", t.shape().dimension(0), "width", t.shape().dimension(1),
                            "tokens", t.toIntArray(), "labels", y.toIntArray(), "positions", p.toIntArray(), "allowed", a.toBooleanArray(), "supervised_targets", count);
                    if (selected(cohort)) try (var indices = batch.get("selected_indices"); var dense = batch.get("labels")) {
                        inputs.put("selected_indices", indices.toIntArray()); inputs.put("dense_labels", dense.toIntArray());
                    }
                    Reports.write(output.resolve(input), inputs);
                    try (var tape = model.executionContext().gradientTape(); var result = predict(model, batch, cohort); var loss = Losses.crossEntropy(result, y);
                         var seed = model.executionContext().full(Shape.of(), (float) count)) {
                        sum += loss.item() * count; weight += count;
                        batches.add(Reports.map("inputs", input, "inputs_sha256", Reports.hash(output.resolve(input)), "logits", export(output, logits, Map.of("logits", TensorSnapshot.capture(result)))));
                        tape.backward(loss, seed);
                    }
                    index++;
                }
            }
        }
        Gradients.scale(model.namedParameters().values(), (float) (1.0 / weight));
        var gradients = gradients(model);
        if (expected != null) expected.forEach((name, value) -> errors.values(value.floats(), gradients.get(name).floats(), true));
        return Reports.map("loss", sum / weight, "supervised_targets", weight, "batches", batches,
                "gradients", export(output, "gradients.f32", gradients));
    }

    static void prepare(Path survey, Path output) throws Exception {
        prepare(survey, output, "packing");
    }

    static void prepare(Path survey, Path output, String family) throws Exception {
        var prepared = new LinkedHashMap<>(JsonDocuments.read(survey));
        FineTuningData.verifyTokenizer(prepared);
        if (!Set.of("packing", "all-supervised").contains(family)) throw new IllegalArgumentException("Unknown cohort family");
        if (family.equals("all-supervised")) {
            prepared.put("cohort_family", family);
            prepared.put("control_corpus", Reports.map("kind", "synthetic all-position training control", "training_documents", 8, "validation_documents", 4,
                    "document_length", FineTuningData.number(prepared, "sequence") + 1, "token_rule", "1 + (document * 7 + position * 3) % (vocabulary - 1)", "padding", "none"));
        }
        var cohorts = cohorts(prepared);
        prepared.put("survey_prepared_sha256", Reports.hash(survey)); prepared.put("steps", 8);
        prepared.put("model", Reports.map("width", 32, "blocks", 2, "hidden", 64, "query_heads", 4, "key_value_heads", 2,
                "epsilon", (double) 1e-5f, "rotary_base", 10_000, "dropout", .05f, "seed", 42, "tied", true));
        prepared.put("recipe", Reports.map("batch_size", 4, "token_budget", 64, "bucket_size", 16, "shuffle_seed", 123,
                "learning_rate", .003f, "epsilon", 1e-4f, "weight_decay", .01f, "clip_norm", 1,
                "accumulation", 1_000_000, "optimizer_updates_per_epoch", 1));
        if (family.equals("all-supervised")) prepared.put("recipe", Reports.map("batch_size", 4, "token_budget", null, "bucket_size", null, "shuffle_seed", 123,
                "learning_rate", .003f, "epsilon", 1e-4f, "weight_decay", .01f, "clip_norm", 1, "accumulation", 1_000_000, "optimizer_updates_per_epoch", 1));
        var math = new LinkedHashMap<String, Object>(); var layouts = new LinkedHashMap<String, Object>();
        try (var context = ExecutionContext.cpu(); var model = definition(prepared).build(context)) {
            model.training(false); StateArchive.saveWeights(output.resolve("initial.nnj"), model);
            prepared.put("initial_archive_sha256", Reports.hash(output.resolve("initial.nnj")));
            prepared.put("initial_weights", export(output, "weights.f32", StateDict.capture(model).tensors()));
            Map<String, Integer> canonical;
            try (var data = dataset(prepared, "train", cohorts.getFirst())) { canonical = PackingSurveyConsumer.contexts(context, data); }
            Map<String, TensorSnapshot> reference = null; var errors = new Errors(false);
            Files.createDirectory(output.resolve("math"));
            for (String cohort : cohorts) {
                try (var data = dataset(prepared, "train", cohort)) {
                    var contexts = PackingSurveyConsumer.contexts(context, data);
                    if (!canonical.equals(contexts)) throw new IllegalStateException("Packing changed canonical supervised contexts");
                    long slots = data.size() * FineTuningData.number(prepared, "sequence");
                    layouts.put(cohort, Reports.map("rows", data.size(), "fixed_width_slots", slots,
                            "context_sha256", PackingSurveyConsumer.contextHash(contexts), "dataset_identity", data.checkpointIdentity()));
                }
                var result = math(prepared, model, cohort, output.resolve("math").resolve(cohort), reference, errors);
                if (!math.isEmpty()) {
                    var baseline = JsonDocuments.object(math.get(cohorts.getFirst()), "canonical math");
                    errors.values(new float[]{((Number) baseline.get("loss")).floatValue()}, new float[]{((Number) result.get("loss")).floatValue()}, false);
                    if (!baseline.get("supervised_targets").equals(result.get("supervised_targets"))) throw new IllegalStateException("Supervised target count changed");
                }
                math.put(cohort, result);
                if (reference == null) reference = gradients(model);
            }
            prepared.put("context_parity_passed", true); prepared.put("gradient_parity", errors.report());
        }
        prepared.put("math", math); prepared.put("layouts", layouts);
        Reports.write(output.resolve("prepared.json"), prepared);
    }

    private static final class MetricsDataset implements SequenceDataset {
        final SupervisedTokenDataset data; final int fixed;
        long slots, pairs, batches, lastPairs;
        MetricsDataset(SupervisedTokenDataset data, int fixed) { this.data = data; this.fixed = fixed; }
        void reset() { slots = pairs = batches = lastPairs = 0; }
        @Override public long size() { return data.size(); }
        @Override public String checkpointIdentity() { return data.checkpointIdentity(); }
        @Override public int sequenceLength(int index) { return data.sequenceLength(index); }
        @Override public Batch batch(ExecutionContext context, int[] indices) { return batch(context, indices, fixed); }
        @Override public Batch batch(ExecutionContext context, int[] indices, int width) {
            Batch result = data.batch(context, indices, width); long real = 0;
            for (int index : indices) real += data.sequenceLength(index);
            slots += (long) indices.length * width; pairs += real; batches++; lastPairs = real; return result;
        }
        @Override public void close() { data.close(); }
    }

    private static final class Run implements AutoCloseable {
        final CausalLanguageModel model; final MetricsDataset data;
        final DataLoader training, validation; final SupervisedTokenDataset validationData;
        final Trainer trainer; final Optimizer optimizer;
        Trainer.Evaluation window; long processedSlots, processedPairs, projectedPositions;
        Run(ExecutionContext context, Path preparedPath, Map<String, Object> prepared, String cohort, int policy) throws Exception {
            model = definition(prepared).build(context, ParameterInitialization.ZEROS);
            StateArchive.read(preparedPath.resolveSibling("initial.nnj")).model().applyTo(model);
            model.training(false); model.activationCheckpointing(new ActivationCheckpointing(policy));
            data = new MetricsDataset(dataset(prepared, "train", cohort), FineTuningData.number(prepared, "sequence"));
            validationData = dataset(prepared, "validation", cohort);
            training = loader(context, data, cohort, true); validation = loader(context, validationData, cohort, false);
            var bound = new AtomicReference<Optimizer>();
            var factory = Optimizers.adamW().learningRate(.003f).epsilon(1e-4f).weightDecay(.01f).define();
            trainer = Trainer.builder().model(model).fields("tokens", selected(cohort) ? "selected_labels" : "labels").accumulationSteps(1_000_000)
                    .forward(selected(cohort) ? "data-efficiency-selected:v1" : "data-efficiency:v1", batch -> {
                        try (var t = batch.get("tokens")) {
                            processedSlots += t.shape().elements(); processedPairs += data.lastPairs;
                            if (selected(cohort)) try (var indices = batch.get("selected_indices")) { projectedPositions += indices.shape().elements(); }
                            else projectedPositions += t.shape().elements();
                            return predict(model, batch, cohort);
                        }
                    }).optimizer(parameters -> { var result = factory.build(parameters); bound.set(result); return result; })
                    .clipGlobalNorm(1).callback(event -> { if (event.kind() == Trainer.EventKind.STEP) window = event.evaluation(); return Trainer.Decision.CONTINUE; }).build();
            optimizer = bound.get();
        }
        Map<String, Object> step() throws Exception {
            data.reset(); processedSlots = processedPairs = projectedPositions = 0; window = null; long before = trainer.progress().steps();
            trainer.fit(training, 1); model.executionContext().synchronize();
            if (window == null || trainer.progress().steps() != before + 1 || training.state().cursor() != 0) throw new IllegalStateException("Expected one complete epoch/update");
            return Reports.map("loss", window.loss(), "supervised_targets", window.weight(), "materialized_input_slots", data.slots, "real_input_pairs", data.pairs,
                    "processed_input_slots", processedSlots, "processed_real_pairs", processedPairs, "microbatches", data.batches, "epoch", trainer.progress().completedEpochs(), "projected_positions", projectedPositions);
        }
        @Override public void close() { trainer.close(); training.close(); validation.close(); data.close(); validationData.close(); model.close(); }
    }

    static StateArchive.Loaded snapshot(Run run, double loss) {
        var model = StateDict.capture(run.model); var tensors = new TreeMap<String, TensorSnapshot>();
        model.tensors().forEach((name, value) -> tensors.put("weight." + name, value));
        gradients(run.model).forEach((name, value) -> tensors.put("gradient." + name, value));
        var optimizer = run.optimizer.state(); optimizer.tensors().forEach((name, value) -> tensors.put("optimizer." + name, value));
        var metadata = new LinkedHashMap<>(run.training.state().metadata());
        metadata.put("loss", Double.toHexString(loss)); metadata.put("steps", Long.toString(run.trainer.progress().steps()));
        metadata.put("batches", Long.toString(run.trainer.progress().batches()));
        return new StateArchive.Loaded(new StateDict(tensors, Map.of(), model.trainingState(), model.configuration()),
                new ComponentState(optimizer.kind(), optimizer.configuration(), optimizer.counters(), Map.of()), metadata);
    }

    static Map<String, Object> evaluation(Trainer.Evaluation value) {
        return Reports.map("loss", value.loss(), "perplexity", value.perplexity(), "supervised_targets", value.weight());
    }

    static void compareSample(Map<String, Object> expected, Map<String, Object> actual, Errors errors) {
        for (String key : List.of("supervised_targets", "materialized_input_slots", "real_input_pairs", "processed_input_slots", "processed_real_pairs", "microbatches", "epoch")) {
            if (((Number) expected.get(key)).longValue() != ((Number) actual.get(key)).longValue()) throw new IllegalStateException("Epoch work changed: " + key);
        }
        // Reports contain double averages. Restore that precision before narrowing: BigDecimal.floatValue()
        // can round a serialized halfway value differently from the original Double.floatValue().
        errors.values(new float[]{(float) ((Number) expected.get("loss")).doubleValue()},
                new float[]{(float) ((Number) actual.get("loss")).doubleValue()}, false);
    }

    static Map<String, Object> qualify(Path preparedPath, Map<String, Object> prepared, ExecutionContext context, String cohort,
                                       int policy, Path output, Path reference, boolean oracle, Errors errors) throws Exception {
        var samples = new ArrayList<Map<String, Object>>(); Path partial = output.resolve("partial.nnj"), a = output.resolve("final.nnj"), b = output.resolve("resumed.nnj");
        Map<String, Object> before, after; String finalHash;
        List<?> expected = oracle ? List.of() : JsonDocuments.array(JsonDocuments.object(JsonDocuments.read(reference.resolve("report.json")).get("qualification"), "qualification").get("epoch_samples"), "samples");
        try (var run = new Run(context, preparedPath, prepared, cohort, policy)) {
            before = evaluation(run.trainer.evaluate(run.validation));
            for (int step = 1; step <= 8; step++) {
                var sample = run.step(); samples.add(sample);
                if (!oracle) compareSample(JsonDocuments.object(expected.get(step - 1), "sample"), sample, errors);
                if (step == 1 || step == 8) {
                    var snapshot = snapshot(run, ((Number) sample.get("loss")).doubleValue());
                    if (oracle) StateArchive.write(output.resolve("step-" + step + ".nnjr"), snapshot);
                    else errors.snapshot(StateArchive.read(reference.resolve("step-" + step + ".nnjr")), snapshot);
                }
                if (step == 4) run.trainer.save(partial, run.training);
            }
            after = evaluation(run.trainer.evaluate(run.validation)); run.trainer.save(a, run.training); finalHash = Reports.hash(a);
        }
        try (var run = new Run(context, preparedPath, prepared, cohort, policy)) {
            run.trainer.restore(partial, run.training);
            for (int step = 4; step < 8; step++) run.step();
            run.trainer.save(b, run.training);
            if (Files.mismatch(a, b) != -1) throw new IllegalStateException("Variable cohort resume is not byte-identical");
        } finally { Files.deleteIfExists(partial); Files.deleteIfExists(a); Files.deleteIfExists(b); }
        return Reports.map("epoch_samples", samples, "validation_before", before, "validation_after", after, "byte_identical_resume", true,
                "final_checkpoint_sha256", finalHash, "complete_corpus_each_update", true);
    }

    static Map<String, Object> measure(Path preparedPath, Map<String, Object> prepared, ExecutionContext context, String cohort, int policy,
                                       String phase, Path reference, TrainingDiagnostics diagnostics, Errors errors) throws Exception {
        var expected = JsonDocuments.array(JsonDocuments.object(JsonDocuments.read(reference.resolve("report.json")).get("qualification"), "qualification").get("epoch_samples"), "samples");
        var samples = new ArrayList<Map<String, Object>>(); Map<String, Object> observed = null;
        int updates = phase.equals("diagnostics") ? 4 : 8;
        try (var run = new Run(context, preparedPath, prepared, cohort, policy)) {
            for (int step = 0; step < updates; step++) {
                if (diagnostics != null && step == 3) diagnostics.start();
                long start = System.nanoTime(); var sample = run.step(); long nanos = System.nanoTime() - start;
                if (diagnostics != null && step == 3) { observed = diagnostics.stop(); observed.put("epoch_work", sample); }
                compareSample(JsonDocuments.object(expected.get(step), "sample"), sample, errors);
                if (diagnostics == null && step >= 3) {
                    sample.put("step_ns", nanos); sample.put("supervised_targets_per_second", ((Number) sample.get("supervised_targets")).longValue() * 1e9 / nanos); samples.add(sample);
                }
            }
            if (updates == 8) errors.snapshot(StateArchive.read(reference.resolve("step-8.nnjr")), snapshot(run, ((Number) JsonDocuments.object(expected.get(7), "sample").get("loss")).doubleValue()));
        }
        return Reports.map("samples", samples, "diagnostics", observed);
    }

    public static void main(String[] arguments) throws Exception {
        var args = new HashMap<String, String>(); for (int i = 0; i < arguments.length; i += 2) args.put(arguments[i], arguments[i + 1]);
        String phase = args.get("--phase"); Path output = Path.of(args.get("--output")).toAbsolutePath();
        Files.createDirectories(output.getParent()); Files.createDirectory(output);
        if (phase.equals("prepare")) { prepare(Path.of(args.get("--survey")), output, args.getOrDefault("--cohort-family", "packing")); return; }
        String cohort = args.get("--cohort"), provider = args.getOrDefault("--provider", "vectrix");
        if (!Set.of("vectrix", "vectrix-gpu-exact", "dynamis-gpu-throughput").contains(provider)) throw new IllegalArgumentException("Unknown provider");
        int policy = Integer.parseInt(args.getOrDefault("--checkpoint-blocks", "0"));
        if (policy != 0 && policy != 2) throw new IllegalArgumentException("Use checkpoint blocks 0 or 2");
        boolean gpu = !provider.equals("vectrix"), oracle = phase.equals("reference");
        if (oracle && (gpu || policy != 0)) throw new IllegalArgumentException("Reference requires ordinary CPU");
        if (gpu && (BackendProviders.available().contains("vectrix") || ModuleLayer.boot().findModule("org.dynamisengine.nn.backend.vectrix").isPresent())) throw new IllegalStateException("CPU backend present in GPU graph");
        Path preparedPath = Path.of(args.get("--prepared")); var prepared = JsonDocuments.read(preparedPath); String hash = Reports.hash(preparedPath);
        FineTuningData.verifyTokenizer(prepared);
        if (!cohorts(prepared).contains(cohort)) throw new IllegalArgumentException("Unknown cohort for prepared family");
        if (!Reports.hash(preparedPath.resolveSibling("initial.nnj")).equals(prepared.get("initial_archive_sha256"))) throw new IllegalStateException("Initial weights changed");
        Path reference = oracle ? output : Path.of(args.get("--reference"));
        if (!oracle) {
            var record = JsonDocuments.read(reference.resolve("report.json"));
            if (!Boolean.TRUE.equals(record.get("accepted")) || !hash.equals(record.get("prepared_sha256")) || !cohort.equals(record.get("cohort"))) throw new IllegalArgumentException("CPU oracle cohort differs");
        }
        String device = gpu ? ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get).filter(p -> p.id().equals(provider))
                .flatMap(p -> p.devices().stream()).filter(d -> d.id().startsWith("METAL:")).findFirst().orElseThrow().id() : "cpu";
        var diagnostics = phase.equals("diagnostics") ? new TrainingDiagnostics() : null;
        var backend = diagnostics == null ? BackendProviders.open(provider, device) : diagnostics.open(provider, device);
        var errors = new Errors(!provider.equals("dynamis-gpu-throughput")); var report = Reports.map("schema", 1, "accepted", true,
                "phase", phase, "cohort", cohort, "provider", provider, "checkpoint_blocks", policy, "prepared_sha256", hash,
                "created_utc", Instant.now().toString(), "simd", ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent(),
                "cpu_backend_present", BackendProviders.available().contains("vectrix"), "vectrix", "4.1.0", "dynamisgpu", gpu ? "1.17.0" : null,
                "java", System.getProperty("java.runtime.version"), "jvm_arguments", ManagementFactory.getRuntimeMXBean().getInputArguments(),
                "scope", "Caller-configured small decoder and compact vocabulary; data-efficiency qualification, not pretrained or general model quality.");
        try (var context = ExecutionContext.create(backend)) {
            report.put("device", context.device().toString());
            if (oracle || phase.equals("verify")) report.put("qualification", qualify(preparedPath, prepared, context, cohort, policy, output, reference, oracle, errors));
            else if (Set.of("timing", "diagnostics").contains(phase)) report.putAll(measure(preparedPath, prepared, context, cohort, policy, phase, reference, diagnostics, errors));
            else throw new IllegalArgumentException("Unknown phase");
            context.synchronize(); if (context.liveAllocations() != 0) throw new IllegalStateException("Consumer leaked tensors");
        }
        report.put("correctness", errors.report()); Reports.write(output.resolve("report.json"), report);
        System.out.println("Accepted data efficiency: " + cohort + ", " + provider + ", " + phase + ", checkpoint=" + policy);
    }

    private static final class Errors {
        final boolean exact; long compared; double maximum, relative, minimumCosine = 1;
        Errors(boolean exact) { this.exact = exact; }
        void values(float[] expected, float[] actual, boolean gradient) {
            if (expected.length != actual.length) throw new IllegalStateException("Reference length differs");
            double difference = 0, reference = 0, norm = 0, dot = 0;
            for (int i = 0; i < expected.length; i++) {
                double error = Math.abs((double) expected[i] - actual[i]); maximum = Math.max(maximum, error); compared++;
                if (!Float.isFinite(expected[i]) || !Float.isFinite(actual[i]) || (exact ? Float.floatToIntBits(expected[i]) != Float.floatToIntBits(actual[i]) : error > 3e-4 * Math.max(1, Math.abs(expected[i])))) throw new IllegalStateException("Numerical reference rejected at " + i + ": " + error);
                difference += error * error; reference += (double) expected[i] * expected[i]; norm += (double) actual[i] * actual[i]; dot += (double) expected[i] * actual[i];
            }
            if (gradient && reference > 1e-20) {
                double r = Math.sqrt(difference / reference), cosine = norm == 0 ? 0 : Math.min(1, dot / Math.sqrt(reference * norm));
                relative = Math.max(relative, r); minimumCosine = Math.min(minimumCosine, cosine);
                if (r > .003 || cosine < .9999) throw new IllegalStateException("Gradient direction reference rejected");
            }
        }
        void snapshot(StateArchive.Loaded expected, StateArchive.Loaded actual) {
            if (!expected.model().configuration().equals(actual.model().configuration()) || !expected.model().trainingState().equals(actual.model().trainingState())
                    || !expected.model().tensors().keySet().equals(actual.model().tensors().keySet()) || !expected.auxiliary().kind().equals(actual.auxiliary().kind()) || !expected.auxiliary().configuration().equals(actual.auxiliary().configuration())
                    || !expected.auxiliary().counters().equals(actual.auxiliary().counters())) throw new IllegalStateException("Snapshot state/configuration differs");
            var metadata = new TreeMap<>(expected.metadata()); var observed = new TreeMap<>(actual.metadata()); metadata.remove("loss"); observed.remove("loss");
            if (!metadata.equals(observed)) throw new IllegalStateException("Loader/progress differs");
            expected.model().tensors().forEach((name, value) -> {
                var next = actual.model().tensors().get(name); if (!value.shape().equals(next.shape())) throw new IllegalStateException("Snapshot shape differs");
                values(value.floats(), next.floats(), name.startsWith("gradient."));
            });
        }
        Map<String, Object> report() { return Reports.map("passed", true, "compared_values", compared, "max_absolute_error", maximum, "max_gradient_relative_l2", relative, "minimum_gradient_cosine", minimumCosine); }
    }
}

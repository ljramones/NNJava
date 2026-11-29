package example;

import org.dynamisengine.nn.backend.*;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.io.*;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.training.Checkpoint;

import java.lang.management.ManagementFactory;
import java.lang.reflect.*;
import java.nio.file.*;
import java.util.*;

/** Synchronized attribution and independently timed persistence stages, outside operational library APIs. */
public final class TrainingCostConsumer {
    private TrainingCostConsumer() { }

    public static void main(String[] arguments) throws Exception {
        var args = new HashMap<String, String>();
        if (arguments.length % 2 != 0) throw new IllegalArgumentException("Use option/value pairs");
        for (int i = 0; i < arguments.length; i += 2) {
            if (args.put(arguments[i], arguments[i + 1]) != null) throw new IllegalArgumentException("Duplicate option");
        }
        String phase = args.get("--phase"), provider = args.getOrDefault("--provider", "vectrix");
        if (!Set.of("readout", "io-prepare", "io").contains(phase) || !Set.of("vectrix", "vectrix-gpu-exact", "dynamis-gpu-throughput").contains(provider)) throw new IllegalArgumentException("Unknown phase/provider");
        int policy = Integer.parseInt(args.getOrDefault("--checkpoint-blocks", "0"));
        if (policy != 0 && policy != 2 || !phase.equals("readout") && policy != 0) throw new IllegalArgumentException("Unsupported profile policy");
        Path output = Path.of(args.get("--output")).toAbsolutePath(), reference = Path.of(args.get("--reference"));
        Files.createDirectories(output.getParent()); Files.createDirectory(output);
        var settings = PretrainedFineTuningConsumer.Settings.read(Path.of(args.get("--prepared")), Path.of(args.get("--model-dir")));
        var oracle = JsonDocuments.read(reference.resolve("report.json"));
        if (!Boolean.TRUE.equals(oracle.get("accepted")) || !"reference".equals(oracle.get("phase")) || !settings.hash().equals(oracle.get("prepared_sha256"))) throw new IllegalArgumentException("Missing matching ordinary CPU oracle");
        boolean gpu = !provider.equals("vectrix");
        if (gpu && (BackendProviders.available().contains("vectrix") || ModuleLayer.boot().findModule("org.dynamisengine.nn.backend.vectrix").isPresent())) throw new IllegalStateException("CPU backend present in GPU graph");
        String device = gpu ? ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get).filter(p -> p.id().equals(provider))
                .flatMap(p -> p.devices().stream()).filter(d -> d.id().startsWith("METAL:")).findFirst().orElseThrow().id() : "cpu";
        var config = org.dynamisengine.nn.pretrained.LlamaCheckpoint.open(settings.model()).configuration();
        var probe = new Probe(phase.equals("readout"), config.vocabularySize(), config.modelWidth());
        var errors = new PretrainedFineTuningConsumer.Errors(provider);
        var report = Reports.map("schema", 1, "accepted", true, "phase", phase, "provider", provider, "checkpoint_blocks", policy,
                "prepared_sha256", settings.hash(), "simd", ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent(),
                "cpu_backend_present", BackendProviders.available().contains("vectrix"), "vectrix", "4.1.0", "dynamisgpu", gpu ? "1.14.1" : null,
                "java", System.getProperty("java.runtime.version"), "jvm_arguments", ManagementFactory.getRuntimeMXBean().getInputArguments());
        try (var context = ExecutionContext.create(probe.wrap(BackendProviders.open(provider, device)))) {
            report.put("device", context.device().toString());
            try (var data = FineTuningData.dataset(settings.document(), "train"); var validation = FineTuningData.dataset(settings.document(), "validation");
                 var run = new PretrainedFineTuningConsumer.Run(context, settings, policy, data, validation)) {
                if (phase.equals("readout")) report.putAll(readout(settings, run, reference, oracle, probe, errors));
                else if (phase.equals("io-prepare")) {
                    if (gpu || ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent()) throw new IllegalArgumentException("IO preparation needs scalar CPU");
                    for (int step = 0; step < settings.steps(); step++) run.step(settings.accumulation());
                    errors.snapshot(StateArchive.read(reference.resolve("step-8.nnjr")), run,
                            ((Number) JsonDocuments.array(JsonDocuments.object(oracle.get("qualification"), "qualification").get("losses"), "losses").get(7)).doubleValue());
                    run.trainer.save(output.resolve("seed.nnj"), run.training);
                    String expected = (String) JsonDocuments.object(oracle.get("qualification"), "qualification").get("final_checkpoint_sha256");
                    if (!expected.equals(Reports.hash(output.resolve("seed.nnj")))) throw new IllegalStateException("Original pretrained checkpoint changed");
                    report.put("seed_sha256", expected); report.put("seed_bytes", Files.size(output.resolve("seed.nnj")));
                } else report.putAll(io(run, Path.of(args.get("--seed")), output, probe, settings));
                run.frozen();
            }
            context.synchronize(); if (context.liveAllocations() != 0) throw new IllegalStateException("Cost consumer leaked tensors");
        }
        report.put("correctness", errors.report()); Reports.write(output.resolve("report.json"), report);
        System.out.println("Accepted training cost profile: " + phase + ", " + provider + ", checkpoint=" + policy);
    }

    private static Map<String, Object> readout(PretrainedFineTuningConsumer.Settings settings, PretrainedFineTuningConsumer.Run run,
                                              Path reference, Map<String, Object> oracle, Probe probe, PretrainedFineTuningConsumer.Errors errors) throws Exception {
        var losses = JsonDocuments.array(JsonDocuments.object(oracle.get("qualification"), "qualification").get("losses"), "losses");
        var samples = new ArrayList<Map<String, Object>>();
        for (int step = 0; step < settings.steps(); step++) {
            if (step == 3) probe.start();
            long start = System.nanoTime(); var result = run.step(settings.accumulation()); long elapsed = System.nanoTime() - start;
            if (step == 3) samples.add(Reports.map("step", step + 1, "synchronized_wall_ns", elapsed,
                    "supervised_tokens", result.training().weight(), "loss", result.training().loss(), "attribution", probe.stop()));
            errors.values(new float[]{((Number) losses.get(step)).floatValue()}, new float[]{(float) result.training().loss()}, false);
            if (step == 0 || step == settings.steps() - 1) errors.snapshot(StateArchive.read(reference.resolve("step-" + (step + 1) + ".nnjr")), run, result.training().loss());
        }
        // The mathematical check is independent of completion timing and covers actual first-step gradients/moments.
        return Reports.map("samples", samples, "diagnostics_only", true,
                "scope", "One synchronized diagnostic update after three ordinary warmups. Every active backend completion is awaited. Buckets attribute this serialized pass, not shares of ordinary overlapped step time; allocator/Java overhead is outside execute buckets.");
    }

    private interface Task { void run() throws Exception; }
    private static Map<String, Object> stage(ExecutionContext context, Probe probe, Task task) throws Exception {
        context.synchronize(); long gc = gcMillis(); probe.start(); long start = System.nanoTime();
        task.run(); context.synchronize(); long elapsed = System.nanoTime() - start;
        return Reports.map("elapsed_ns", elapsed, "gc_millis", gcMillis() - gc, "transfers", probe.stop());
    }
    private static long gcMillis() {
        return ManagementFactory.getGarbageCollectorMXBeans().stream().mapToLong(b -> Math.max(0, b.getCollectionTime())).sum();
    }

    private static Map<String, Object> io(PretrainedFineTuningConsumer.Run run, Path seed, Path output, Probe probe,
                                          PretrainedFineTuningConsumer.Settings settings) throws Exception {
        String hash = Reports.hash(seed); var expected = Checkpoint.read(seed); var context = run.context;
        run.trainer.restore(seed, run.training);
        var samples = new ArrayList<Map<String, Object>>();
        Path serialized = output.resolve("serialized.nnj"), full = output.resolve("full.nnj"), adapter = output.resolve("adapter.nnj");
        for (int iteration = -1; iteration < 3; iteration++) {
            var captured = new StateDict[1]; var state = new org.dynamisengine.nn.training.OptimizerState[1]; var parsed = new Checkpoint.Loaded[1];
            var stages = new LinkedHashMap<String, Object>();
            stages.put("model_capture", stage(context, probe, () -> captured[0] = StateDict.capture(run.model)));
            stages.put("optimizer_capture", stage(context, probe, () -> state[0] = run.optimizer.state()));
            stages.put("archive_write", stage(context, probe, () -> Checkpoint.write(serialized, new Checkpoint.Loaded(captured[0], state[0], expected.metadata()))));
            stages.put("archive_read", stage(context, probe, () -> parsed[0] = Checkpoint.read(serialized)));
            stages.put("state_apply", stage(context, probe, () -> parsed[0].restore(run.model, run.optimizer)));
            stages.put("trainer_restore", stage(context, probe, () -> run.trainer.restore(seed, run.training)));
            stages.put("adapter_save", stage(context, probe, () -> LoraAdapters.save(adapter, run.plan)));
            stages.put("trainer_save", stage(context, probe, () -> run.trainer.save(full, run.training)));
            if (!hash.equals(Reports.hash(serialized)) || !hash.equals(Reports.hash(full))
                    || !settings.document().get("base_fingerprint").equals(LoraAdapters.read(adapter).baseFingerprint())) throw new IllegalStateException("Persistence profile changed portable state");
            if (iteration >= 0) samples.add(Reports.map("iteration", iteration, "stages", stages));
        }
        Files.delete(serialized); Files.delete(full); Files.delete(adapter);
        return Reports.map("samples", samples, "seed_sha256", hash, "checkpoint_bytes", Files.size(seed), "byte_identical_roundtrips", true,
                "scope", "One discarded warmup and three samples. Capture, codec, apply and public Trainer/adapter IO are separate non-additive experiments; warmed filesystem cache, buffered atomic replacement, no fsync durability measurement. Native copies synchronize before stop; GC deltas reported.");
    }

    private static final class Probe {
        final boolean serialized; final int vocabulary, width; boolean active;
        final Map<String, Long> counts = new TreeMap<>(), nanos = new TreeMap<>(), elements = new TreeMap<>();
        Probe(boolean serialized, int vocabulary, int width) { this.serialized = serialized; this.vocabulary = vocabulary; this.width = width; }
        Backend wrap(Backend actual) {
            return (Backend) Proxy.newProxyInstance(Backend.class.getClassLoader(), new Class<?>[]{Backend.class}, (proxy, method, args) -> {
                String bucket = method.getName();
                if (bucket.equals("execute")) bucket = classify((KernelCall) args[0]);
                long start = active ? System.nanoTime() : 0;
                try {
                    Object result = method.invoke(actual, args);
                    if (active) {
                        if (serialized && result instanceof Completion completion) completion.await();
                        if (result instanceof Completion) {
                            counts.merge(bucket, 1L, Long::sum); nanos.merge(bucket, System.nanoTime() - start, Long::sum);
                            if (method.getName().equals("download") || method.getName().equals("upload")) elements.merge(bucket,
                                    (long) java.lang.reflect.Array.getLength(args[1]), Long::sum);
                        }
                    }
                    return result;
                } catch (InvocationTargetException error) { throw error.getCause(); }
            });
        }
        String classify(KernelCall call) {
            if (call.operation() == Operation.MATMUL) {
                Shape first = call.inputs().getFirst().layout().shape(), second = call.inputs().get(1).layout().shape(), output = call.output().layout().shape();
                if (first.rank() == 2 && second.rank() == 2 && output.rank() == 2) {
                    if (first.dimension(1) == width && second.dimension(0) == width && output.dimension(1) == vocabulary) return "readout_forward";
                    if (first.dimension(1) == vocabulary && second.dimension(0) == vocabulary && output.dimension(1) == width) return "readout_input_backward";
                }
            }
            return switch (call.operation()) {
                case CROSS_ENTROPY -> "cross_entropy_forward";
                case CROSS_ENTROPY_BACKWARD -> "cross_entropy_backward";
                default -> "other_execute";
            };
        }
        void start() { counts.clear(); nanos.clear(); elements.clear(); active = true; }
        Map<String, Object> stop() { active = false; return Reports.map("counts", new TreeMap<>(counts), "operation_ns", new TreeMap<>(nanos), "transfer_elements", new TreeMap<>(elements), "serialized", serialized); }
    }
}

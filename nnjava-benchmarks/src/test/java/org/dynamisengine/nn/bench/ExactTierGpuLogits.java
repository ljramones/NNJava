package org.dynamisengine.nn.bench;

import java.nio.file.Path;
import java.util.Map;
import java.util.ServiceLoader;
import org.dynamisengine.nn.backend.BackendProvider;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;
import org.dynamisengine.nn.transformer.InferenceOptions;

/**
 * {@code ExactTierGpuLogits FIXTURES OUT.f32 [--all-tokens]}: the exact tier's GPU logits, one FP32 row per step, as
 * {@link InferenceBenchmark#validate} produces them: provider {@code dynamis-gpu-throughput} on Metal, policy
 * {@code paged-fp16}, the 512-token prompt's prefill (its last row), then a decode of each reference greedy id but the
 * last (40 rows). {@code --all-tokens} also decodes the last greedy id (41 rows; the context capacity grows by one,
 * which changes no arithmetic in reproducible mode). Prints the native dispatch labels of the run. Run with
 * {@code -Ddynamisgpu.reproducible=true} under the shared GPU lock.
 */
public final class ExactTierGpuLogits {
    private ExactTierGpuLogits() {
    }

    public static void main(String[] args) throws Exception {
        if (!Boolean.getBoolean(InferenceBenchmark.REPRODUCIBLE_PROPERTY)) {
            throw new IllegalStateException("the exact tier needs -D" + InferenceBenchmark.REPRODUCIBLE_PROPERTY + "=true");
        }
        Path fixtures = Path.of(args[0]), output = Path.of(args[1]);
        boolean allTokens = args.length > 2 && args[2].equals("--all-tokens");
        Path gguf = fixtures.resolve("fp32-attention/model.gguf");
        var reference = new BenchmarkReference(fixtures.resolve("smollm2-135m"), fixtures.resolve("exact-tier/exact-tier-reference.json"), gguf, true);
        var test = reference.cases.getFirst();
        String provider = "dynamis-gpu-throughput";
        String device = ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get).filter(p -> p.id().equals(provider))
                .flatMap(p -> p.devices().stream()).filter(d -> d.id().startsWith("METAL:")).findFirst().orElseThrow().id();
        float[][] rows = new float[test.generated().length + (allTokens ? 1 : 0)][];
        long started, loaded, finished;
        var diagnostics = new BenchmarkDiagnostics();
        Map<String, Object> observed;
        try (var context = ExecutionContext.create(diagnostics.open(provider, device))) {
            started = System.nanoTime();
            try (var model = GgufLlamaCheckpoint.open(gguf).load(context, reference.capacity + (allTokens ? 1 : 0))) {
                context.synchronize();
                loaded = System.nanoTime();
                model.training(false);
                diagnostics.start();
                try (var session = model.newSession(1, InferenceOptions.pagedFp16());
                     var prompt = context.tensor(test.prompt(), Shape.of(1, test.prompt().length))) {
                    Tensor logits = session.prefill(prompt);
                    try {
                        for (int step = 0; step < rows.length; step++) {
                            try (var row = last(logits)) {
                                rows[step] = row.toFloatArray();
                            }
                            if (step + 1 < rows.length) {
                                try (var token = context.tensor(new int[] {test.generated()[step]}, Shape.of(1, 1))) {
                                    var next = session.decode(token);
                                    logits.close();
                                    logits = next;
                                }
                            }
                        }
                    } finally {
                        logits.close();
                    }
                }
                context.synchronize();
                finished = System.nanoTime();
                observed = diagnostics.stop();
            }
        }
        @SuppressWarnings("unchecked") var executed = (Map<String, Object>) ((Map<String, Object>) observed.get("native")).get("executed");
        executed.forEach((key, count) -> {
            if (key.startsWith("dispatch_label:")) System.out.println(key + " " + count);
        });
        ExactTierCpuTwin.writeRows(output, rows);
        int agree = 0;
        for (int step = 0; step < test.generated().length; step++) if (ExactTierCpuTwin.argmax(rows[step]) == test.generated()[step]) agree++;
        System.out.printf(java.util.Locale.ROOT, "gpu: load %.1f s, trajectory %.2f s (with diagnostics); greedy ids equal to the reference at %d / %d steps; %d rows to %s%n",
                (loaded - started) / 1e9, (finished - loaded) / 1e9, agree, test.generated().length, rows.length, output);
    }

    static Tensor last(Tensor logits) {
        try (var row = Ops.slice(logits, 1, logits.shape().dimension(1) - 1, logits.shape().dimension(1))) {
            return Ops.reshape(row, Shape.of(logits.shape().dimension(2)));
        }
    }
}

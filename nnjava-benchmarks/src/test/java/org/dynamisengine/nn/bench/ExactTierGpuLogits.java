package org.dynamisengine.nn.bench;

import java.lang.reflect.Method;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.dynamisengine.nn.backend.gpu.GpuBackend;
import org.dynamisengine.nn.backend.gpu.GpuMode;
import org.dynamisengine.nn.cpu.Sampler;
import org.dynamisengine.nn.gpu.primitives.DecodeAttention;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.ops.SamplingOptions;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;
import org.dynamisengine.nn.transformer.InferenceOptions;

/**
 * {@code ExactTierGpuLogits FIXTURES OUT_DIR [CASES]}: exact-tier GPU trajectories for the CPU twin's gate
 * ({@link ExactTierCpuTwinTest}), one {@link ExactTierTrajectory} per case. {@code CASES} is a comma-separated list of
 * {@code promptTokens:decodes} (default {@code 512:40}); prompts follow the fixture's policy
 * ({@link ExactTierTrajectory#prompt}), so 512 is the Q4-FP16-LONG prompt itself. Each case loads the fixture GGUF with
 * capacity {@code promptTokens + decodes}, runs policy {@code paged-fp16} on {@code dynamis-gpu-throughput}'s backend
 * ({@code new GpuBackend(device, THROUGHPUT)}, as the provider builds it), prefills, then decodes the GPU's own greedy id
 * ({@code Ops.sample} greedy) {@code decodes} times. Per step it records the dispatch labels and, for C2.4 passes, the
 * plan DecodeAttention computes. {@code -Dnnjava.twin.backend=METAL} (default) or {@code VULKAN}. Run with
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
        String cases = args.length > 2 ? args[2] : "512:40", backend = System.getProperty("nnjava.twin.backend", "METAL");
        Path gguf = fixtures.resolve("fp32-attention/model.gguf");
        var reference = new BenchmarkReference(fixtures.resolve("smollm2-135m"), fixtures.resolve("exact-tier/exact-tier-reference.json"), gguf, true);
        var test = reference.cases.getFirst();
        var trace = new DispatchLabelTrace(backend);
        String kernels = c24Kernels(trace);
        try (var context = ExecutionContext.create(new GpuBackend(trace.device, GpuMode.THROUGHPUT))) {
            for (String spec : cases.split(",")) {
                int length = Integer.parseInt(spec.split(":")[0]), decodes = Integer.parseInt(spec.split(":")[1]);
                int[] prompt = ExactTierTrajectory.prompt(test.prompt(), length), fed = new int[decodes];
                float[][] rows = new float[decodes + 1][];
                var labels = new ArrayList<Map<String, Long>>();
                var plans = new ArrayList<List<String>>();
                long loadStart = System.nanoTime(), prefillNanos, decodeNanos;
                double loadSeconds;
                try (var model = GgufLlamaCheckpoint.open(gguf).load(context, length + decodes)) {
                    context.synchronize();
                    loadSeconds = (System.nanoTime() - loadStart) / 1e9;
                    model.training(false);
                    try (var session = model.newSession(1, InferenceOptions.pagedFp16());
                         var input = context.tensor(prompt, Shape.of(1, length))) {
                        trace.snapshot();
                        long started = System.nanoTime();
                        Tensor logits = session.prefill(input);
                        try {
                            context.synchronize();
                            prefillNanos = System.nanoTime() - started;
                            labels.add(trace.snapshot());
                            plans.add(length <= 16 ? plan(kernels, length, length) : List.of());
                            long decodeStart = System.nanoTime(), hostNanos = 0;
                            for (int step = 0; step <= decodes; step++) {
                                long host = System.nanoTime();
                                try (var row = last(logits); var selected = Ops.sample(row, SamplingOptions.greedy(), step)) {
                                    rows[step] = row.toFloatArray();
                                    int id = selected.toIntArray()[0];
                                    if (id != Sampler.argmax(rows[step], 0, rows[step].length)) {
                                        throw new IllegalStateException("GPU greedy sample differs from the argmax of its logits at step " + step);
                                    }
                                    trace.snapshot();   // the row's slice and sample are not the model's
                                    hostNanos += System.nanoTime() - host;
                                    if (step == decodes) break;
                                    fed[step] = id;
                                    try (var token = Ops.reshape(selected, Shape.of(1, 1))) {
                                        var next = session.decode(token);
                                        logits.close();
                                        logits = next;
                                    }
                                    context.synchronize();
                                    labels.add(trace.snapshot());
                                    plans.add(plan(kernels, length + step + 1, 1));
                                }
                            }
                            decodeNanos = System.nanoTime() - decodeStart - hostNanos;
                        } finally {
                            logits.close();
                        }
                    }
                }
                Boolean referenceIds = Arrays.equals(prompt, test.prompt())
                        ? Arrays.equals(Arrays.copyOf(fed, Math.min(fed.length, test.generated().length)),
                                Arrays.copyOf(test.generated(), Math.min(fed.length, test.generated().length))) : null;
                var metadata = BenchmarkReports.map("schema", 1, "backend", backend, "device", trace.key(),
                        "subgroups", trace.device.capabilities().minSubgroupSize() + ".." + trace.device.capabilities().maxSubgroupSize(),
                        "c24_kernels", kernels, "dynamisgpu_reproducible", true, "policy", "paged-fp16", "prompt_tokens", length,
                        "decodes", decodes, "vocabulary", rows[0].length, "prompt", prompt, "fed", fed, "gpu_ids_equal_reference_ids", referenceIds,
                        "labels", labels, "c24_plan", plans, "load_seconds", loadSeconds, "prefill_seconds", prefillNanos / 1e9,
                        "decode_seconds", decodeNanos / 1e9);
                var trajectory = new ExactTierTrajectory(String.format(java.util.Locale.ROOT, "%s-prompt%04d", backend.toLowerCase(java.util.Locale.ROOT), length),
                        metadata, prompt, fed, rows);
                trajectory.write(output);
                System.out.printf(java.util.Locale.ROOT, "%s: %d rows, prefill %.3f s, %d decodes %.3f s; prefill labels %s; reference ids %s%n",
                        trajectory.name(), rows.length, prefillNanos / 1e9, decodes, decodeNanos / 1e9, labels.getFirst(), referenceIds);
            }
        }
    }

    /** The C2.4 implementation DecodeAttention selects for this device (its package-private kernels()). */
    static String c24Kernels(DispatchLabelTrace trace) throws Exception {
        try (var attention = DecodeAttention.create(trace.device)) {
            Method kernels = DecodeAttention.class.getDeclaredMethod("kernels");
            kernels.setAccessible(true);
            return kernels.invoke(attention).toString();
        }
    }

    /** DecodeAttention's stream dispatches for a pass (its package-private plan and Metal rowsPerGroup). */
    static List<String> plan(String kernels, int keys, int queries) throws Exception {
        Method plan = DecodeAttention.class.getDeclaredMethod("plan", int.class, int.class, int.class, int.class);
        Method rows = DecodeAttention.class.getDeclaredMethod("rowsPerGroup", int.class, int.class, int.class);
        plan.setAccessible(true);
        rows.setAccessible(true);
        int rowsPerGroup = kernels.equals("METAL") ? (int) rows.invoke(null, ExactTierCpuTwin.HEAD_DIM, keys, queries) : 1;
        return ((List<?>) plan.invoke(null, keys, queries, 0, rowsPerGroup)).stream().map(d -> "keys=" + keys + " " + d).toList();
    }

    static Tensor last(Tensor logits) {
        try (var row = Ops.slice(logits, 1, logits.shape().dimension(1) - 1, logits.shape().dimension(1))) {
            return Ops.reshape(row, Shape.of(logits.shape().dimension(2)));
        }
    }
}

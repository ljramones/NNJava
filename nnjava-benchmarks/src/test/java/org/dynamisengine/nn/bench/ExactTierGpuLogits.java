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
import org.dynamisengine.nn.gpu.primitives.AttentionF16;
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
 * ({@link ExactTierGate}), one {@link ExactTierTrajectory} per case. {@code CASES} is a comma-separated list of
 * {@code promptTokens[+appendTokens]:decodes} (default {@code 512:40}); the text follows the fixture's prompt policy
 * ({@link ExactTierTrajectory#prompt}), so 512 is the Q4-FP16-LONG prompt itself, and an append pass takes the text's next
 * tokens in one {@code InferenceSession.decode} of [1, n]. Each case loads the fixture GGUF with capacity for its tokens,
 * runs on {@code dynamis-gpu-throughput}'s backend ({@code new GpuBackend(device, THROUGHPUT)}, as the provider builds
 * it), prefills, runs the append pass if any, then decodes the GPU's own greedy id ({@code Ops.sample} greedy) {@code decodes}
 * times. Per pass it records the dispatch labels and DecodeAttention's C2.4 plan (at most 16 rows) or AttentionF16's flash
 * key ranges (above). {@code -Dnnjava.twin.backend=METAL} (default) or {@code VULKAN}; {@code -Dnnjava.twin.policy=paged-fp16}
 * (default) or {@code paged-fp16-replay} (recorded decode; no append pass). Run with {@code -Ddynamisgpu.reproducible=true}
 * under the shared GPU lock.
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
        String policy = System.getProperty("nnjava.twin.policy", "paged-fp16");
        Path gguf = fixtures.resolve("fp32-attention/model.gguf");
        var reference = new BenchmarkReference(fixtures.resolve("smollm2-135m"), fixtures.resolve("exact-tier/exact-tier-reference.json"), gguf, true);
        var test = reference.cases.getFirst();
        var trace = new DispatchLabelTrace(backend);
        try (var context = ExecutionContext.create(new GpuBackend(trace.device, GpuMode.THROUGHPUT))) {
            var runner = new Runner(context, trace, c24Kernels(trace), backend, gguf, reference.weightDigest);
            for (String spec : cases.split(",")) {
                int[] lengths = lengths(spec);
                runner.trajectory(spec, policy, ExactTierTrajectory.prompt(test.prompt(), lengths[0] + lengths[1]), test.prompt(), test.generated())
                        .write(output);
            }
        }
    }

    /** {@code promptTokens[+appendTokens]:decodes} as {prompt, append, decodes}. */
    static int[] lengths(String spec) {
        String[] parts = spec.split(":"), lengths = parts[0].split("\\+");
        return new int[] {Integer.parseInt(lengths[0]), lengths.length > 1 ? Integer.parseInt(lengths[1]) : 0, Integer.parseInt(parts[1])};
    }

    /** Runs trajectories of one model on one traced device ({@code new GpuBackend(device, THROUGHPUT)}, reproducible mode). */
    record Runner(ExecutionContext context, DispatchLabelTrace trace, String kernels, String backend, Path gguf, String weightDigest) {
        /**
         * The trajectory of {@code spec} under {@code policy}: the first tokens of {@code text} are the prompt, the next
         * the append pass. {@code referencePrompt} and {@code referenceIds} (may be null) are a declared reference's
         * prompt and greedy ids, recorded as whether the GPU's ids equal them.
         */
        ExactTierTrajectory trajectory(String spec, String policy, int[] text, int[] referencePrompt, int[] referenceIds) throws Exception {
            int[] counts = lengths(spec);
            int length = counts[0], appended = counts[1], decodes = counts[2];
            if (appended == 1 || appended > 0 && policy.endsWith("-replay")) throw new IllegalArgumentException("an append pass has 2 or more tokens, without replay: " + spec);
            int[] prompt = Arrays.copyOf(text, length), append = Arrays.copyOfRange(text, length, length + appended), fed = new int[decodes];
            var rows = new ArrayList<float[]>();
            var labels = new ArrayList<Map<String, Long>>();
            var plans = new ArrayList<List<String>>();
            var ranges = new ArrayList<Integer>();
            double loadSeconds, prefillSeconds, appendSeconds = 0, decodeSeconds = 0;
            int recordings, replayRuns;
            long loadStart = System.nanoTime();
            try (var model = GgufLlamaCheckpoint.open(gguf).load(context, length + appended + decodes)) {
                context.synchronize();
                loadSeconds = (System.nanoTime() - loadStart) / 1e9;
                model.training(false);
                var attention = model.definition().block().attention();
                var options = policy.equals("paged-fp16") ? InferenceOptions.pagedFp16()
                        : policy.equals("paged-fp16-replay") ? InferenceOptions.pagedFp16().withRecordedDecode() : null;
                if (options == null) throw new IllegalArgumentException("policy " + policy);
                try (var session = model.newSession(1, options); var input = context.tensor(prompt, Shape.of(1, length))) {
                    trace.snapshot();
                    long started = System.nanoTime();
                    Tensor logits = session.prefill(input);
                    try {
                        context.synchronize();
                        prefillSeconds = (System.nanoTime() - started) / 1e9;
                        int keys = length;
                        pass(trace, kernels, attention.heads(), attention.kvHeads(), length, keys, labels, plans, ranges);
                        rows.add(lastRow(logits, trace));
                        if (appended > 0) {
                            started = System.nanoTime();
                            try (var tokens = context.tensor(append, Shape.of(1, appended))) {
                                var next = session.decode(tokens);
                                logits.close();
                                logits = next;
                            }
                            context.synchronize();
                            appendSeconds = (System.nanoTime() - started) / 1e9;
                            keys += appended;
                            pass(trace, kernels, attention.heads(), attention.kvHeads(), appended, keys, labels, plans, ranges);
                            float[] all = logits.toFloatArray();
                            int vocabulary = all.length / appended;
                            for (int r = 0; r < appended; r++) rows.add(Arrays.copyOfRange(all, r * vocabulary, (r + 1) * vocabulary));
                            trace.snapshot();
                        }
                        for (int step = 0; step < decodes; step++) {
                            float[] previous = rows.getLast();
                            try (var row = last(logits); var selected = Ops.sample(row, SamplingOptions.greedy(), rows.size() - 1)) {
                                int id = selected.toIntArray()[0];
                                if (id != Sampler.argmax(previous, 0, previous.length)) {
                                    throw new IllegalStateException("GPU greedy sample differs from the argmax of its logits at row " + (rows.size() - 1));
                                }
                                fed[step] = id;
                                trace.snapshot();   // the row's slice and sample are not the model's
                                started = System.nanoTime();
                                try (var token = Ops.reshape(selected, Shape.of(1, 1))) {
                                    var next = session.decode(token);
                                    logits.close();
                                    logits = next;
                                }
                                context.synchronize();
                                decodeSeconds += (System.nanoTime() - started) / 1e9;
                            }
                            keys++;
                            pass(trace, kernels, attention.heads(), attention.kvHeads(), 1, keys, labels, plans, ranges);
                            rows.add(lastRow(logits, trace));
                        }
                    } finally {
                        logits.close();
                    }
                    recordings = session.replayStats().recordings();
                    replayRuns = session.replayStats().runs();
                }
            }
            Boolean sameIds = referencePrompt != null && Arrays.equals(prompt, referencePrompt) && appended == 0
                    ? Arrays.equals(Arrays.copyOf(fed, Math.min(fed.length, referenceIds.length)),
                            Arrays.copyOf(referenceIds, Math.min(fed.length, referenceIds.length))) : null;
            var metadata = BenchmarkReports.map("schema", 2, "backend", backend, "device", trace.key(),
                    "subgroups", trace.device.capabilities().minSubgroupSize() + ".." + trace.device.capabilities().maxSubgroupSize(),
                    "c24_kernels", kernels, "dynamisgpu_reproducible", true, "policy", policy, "gguf_sha256", weightDigest,
                    "prompt_tokens", length, "append_tokens", appended, "decodes", decodes, "vocabulary", rows.getFirst().length,
                    "prompt", prompt, "append", append, "fed", fed, "gpu_ids_equal_reference_ids", sameIds,
                    "labels", labels, "c24_plan", plans, "flash_ranges", ranges, "recordings", recordings, "replay_runs", replayRuns,
                    "load_seconds", loadSeconds,
                    "prefill_seconds", prefillSeconds, "append_seconds", appendSeconds, "decode_seconds", decodeSeconds);
            String name = String.format(java.util.Locale.ROOT, "%s-prompt%04d%s%s", backend.toLowerCase(java.util.Locale.ROOT), length,
                    appended > 0 ? String.format(java.util.Locale.ROOT, "-append%02d", appended) : "", policy.endsWith("-replay") ? "-replay" : "");
            var trajectory = new ExactTierTrajectory(name, metadata, prompt, append, fed, rows.toArray(float[][]::new));
            System.out.printf(java.util.Locale.ROOT, "%s: %d rows, prefill %.3f s%s, %d decodes %.3f s; prefill labels %s; reference ids %s%n",
                    trajectory.name(), rows.size(), prefillSeconds, appended > 0 ? String.format(java.util.Locale.ROOT, ", append %.3f s", appendSeconds) : "",
                    decodes, decodeSeconds, labels.getFirst(), sameIds);
            return trajectory;
        }
    }


    /** The pass just run: its dispatch labels, and its C2.4 plan (at most 16 rows) or flash key ranges (above). */
    private static void pass(DispatchLabelTrace trace, String kernels, int heads, int kvHeads, int rows, int keys, List<Map<String, Long>> labels,
            List<List<String>> plans, List<Integer> ranges) throws Exception {
        labels.add(trace.snapshot());
        plans.add(rows <= ExactTierCpuTwin.SKINNY_MAX_M ? plan(kernels, keys, rows) : List.of());
        ranges.add(rows <= ExactTierCpuTwin.SKINNY_MAX_M ? 0 : flashRanges(heads, kvHeads, rows, keys));
    }

    private static float[] lastRow(Tensor logits, DispatchLabelTrace trace) {
        try (var row = last(logits)) {
            float[] values = row.toFloatArray();
            trace.snapshot();
            return values;
        }
    }

    /** The key ranges AttentionF16's flash takes for GpuPagedAttention's shape (its package-private split). */
    static int flashRanges(int heads, int kvHeads, int queries, int keys) throws Exception {
        var shape = new AttentionF16.Shape(heads, queries, keys, ExactTierCpuTwin.HEAD_DIM, (float) (1 / Math.sqrt(ExactTierCpuTwin.HEAD_DIM)),
                queries > 1, kvHeads, keys);
        Method split = AttentionF16.class.getDeclaredMethod("split", AttentionF16.Shape.class, boolean.class);
        split.setAccessible(true);
        return ((int[]) split.invoke(null, shape, false))[0];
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

package org.dynamisengine.nn.bench;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import org.dynamisengine.gpu.api.compute.GpuCapabilities;
import org.dynamisengine.nn.backend.gpu.GpuBackend;
import org.dynamisengine.nn.backend.gpu.GpuMode;
import org.dynamisengine.nn.gpu.primitives.GgufBlocks;
import org.dynamisengine.nn.gpu.primitives.QuantizedMatrix;
import org.dynamisengine.nn.runtime.ExecutionContext;

/**
 * The exact tier's twin gate without fixtures, for CI's GPU jobs (lavapipe, Metal, MoltenVK): a synthetic Llama with
 * SmolLM2's attention geometry (head dimension 64, three query heads per KV head), Q4_0 matrices, a tied Q4_0 embedding
 * and F32 norms, written as GGUF; {@link ExactTierGpuLogits.Runner} takes its trajectories on the device in reproducible
 * mode and {@link ExactTierGate} decides, as for the fixtures. The default cases cover C2.4 multi-row and single-row
 * passes, the flash with one and several key ranges, append passes of 8 rows (Metal's two-row groups) and 17 rows (the
 * flash after a context) past 1,024 keys, and C2.4's NSG 1 to 2 at 2,049 keys during decode.
 * <p>
 * {@code ExactTierSyntheticGate OUT_DIR [CASES]} with {@code -Ddynamisgpu.reproducible=true} and
 * {@code -Dnnjava.twin.backend=METAL|VULKAN}. Writes {@code OUT_DIR/exact-tier-twin.json}. Exits 0 when every trajectory
 * passed, 1 when one did not, and 2, without a result, when the device cannot run the exact tier: C2.4 is defined with
 * fused multiply-adds, so a device without {@code FUSED_FMA} refuses reproducible paged attention.
 */
public final class ExactTierSyntheticGate {
    static final int WIDTH = 192, HEADS = 3, KV_HEADS = 1, HIDDEN = 512, LAYERS = 2, VOCAB = 256, CONTEXT = 4096;
    static final String CASES = "16:4,17:4,300:4,1100+8:4,1100+17:2,2044:8";

    private ExactTierSyntheticGate() {
    }

    public static void main(String[] args) throws Exception {
        if (!Boolean.getBoolean(InferenceBenchmark.REPRODUCIBLE_PROPERTY)) {
            throw new IllegalStateException("the exact tier needs -D" + InferenceBenchmark.REPRODUCIBLE_PROPERTY + "=true");
        }
        Path output = Path.of(args[0]), dumps = output.resolve("dumps");
        String cases = args.length > 1 ? args[1] : CASES, backend = System.getProperty("nnjava.twin.backend", "METAL");
        Files.createDirectories(dumps);
        Path gguf = write(output.resolve("synthetic-llama-q4_0.gguf"), 20261212);
        var trace = new DispatchLabelTrace(backend);
        var features = trace.device.capabilities().shaderFeatures();
        System.out.println("device " + trace.key() + ": subgroups " + trace.device.capabilities().minSubgroupSize() + ".."
                + trace.device.capabilities().maxSubgroupSize() + ", FUSED_FMA " + features.contains(GpuCapabilities.FUSED_FMA));
        if (!features.contains(GpuCapabilities.FUSED_FMA)) {
            System.err.println("exact tier unavailable on " + trace.key() + ": no FUSED_FMA (C2.4 is defined with fused multiply-adds); "
                    + "the twin gate did not run and wrote no result");
            System.exit(2);
        }
        String digest = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(gguf)));
        var random = new SplittableRandom(7);
        int[] text = new int[CONTEXT];
        for (int i = 0; i < text.length; i++) text[i] = random.nextInt(VOCAB);
        try (var context = ExecutionContext.create(new GpuBackend(trace.device, GpuMode.THROUGHPUT))) {
            var runner = new ExactTierGpuLogits.Runner(context, trace, ExactTierGpuLogits.c24Kernels(trace), backend, gguf, digest);
            for (String spec : cases.split(",")) runner.trajectory(spec, "paged-fp16", text, null, null).write(dumps);
        }
        System.exit(ExactTierGate.decide(gguf, output.resolve("exact-tier-twin.json"), List.of(dumps)) ? 0 : 1);
    }

    /** A synthetic Llama GGUF v3 (tied embeddings) with {@code seed}'s weights, as GgufLlamaCheckpoint reads it. */
    static Path write(Path path, long seed) throws Exception {
        var random = new SplittableRandom(seed);
        var tensors = new LinkedHashMap<String, Object>();   // name -> float[] (F32 vector) or Q4 matrix
        tensors.put("token_embd.weight", q4(random, VOCAB, WIDTH, .5));
        tensors.put("output_norm.weight", norm(random));
        for (int b = 0; b < LAYERS; b++) {
            String p = "blk." + b + ".";
            tensors.put(p + "attn_norm.weight", norm(random));
            tensors.put(p + "ffn_norm.weight", norm(random));
            tensors.put(p + "attn_q.weight", q4(random, WIDTH, WIDTH, 1 / Math.sqrt(WIDTH)));
            tensors.put(p + "attn_k.weight", q4(random, KV_HEADS * 64, WIDTH, 1 / Math.sqrt(WIDTH)));
            tensors.put(p + "attn_v.weight", q4(random, KV_HEADS * 64, WIDTH, 1 / Math.sqrt(WIDTH)));
            tensors.put(p + "attn_output.weight", q4(random, WIDTH, WIDTH, 1 / Math.sqrt(WIDTH)));
            tensors.put(p + "ffn_gate.weight", q4(random, HIDDEN, WIDTH, 1 / Math.sqrt(WIDTH)));
            tensors.put(p + "ffn_up.weight", q4(random, HIDDEN, WIDTH, 1 / Math.sqrt(WIDTH)));
            tensors.put(p + "ffn_down.weight", q4(random, WIDTH, HIDDEN, 1 / Math.sqrt(HIDDEN)));
        }
        var metadata = new LinkedHashMap<String, Object>();
        metadata.put("general.architecture", "llama");
        metadata.put("llama.block_count", LAYERS);
        metadata.put("llama.embedding_length", WIDTH);
        metadata.put("llama.feed_forward_length", HIDDEN);
        metadata.put("llama.attention.head_count", HEADS);
        metadata.put("llama.attention.head_count_kv", KV_HEADS);
        metadata.put("llama.context_length", CONTEXT);
        metadata.put("llama.rope.freq_base", 100_000f);
        metadata.put("llama.attention.layer_norm_rms_epsilon", 1e-5f);
        return writeGguf(path, metadata, tensors);
    }

    record Q4(int rows, int cols, byte[] ggml) { }

    private static Q4 q4(SplittableRandom random, int rows, int cols, double scale) {
        var matrix = new QuantizedMatrix(QuantizedMatrix.Format.Q4, 32, rows, cols);
        float[] values = new float[rows * cols];
        for (int i = 0; i < values.length; i++) values[i] = (float) (random.nextGaussian() * scale);
        return new Q4(rows, cols, GgufBlocks.toGgml(matrix, matrix.quantize(values)));
    }

    private static float[] norm(SplittableRandom random) {
        float[] values = new float[WIDTH];
        for (int i = 0; i < values.length; i++) values[i] = 1f + .1f * (float) (random.nextDouble() - .5);
        return values;
    }

    private static Path writeGguf(Path path, Map<String, Object> metadata, Map<String, Object> tensors) throws Exception {
        var out = new ByteArrayOutputStream();
        i32(out, 0x46554747);
        i32(out, 3);
        i64(out, tensors.size());
        i64(out, metadata.size());
        for (var kv : metadata.entrySet()) {
            string(out, kv.getKey());
            switch (kv.getValue()) {
                case String s -> { i32(out, 8); string(out, s); }
                case Integer v -> { i32(out, 4); i32(out, v); }
                case Float v -> { i32(out, 6); i32(out, Float.floatToRawIntBits(v)); }
                default -> throw new IllegalArgumentException(kv.getKey());
            }
        }
        long offset = 0;
        var blobs = new java.util.ArrayList<byte[]>();
        for (var entry : tensors.entrySet()) {
            string(out, entry.getKey());
            byte[] blob;
            if (entry.getValue() instanceof Q4 q) {
                i32(out, 2);
                i64(out, q.cols());   // GGUF lists the fastest-varying dimension first
                i64(out, q.rows());
                i32(out, 2);   // Q4_0
                blob = q.ggml();
            } else {
                float[] values = (float[]) entry.getValue();
                i32(out, 1);
                i64(out, values.length);
                i32(out, 0);   // F32
                var bytes = ByteBuffer.allocate(4 * values.length).order(ByteOrder.LITTLE_ENDIAN);
                bytes.asFloatBuffer().put(values);
                blob = bytes.array();
            }
            i64(out, offset);
            blobs.add(blob);
            offset += (blob.length + 31) / 32 * 32;
        }
        while (out.size() % 32 != 0) out.write(0);
        for (byte[] blob : blobs) {
            out.writeBytes(blob);
            while (out.size() % 32 != 0) out.write(0);
        }
        Files.write(path, out.toByteArray());
        return path;
    }

    private static void string(ByteArrayOutputStream output, String value) {
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        i64(output, bytes.length);
        output.writeBytes(bytes);
    }

    private static void i32(ByteArrayOutputStream output, int value) {
        output.writeBytes(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(value).array());
    }

    private static void i64(ByteArrayOutputStream output, long value) {
        output.writeBytes(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(value).array());
    }
}

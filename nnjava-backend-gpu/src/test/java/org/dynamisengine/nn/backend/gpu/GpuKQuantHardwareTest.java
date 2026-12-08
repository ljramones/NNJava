package org.dynamisengine.nn.backend.gpu;

import static org.dynamisengine.nn.backend.gpu.GpuHardwareTest.device;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.dynamisengine.nn.backend.QuantizedWeightState;
import org.dynamisengine.nn.gpu.primitives.GgufBlocks;
import org.dynamisengine.nn.gpu.primitives.QuantizedMatrix;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.pretrained.WeightLoadLimits;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;

/** Q4_K and Q6_K frozen weights, retained GGML blocks, and a Llama 3.1-style K-quant GGUF on the GPU backend. */
@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
class GpuKQuantHardwareTest {
    @TempDir
    Path directory;

    private static float[] pattern(int rows, int cols, int salt) {
        float[] values = new float[rows * cols];
        for (int i = 0; i < values.length; i++) {
            // Weight-like magnitudes: quantized projections round activations to FP16, so they must stay in its range.
            values[i] = (float) Math.sin(i * .37 + salt) * (.04f + .02f * ((i / cols) % 5));
        }
        return values;
    }

    private record Encoded(QuantizedMatrix matrix, byte[] packed, byte[] ggml, int ggmlType) { }

    private static Encoded encode(QuantizedMatrix.Format format, int rows, int cols, int salt) {
        var matrix = new QuantizedMatrix(format, 256, rows, cols);
        byte[] packed = matrix.quantize(pattern(rows, cols, salt));
        return new Encoded(matrix, packed, GgufBlocks.toGgml(matrix, packed), format == QuantizedMatrix.Format.Q4K ? 12 : 14);
    }

    @Test
    void kQuantWeightsProjectGatherAndRetainTheirOriginalBlocks() {
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        try (var context = ExecutionContext.create(backend)) {
            for (var format : List.of(QuantizedMatrix.Format.Q4K, QuantizedMatrix.Format.Q6K)) {
                var e = encode(format, 5, 512, format.ordinal());
                var spec = new QuantizedWeightState.Spec(format == QuantizedMatrix.Format.Q4K
                        ? QuantizedWeightState.Format.Q4_K : QuantizedWeightState.Format.Q6_K, 5, 512);
                assertEquals(e.ggml().length, spec.sourceBytes());
                assertEquals(e.matrix().bytes(), context.quantizedWeightBytes(spec));
                try (var retained = context.quantizedWeights(spec, MemorySegment.ofArray(e.ggml()), true);
                     var plain = context.quantizedWeights(spec, MemorySegment.ofArray(e.ggml()))) {
                    assertTrue(retained.retainsEncodedBlocks());
                    assertArrayEquals(e.ggml(), retained.encodedBlocks().toArray(ValueLayout.JAVA_BYTE));
                    assertFalse(plain.retainsEncodedBlocks());
                    assertThrows(IllegalStateException.class, plain::encodedBlocks);
                    for (int m : new int[]{1, 17}) {
                        float[] activations = pattern(m, 512, 9);
                        float[] expected = new float[m * 5];
                        for (int r = 0; r < m; r++)
                            for (int o = 0; o < 5; o++) {
                                double sum = 0;
                                for (int c = 0; c < 512; c++) {
                                    sum += Float.float16ToFloat(Float.floatToFloat16(activations[r * 512 + c])) * e.matrix().value(e.packed(), o, c);
                                }
                                expected[r * 5 + o] = (float) sum;
                            }
                        try (var input = context.tensor(activations, Shape.of(m, 512)); var y = retained.project(input)) {
                            float[] actual = y.toFloatArray();
                            for (int i = 0; i < expected.length; i++) {
                                assertEquals(expected[i], actual[i], 2e-3 + 2e-3 * Math.abs(expected[i]), format + " m=" + m + " output " + i);
                            }
                        }
                    }
                    try (var ids = context.tensor(new int[]{4, 0, 4}, Shape.of(3)); var rows = retained.gather(ids)) {
                        float[] actual = rows.toFloatArray();
                        int[] order = {4, 0, 4};
                        for (int r = 0; r < 3; r++)
                            for (int c = 0; c < 512; c++) {
                                assertEquals(e.matrix().value(e.packed(), order[r], c), actual[r * 512 + c], format + " gather");
                            }
                    }
                }
            }
            context.synchronize();
            assertEquals(0, backend.liveInferenceResources());
        }
    }

    private static final int WIDTH = 256, HEADS = 2, KV_HEADS = 1, HEAD_DIM = WIDTH / HEADS, HIDDEN = 512, VOCAB = 24;

    @Test
    void llama31KQuantGgufLoadsWithFactorsRetainsBlocksAndMatchesTheFp32Weights() throws Exception {
        var encoded = new LinkedHashMap<String, Encoded>();
        encoded.put("token_embd.weight", encode(QuantizedMatrix.Format.Q4K, VOCAB, WIDTH, 1));
        encoded.put("output.weight", encode(QuantizedMatrix.Format.Q6K, VOCAB, WIDTH, 2));
        encoded.put("blk.0.attn_q.weight", encode(QuantizedMatrix.Format.Q4K, WIDTH, WIDTH, 3));
        encoded.put("blk.0.attn_k.weight", encode(QuantizedMatrix.Format.Q4K, KV_HEADS * HEAD_DIM, WIDTH, 4));
        encoded.put("blk.0.attn_v.weight", encode(QuantizedMatrix.Format.Q6K, KV_HEADS * HEAD_DIM, WIDTH, 5));
        encoded.put("blk.0.attn_output.weight", encode(QuantizedMatrix.Format.Q4K, WIDTH, WIDTH, 6));
        encoded.put("blk.0.ffn_gate.weight", encode(QuantizedMatrix.Format.Q4K, HIDDEN, WIDTH, 7));
        encoded.put("blk.0.ffn_up.weight", encode(QuantizedMatrix.Format.Q4K, HIDDEN, WIDTH, 8));
        encoded.put("blk.0.ffn_down.weight", encode(QuantizedMatrix.Format.Q6K, WIDTH, HIDDEN, 9));
        float[] factors = new float[HEAD_DIM / 2];
        for (int i = 0; i < factors.length; i++) {
            factors[i] = i < 40 ? 1f : 1f + (i - 40) * .25f;
        }
        Path quantized = write("kquant.gguf", encoded, factors, false);
        Path floating = write("fp32.gguf", encoded, factors, true);

        var checkpoint = GgufLlamaCheckpoint.open(quantized);
        assertEquals(HEAD_DIM / 2, checkpoint.configuration().rotaryFrequencyFactors().size());
        assertEquals("gpt2", checkpoint.tokenizerMetadata().get("tokenizer.ggml.model"));
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        var limits = new WeightLoadLimits(Long.MAX_VALUE, Integer.MAX_VALUE);
        int[] ids = {3, 17, 9, 22, 1, 5};
        float[] gpuLogits;
        try (var context = ExecutionContext.create(backend);
             var model = checkpoint.load(context, 16, limits, true)) {
            Map<String, org.dynamisengine.nn.runtime.QuantizedWeights> frozen = model.namedFrozenWeights();
            assertEquals(Set.of("embedding.weight", "output.weight", "block0.attention.query.weight", "block0.attention.key.weight",
                    "block0.attention.value.weight", "block0.attention.output.weight", "block0.feedForward.gate.weight",
                    "block0.feedForward.up.weight", "block0.feedForward.down.weight"), frozen.keySet());
            assertArrayEquals(encoded.get("blk.0.ffn_down.weight").ggml(), bytes(frozen.get("block0.feedForward.down.weight")));
            assertArrayEquals(encoded.get("output.weight").ggml(), bytes(frozen.get("output.weight")));
            assertArrayEquals(splitHalf(encoded.get("blk.0.attn_q.weight").ggml(), HEADS), bytes(frozen.get("block0.attention.query.weight")));
            assertArrayEquals(splitHalf(encoded.get("blk.0.attn_k.weight").ggml(), KV_HEADS), bytes(frozen.get("block0.attention.key.weight")));
            try (var tokens = context.tensor(ids, Shape.of(1, ids.length)); var logits = model.forward(tokens)) {
                gpuLogits = logits.toFloatArray();
            }
        }
        try (var cpu = ExecutionContext.cpu(); var model = GgufLlamaCheckpoint.open(floating).load(cpu, 16);
             var tokens = cpu.tensor(ids, Shape.of(1, ids.length)); var logits = model.forward(tokens)) {
            float[] expected = logits.toFloatArray();
            assertEquals(expected.length, gpuLogits.length);
            for (int i = 0; i < expected.length; i++) {
                assertEquals(expected[i], gpuLogits[i], .02 + .01 * Math.abs(expected[i]), "logit " + i);
            }
        }
    }

    private static byte[] bytes(org.dynamisengine.nn.runtime.QuantizedWeights weights) {
        return weights.encodedBlocks().toArray(ValueLayout.JAVA_BYTE);
    }

    /** GGUF interleaved rotary rows to NNJava's split halves, whole rows (as GgufLlamaCheckpoint imports them). */
    private static byte[] splitHalf(byte[] ggml, int heads) {
        int rows = heads * HEAD_DIM, rowBytes = ggml.length / rows, half = HEAD_DIM / 2;
        byte[] out = new byte[ggml.length];
        for (int head = 0; head < heads; head++)
            for (int part = 0; part < 2; part++)
                for (int i = 0; i < half; i++) {
                    System.arraycopy(ggml, (head * HEAD_DIM + 2 * i + part) * rowBytes, out, (head * HEAD_DIM + part * half + i) * rowBytes, rowBytes);
                }
        return out;
    }

    private Path write(String name, Map<String, Encoded> matrices, float[] factors, boolean dequantize) throws IOException {
        var tensors = new LinkedHashMap<String, Object[]>(); // name -> {long[] shape, int type, byte[] data}
        for (var entry : matrices.entrySet()) {
            var e = entry.getValue();
            long[] shape = {e.matrix().rows(), e.matrix().cols()};
            if (dequantize) {
                float[] values = new float[e.matrix().rows() * e.matrix().cols()];
                for (int r = 0; r < e.matrix().rows(); r++)
                    for (int c = 0; c < e.matrix().cols(); c++) {
                        values[r * e.matrix().cols() + c] = e.matrix().value(e.packed(), r, c);
                    }
                tensors.put(entry.getKey(), new Object[]{shape, 0, f32(values)});
            } else {
                tensors.put(entry.getKey(), new Object[]{shape, e.ggmlType(), e.ggml()});
            }
        }
        float[] norm = new float[WIDTH];
        java.util.Arrays.fill(norm, 1f);
        for (String n : List.of("output_norm.weight", "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight")) {
            tensors.put(n, new Object[]{new long[]{WIDTH}, 0, f32(norm)});
        }
        tensors.put("rope_freqs.weight", new Object[]{new long[]{factors.length}, 0, f32(factors)});
        var metadata = new LinkedHashMap<String, Object>();
        metadata.put("general.architecture", "llama");
        metadata.put("llama.block_count", 1);
        metadata.put("llama.embedding_length", WIDTH);
        metadata.put("llama.feed_forward_length", HIDDEN);
        metadata.put("llama.attention.head_count", HEADS);
        metadata.put("llama.attention.head_count_kv", KV_HEADS);
        metadata.put("llama.context_length", 64);
        metadata.put("llama.rope.freq_base", 500_000f);
        metadata.put("llama.attention.layer_norm_rms_epsilon", 1e-5f);
        metadata.put("tokenizer.ggml.model", "gpt2");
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
        var blobs = new ArrayList<byte[]>();
        for (var entry : tensors.entrySet()) {
            long[] shape = (long[]) entry.getValue()[0];
            byte[] data = (byte[]) entry.getValue()[2];
            string(out, entry.getKey());
            i32(out, shape.length);
            for (int d = shape.length - 1; d >= 0; d--) {
                i64(out, shape[d]);
            }
            i32(out, (Integer) entry.getValue()[1]);
            i64(out, offset);
            blobs.add(data);
            offset += (data.length + 31) / 32 * 32;
        }
        while (out.size() % 32 != 0) {
            out.write(0);
        }
        for (byte[] blob : blobs) {
            out.writeBytes(blob);
            while (out.size() % 32 != 0) {
                out.write(0);
            }
        }
        Path path = directory.resolve(name);
        Files.write(path, out.toByteArray());
        return path;
    }

    private static byte[] f32(float[] values) {
        var buffer = ByteBuffer.allocate(4 * values.length).order(ByteOrder.LITTLE_ENDIAN);
        buffer.asFloatBuffer().put(values);
        return buffer.array();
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

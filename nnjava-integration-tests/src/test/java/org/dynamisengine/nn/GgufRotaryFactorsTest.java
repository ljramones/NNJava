package org.dynamisengine.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;

import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** Llama 3.1 rope_freqs.weight in GGUF becomes the configuration's rotary frequency factors. */
class GgufRotaryFactorsTest {
    private static final int VOCAB = 16, WIDTH = 8, HEADS = 2, KV_HEADS = 1, HIDDEN = 16, HEAD_DIM = WIDTH / HEADS;

    @TempDir
    Path directory;

    @Test
    void ropeFrequenciesBecomeConfigurationFactorsAndChangeTheModel() throws Exception {
        float[] factors = {1f, 6.5f};
        var scaled = GgufLlamaCheckpoint.open(write("scaled.gguf", factors));
        var plain = GgufLlamaCheckpoint.open(write("plain.gguf", null));
        assertEquals(List.of(1f, 6.5f), scaled.configuration().rotaryFrequencyFactors());
        assertTrue(plain.configuration().rotaryFrequencyFactors().isEmpty());
        try (var c = ExecutionContext.cpu(); var tokens = c.tensor(new int[]{3, 1, 4, 1, 5, 9}, Shape.of(1, 6));
             var a = scaled.load(c, 8); var b = plain.load(c, 8); var ya = a.forward(tokens); var yb = b.forward(tokens)) {
            float[] scaledLogits = ya.toFloatArray(), plainLogits = yb.toFloatArray();
            assertTrue(Arrays.stream(box(scaledLogits)).allMatch(Float::isFinite));
            assertFalse(Arrays.equals(scaledLogits, plainLogits));
        }
        assertTrue(scaled.storagePlan() != null); // rope_freqs is configuration, accounted as an ignored source tensor
    }

    @Test
    void unitFactorsLoadToTheSameLogitsAsNoFactors() throws Exception {
        var unit = GgufLlamaCheckpoint.open(write("unit.gguf", new float[]{1f, 1f}));
        var plain = GgufLlamaCheckpoint.open(write("plain.gguf", null));
        try (var c = ExecutionContext.cpu(); var tokens = c.tensor(new int[]{2, 7, 1, 8}, Shape.of(1, 4));
             var a = unit.load(c, 8); var b = plain.load(c, 8); var ya = a.forward(tokens); var yb = b.forward(tokens)) {
            assertArrayEquals(yb.toFloatArray(), ya.toFloatArray());
        }
    }

    @Test
    void rejectsMalformedRopeFrequencies() throws Exception {
        assertThrows(IOException.class, () -> GgufLlamaCheckpoint.open(write("count.gguf", new float[]{1f, 2f, 3f})));
        assertThrows(IOException.class, () -> GgufLlamaCheckpoint.open(write("zero.gguf", new float[]{1f, 0f})));
    }

    private static Float[] box(float[] values) {
        var boxed = new Float[values.length];
        for (int i = 0; i < values.length; i++) {
            boxed[i] = values[i];
        }
        return boxed;
    }

    /** A one-block F32 Llama GGUF; {@code factors} adds rope_freqs.weight. */
    private Path write(String name, float[] factors) throws IOException {
        var random = new SplittableRandom(11);
        var tensors = new LinkedHashMap<String, long[]>();
        tensors.put("token_embd.weight", new long[]{VOCAB, WIDTH});
        tensors.put("output_norm.weight", new long[]{WIDTH});
        tensors.put("output.weight", new long[]{VOCAB, WIDTH});
        String b = "blk.0.";
        tensors.put(b + "attn_norm.weight", new long[]{WIDTH});
        tensors.put(b + "ffn_norm.weight", new long[]{WIDTH});
        tensors.put(b + "attn_q.weight", new long[]{WIDTH, WIDTH});
        tensors.put(b + "attn_k.weight", new long[]{KV_HEADS * HEAD_DIM, WIDTH});
        tensors.put(b + "attn_v.weight", new long[]{KV_HEADS * HEAD_DIM, WIDTH});
        tensors.put(b + "attn_output.weight", new long[]{WIDTH, WIDTH});
        tensors.put(b + "ffn_gate.weight", new long[]{HIDDEN, WIDTH});
        tensors.put(b + "ffn_up.weight", new long[]{HIDDEN, WIDTH});
        tensors.put(b + "ffn_down.weight", new long[]{WIDTH, HIDDEN});
        var data = new LinkedHashMap<String, float[]>();
        for (var entry : tensors.entrySet()) {
            long elements = Arrays.stream(entry.getValue()).reduce(1, Math::multiplyExact);
            float[] values = new float[Math.toIntExact(elements)];
            boolean norm = entry.getKey().endsWith("norm.weight");
            for (int i = 0; i < values.length; i++) {
                values[i] = norm ? 1f + .1f * (float) random.nextDouble() : (float) (random.nextDouble() - .5) * .6f;
            }
            data.put(entry.getKey(), values);
        }
        if (factors != null) {
            tensors.put("rope_freqs.weight", new long[]{factors.length});
            data.put("rope_freqs.weight", factors);
        }
        var metadata = new LinkedHashMap<String, Object>();
        metadata.put("general.architecture", "llama");
        metadata.put("llama.block_count", 1);
        metadata.put("llama.embedding_length", WIDTH);
        metadata.put("llama.feed_forward_length", HIDDEN);
        metadata.put("llama.attention.head_count", HEADS);
        metadata.put("llama.attention.head_count_kv", KV_HEADS);
        metadata.put("llama.context_length", 16);
        metadata.put("llama.rope.freq_base", 500_000f);
        metadata.put("llama.attention.layer_norm_rms_epsilon", 1e-5f);
        return writeGguf(directory.resolve(name), metadata, tensors, data);
    }

    static Path writeGguf(Path path, Map<String, Object> metadata, Map<String, long[]> shapes, Map<String, float[]> data) throws IOException {
        var out = new ByteArrayOutputStream();
        i32(out, 0x46554747);
        i32(out, 3);
        i64(out, shapes.size());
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
        for (var entry : shapes.entrySet()) {
            long[] shape = entry.getValue();
            string(out, entry.getKey());
            i32(out, shape.length);
            for (int d = shape.length - 1; d >= 0; d--) {
                i64(out, shape[d]); // GGUF lists the fastest-varying dimension first
            }
            i32(out, 0); // F32
            i64(out, offset);
            float[] values = data.get(entry.getKey());
            var bytes = ByteBuffer.allocate(4 * values.length).order(ByteOrder.LITTLE_ENDIAN);
            bytes.asFloatBuffer().put(values);
            blobs.add(bytes.array());
            offset += (bytes.capacity() + 31) / 32 * 32;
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

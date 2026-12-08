package org.dynamisengine.nn.backend.gpu;

import static org.dynamisengine.nn.backend.gpu.GpuHardwareTest.device;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

import org.dynamisengine.nn.formats.Gguf;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.pretrained.WeightLoadLimits;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

/**
 * The Llama 3.1 8B Instruct Q4_K_M checkpoint through NNJava on the GPU: configuration, retained GGML blocks and
 * logits against llama.cpp. Requires {@code -Dnnjava.test.gguf=...} and, for the logit check,
 * {@code -Dnnjava.test.llama31.references=DIR} holding {@code tokens.csv} and {@code logits-{0,63,64}.f32}.
 */
@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
@EnabledIfSystemProperty(named = "nnjava.test.gguf", matches = ".+")
class GpuLlama31CheckpointHardwareTest {
    private static final int VOCAB = 128_256;

    @Test
    void llama31CheckpointLoadsWithFactorsRetainedBlocksAndLlamaCppLogits() throws Exception {
        Path gguf = Path.of(System.getProperty("nnjava.test.gguf"));
        var checkpoint = GgufLlamaCheckpoint.open(gguf);
        var config = checkpoint.configuration();
        assertEquals(List.of(VOCAB, 4096, 32, 32, 8, 14_336), List.of(config.vocabularySize(), config.modelWidth(), config.blockCount(),
                config.queryHeads(), config.keyValueHeads(), config.hiddenWidth()));
        assertEquals(64, config.rotaryFrequencyFactors().size());
        assertEquals(VOCAB, ((List<?>) checkpoint.tokenizerMetadata().get("tokenizer.ggml.tokens")).size());

        String references = System.getProperty("nnjava.test.llama31.references");
        int[] ids = references == null
                ? new int[]{128000, 791, 7928, 11841, 304, 1057, 13238, 1887, 374} // "The largest planet in our solar system is"
                : tokens(Path.of(references, "tokens.csv"), 65);
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        try (var context = ExecutionContext.create(backend);
             var model = checkpoint.load(context, 128, new WeightLoadLimits(Long.MAX_VALUE, Integer.MAX_VALUE), true);
             var file = Gguf.open(gguf)) {
            var frozen = model.namedFrozenWeights();
            assertEquals(7 * 32 + 2, frozen.size());
            assertArrayEquals(file.data("blk.31.ffn_down.weight").toArray(ValueLayout.JAVA_BYTE),
                    frozen.get("block31.feedForward.down.weight").encodedBlocks().toArray(ValueLayout.JAVA_BYTE));
            assertArrayEquals(file.data("output.weight").toArray(ValueLayout.JAVA_BYTE),
                    frozen.get("output.weight").encodedBlocks().toArray(ValueLayout.JAVA_BYTE));

            try (var input = context.tensor(ids, Shape.of(1, ids.length)); var logits = model.forward(input)) {
                float[] all = logits.toFloatArray();
                if (references == null) {
                    float[] last = Arrays.copyOfRange(all, (ids.length - 1) * VOCAB, ids.length * VOCAB);
                    assertEquals(50789, argmax(last), "greedy continuation of the prompt is \" Jupiter\"");
                } else {
                    for (int position : new int[]{0, 63, 64}) {
                        float[] expected = floats(Path.of(references, "logits-" + position + ".f32"));
                        float[] actual = Arrays.copyOfRange(all, position * VOCAB, (position + 1) * VOCAB);
                        gate(position, expected, actual);
                    }
                }
            }
        }
    }

    /** The engine's published gate: max |d| <= 1, RMS <= 0.15, KL <= 0.01 nats, each top-1 within the other's top 5. */
    private static void gate(int position, float[] reference, float[] actual) {
        double max = 0, squares = 0;
        for (int i = 0; i < reference.length; i++) {
            double d = actual[i] - reference[i];
            max = Math.max(max, Math.abs(d));
            squares += d * d;
        }
        double rms = Math.sqrt(squares / reference.length), kl = kl(reference, actual);
        String detail = "position " + position + ": max " + max + " rms " + rms + " kl " + kl;
        System.out.println("NNJava Llama 3.1 vs llama.cpp " + detail);
        assertTrue(max <= 1 && rms <= .15 && kl <= .01, detail);
        assertTrue(top(actual, 5).contains(argmax(reference)) && top(reference, 5).contains(argmax(actual)), detail);
    }

    private static double kl(float[] p, float[] q) {
        double lp = logSum(p), lq = logSum(q), sum = 0;
        for (int i = 0; i < p.length; i++) {
            double a = p[i] - lp;
            sum += Math.exp(a) * (a - (q[i] - lq));
        }
        return sum;
    }

    private static double logSum(float[] x) {
        double max = Double.NEGATIVE_INFINITY, sum = 0;
        for (float v : x) max = Math.max(max, v);
        for (float v : x) sum += Math.exp(v - max);
        return max + Math.log(sum);
    }

    private static int argmax(float[] x) {
        int best = 0;
        for (int i = 1; i < x.length; i++) if (x[i] > x[best]) best = i;
        return best;
    }

    private static List<Integer> top(float[] x, int k) {
        Integer[] order = new Integer[x.length];
        for (int i = 0; i < x.length; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> Float.compare(x[b], x[a]));
        return Arrays.asList(Arrays.copyOf(order, k));
    }

    private static int[] tokens(Path csv, int count) throws Exception {
        var lines = Files.readAllLines(csv);
        int[] ids = new int[count];
        for (int i = 0; i < count; i++) {
            ids[i] = Integer.parseInt(lines.get(i + 1).split(",")[1]);
        }
        return ids;
    }

    private static float[] floats(Path file) throws Exception {
        var buffer = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        float[] values = new float[buffer.remaining()];
        buffer.get(values);
        return values;
    }
}

package org.dynamisengine.nn;

import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class GgufLlamaTest {
    @TempDir
    Path temporary;

    static Path fixture(String profile, String name) throws Exception {
        return Path.of(GgufLlamaTest.class.getResource("/pretrained/gguf/" + profile + "/" + name).toURI());
    }

    static float[] floats(List<?> values) {
        float[] result = new float[values.size()];
        for (int i = 0; i < result.length; i++) {
            result[i] = ((Number) values.get(i)).floatValue();
        }
        return result;
    }

    private static int find(byte[] data, String text) {
        byte[] target = text.getBytes(StandardCharsets.UTF_8);
        outer:
        for (int i = 0; i <= data.length - target.length; i++) {
            for (int j = 0; j < target.length; j++) {
                if (data[i + j] != target[j]) {
                    continue outer;
                }
            }
            return i;
        }
        throw new AssertionError("Missing fixture string: " + text);
    }

    @Test
    void floatingGgufImportsQkRowsAndMatchesIndependentTorchOnCpu() throws Exception {
        var reference = JsonDocuments.read(fixture("float", "reference.json"));
        var rows = (List<?>) reference.get("logits");
        try (var context = ExecutionContext.cpu()) {
            try (var model = GgufLlamaCheckpoint.open(fixture("float", "model.gguf")).load(context, 8);
                 var tokens = context.tensor(new int[]{2, 5, 3, 7, 4, 11}, Shape.of(1, 6)); var output = model.forward(tokens);
                 var session = model.newSession(1); var prefix = Ops.slice(tokens, 1, 0, 3); var first = session.prefill(prefix)) {
                assertFalse(model.isTraining());
                var actual = output.toFloatArray();
                for (int row = 0; row < rows.size(); row++) {
                    var expected = floats((List<?>) rows.get(row));
                    for (int column = 0; column < expected.length; column++) {
                        assertEquals(expected[column], actual[row * expected.length + column], 2e-5);
                    }
                }
                for (int row = 3; row < 6; row++) {
                    try (var token = Ops.slice(tokens, 1, row, row + 1); var decoded = session.decode(token)) {
                        assertArrayEquals(floats((List<?>) rows.get(row)), decoded.toFloatArray(), 2e-5f);
                    }
                }
                assertThrows(IllegalStateException.class, () -> model.training(true));
                try (var tape = context.gradientTape()) {
                    assertThrows(IllegalStateException.class, () -> model.forward(tokens));
                }
            }
            assertEquals(0, context.liveAllocations());
        }
    }

    @Test
    void cpuRejectsQuantizedWeightsBeforeAllocatingAnyParameters() throws Exception {
        for (String profile : List.of("q4", "mixed")) {
            var checkpoint = GgufLlamaCheckpoint.open(fixture(profile, "model.gguf"));
            try (var context = ExecutionContext.cpu()) {
                assertThrows(UnsupportedOperationException.class, () -> checkpoint.load(context, 8));
                assertEquals(0, context.liveAllocations());
            }
        }
    }

    @Test
    void rejectsUnsupportedMetadataTensorTypesNamesAndShapesBeforeBuilding() throws Exception {
        byte[] original = Files.readAllBytes(fixture("q4", "model.gguf"));
        for (var entry : Map.of("llama.rope.dimension_count", 4, "llama.attention.head_count", 3,
                "llama.embedding_length", 64, "llama.attention.sliding_window", 16,
                "llama.rope.scaling.factor", Float.floatToRawIntBits(2)).entrySet()) {
            byte[] changed = original.clone();
            int at = find(changed, entry.getKey()) + entry.getKey().length() + 4;
            ByteBuffer.wrap(changed).order(ByteOrder.LITTLE_ENDIAN).putInt(at, entry.getValue());
            Path path = temporary.resolve(entry.getKey() + ".gguf");
            Files.write(path, changed);
            assertThrows(IOException.class, () -> GgufLlamaCheckpoint.open(path));
        }
        for (String name : List.of("general.architecture", "token_embd.weight", "blk.0.attn_q.weight", "llama.rope.scaling.type")) {
            byte[] changed = original.clone();
            int at = find(changed, name);
            if (name.equals("general.architecture") || name.equals("llama.rope.scaling.type")) {
                changed[at + name.length() + 4 + 8] = 'x';
            } else if (name.equals("token_embd.weight")) {
                int type = at + name.length() + 4 + 16;
                // Q4_1 has a different block size and is not in the supported inference profile.
                ByteBuffer.wrap(changed).order(ByteOrder.LITTLE_ENDIAN).putInt(type, 3);
            } else {
                changed[at] = 'x';
            }
            Path path = temporary.resolve(name + ".gguf");
            Files.write(path, changed);
            assertThrows(IOException.class, () -> GgufLlamaCheckpoint.open(path));
        }
    }
}

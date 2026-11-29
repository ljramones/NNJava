package org.dynamisengine.nn;

import org.dynamisengine.nn.io.StateArchive;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.state.TensorSnapshot;
import org.dynamisengine.nn.tensor.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.*;
import java.util.zip.CRC32;

import static org.junit.jupiter.api.Assertions.*;

class BlockArchiveCompatibilityTest {
    @TempDir
    Path temporary;

    private static float[] producerFloats() {
        int[] patterns = {0, 0x80000000, 1, 0x80000001, 0x7f800000, 0xff800000,
                0x7f7fffff, 0xff7fffff, 0x7fa12345, 0xffc12345, 0x3f800001, 0xbf800001};
        float[] values = new float[32769];
        for (int i = 0; i < values.length; i++) values[i] = Float.intBitsToFloat(patterns[i % patterns.length]);
        return values;
    }

    private static int boolOffset(byte[] bytes) throws Exception {
        var source = new ByteArrayInputStream(bytes);
        var in = new DataInputStream(source);
        in.readInt();
        in.readInt();
        int count = in.readInt();
        for (int i = 0; i < count; i++) {
            String name = in.readUTF();
            int type = in.readUnsignedByte(), rank = in.readInt();
            for (int axis = 0; axis < rank; axis++) in.readLong();
            int n = in.readInt();
            if (name.equals("bool")) return bytes.length - source.available();
            int size = switch (type) {
                case 0, 1 -> 4;
                case 2 -> 1;
                default -> 2;
            };
            in.skipNBytes((long) n * size);
        }
        throw new AssertionError("No BOOL payload");
    }

    private byte[] legacy() throws Exception {
        try (var source = getClass().getResourceAsStream("/checkpoints/mixed-types-v1.nnj")) {
            assertNotNull(source);
            return source.readAllBytes();
        }
    }

    @Test
    void legacyGoldenCoversAllTypesEmptyScalarMetadataAndEverySixteenBitPattern() throws Exception {
        byte[] bytes = legacy();
        assertEquals("021f3b26dbcd42de87d2ce4450e24e572e6a839f898487abc4c09edbe4feece1", HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes)));
        Path file = temporary.resolve("legacy.nnj");
        Files.write(file, bytes);
        var loaded = StateArchive.read(file);
        var tensors = loaded.model().tensors();
        float[] actual = tensors.get("fp32").floats(), expected = producerFloats();
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++)
            assertEquals(Float.floatToIntBits(expected[i]), Float.floatToRawIntBits(actual[i]), "FP32 bits " + i);
        int[] integers = tensors.get("int32").integers();
        for (int i = 0; i < integers.length; i++) assertEquals(i * 0x9e3779b9, integers[i]);
        boolean[] booleans = tensors.get("bool").booleans();
        short[] halves = tensors.get("fp16").shorts(), bfloats = tensors.get("bf16").shorts();
        assertEquals(65537, halves.length);
        assertEquals(65537, bfloats.length);
        assertEquals(65537, booleans.length);
        for (int i = 0; i < halves.length; i++) {
            assertEquals((short) i, halves[i]);
            assertEquals((short) ~i, bfloats[i]);
            assertEquals(i % 3 != 0, booleans[i]);
        }
        assertEquals(0, tensors.get("empty").shape().elements());
        assertEquals(Shape.of(), loaded.auxiliary().tensors().get("scalar").shape());
        assertArrayEquals(new int[]{Integer.MIN_VALUE}, loaded.auxiliary().tensors().get("scalar").integers());
        assertEquals("fp32", loaded.model().aliases().get("tied"));
        assertEquals("\0\uD83D\uDE00é", loaded.model().configuration().get("unicode"));
        Path written = temporary.resolve("written.nnj");
        StateArchive.write(written, loaded);
        assertArrayEquals(bytes, Files.readAllBytes(written));
    }

    @Test
    void producerNanPayloadsCanonicalizeLikeLegacyWithoutMutatingSnapshots() throws Exception {
        Path file = temporary.resolve("legacy.nnj");
        Files.write(file, legacy());
        var old = StateArchive.read(file);
        var tensors = new LinkedHashMap<>(old.model().tensors());
        var snapshot = new TensorSnapshot(Shape.of(32769), producerFloats());
        tensors.put("fp32", snapshot);
        float[] before = snapshot.floats();
        var model = new StateDict(tensors, old.model().aliases(), old.model().trainingState(), old.model().configuration());
        Path written = temporary.resolve("nan.nnj");
        StateArchive.write(written, new StateArchive.Loaded(model, old.auxiliary(), old.metadata()));
        assertArrayEquals(legacy(), Files.readAllBytes(written));
        float[] after = snapshot.floats();
        for (int i = 0; i < before.length; i++)
            assertEquals(Float.floatToRawIntBits(before[i]), Float.floatToRawIntBits(after[i]));
    }

    @Test
    void corruptOrTruncatedBlocksAndFooterFailClosed() throws Exception {
        Path file = temporary.resolve("corrupt.nnj");
        byte[] bytes = legacy();
        for (int offset : new int[]{65535, 65536, 65537, 131071, bytes.length - 1}) {
            byte[] corrupt = bytes.clone();
            corrupt[offset] ^= 1;
            Files.write(file, corrupt);
            assertThrows(IOException.class, () -> StateArchive.read(file), "corruption at " + offset);
        }
        for (int length : new int[]{0, 65535, 65536, 65537, bytes.length - 1}) {
            Files.write(file, Arrays.copyOf(bytes, length));
            assertThrows(IOException.class, () -> StateArchive.read(file), "truncation at " + length);
        }
    }

    @Test
    void nonzeroBooleanBytesRetainLegacyReadBooleanSemantics() throws Exception {
        byte[] bytes = legacy();
        int offset = boolOffset(bytes);
        bytes[offset] = (byte) 0xff;
        var crc = new CRC32();
        crc.update(bytes, 0, bytes.length - 8);
        ByteBuffer.wrap(bytes).putLong(bytes.length - 8, crc.getValue());
        Path file = temporary.resolve("boolean.nnj");
        Files.write(file, bytes);
        var read = StateArchive.read(file);
        assertTrue(read.model().tensors().get("bool").booleans()[0]);
        StateArchive.write(file, read);
        assertEquals(1, Files.readAllBytes(file)[offset]);
    }

    @Test
    void rejectedWriteLeavesExistingDestinationAndNoTemporaryPayload() throws Exception {
        Path file = temporary.resolve("keep.nnj");
        byte[] bytes = legacy();
        Files.write(file, bytes);
        long[] dimensions = new long[65];
        Arrays.fill(dimensions, 1);
        var state = new StateDict(Map.of("unsupportedRank", new TensorSnapshot(Shape.of(dimensions), new float[]{1})), Map.of(), Map.of(), Map.of());
        assertThrows(IOException.class, () -> StateArchive.write(file, new StateArchive.Loaded(state, null, Map.of())));
        assertArrayEquals(bytes, Files.readAllBytes(file));
        try (var paths = Files.list(temporary)) {
            assertEquals(List.of(file), paths.toList());
        }
    }
}

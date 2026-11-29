package org.dynamisengine.nn;

import org.dynamisengine.nn.io.StateArchive;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

class BufferedArchiveCompatibilityTest {
    @TempDir
    Path temporary;

    @Test
    void bufferedCodecPreservesLegacyBytesAndChecksumAcrossBufferBoundaries() throws Exception {
        Path legacy = temporary.resolve("legacy.nnj"), written = temporary.resolve("written.nnj");
        try (var input = getClass().getResourceAsStream("/checkpoints/large-v1.nnj")) {
            assertNotNull(input);
            Files.copy(input, legacy);
        }
        var loaded = StateArchive.read(legacy);
        assertEquals(20001, loaded.model().tensors().get("weight").shape().elements());
        assertEquals(-7.875f, loaded.model().tensors().get("weight").floats()[0]);
        StateArchive.write(written, loaded);
        assertEquals(-1, Files.mismatch(legacy, written));
        byte[] corrupt = Files.readAllBytes(written);
        corrupt[65536] ^= 1;
        Files.write(written, corrupt);
        assertThrows(java.io.IOException.class, () -> StateArchive.read(written));
        Files.write(written, java.util.Arrays.copyOf(corrupt, 65536));
        assertThrows(java.io.IOException.class, () -> StateArchive.read(written));
    }
}

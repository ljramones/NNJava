package org.dynamisengine.nn;

import org.dynamisengine.nn.data.DataLoader;
import org.dynamisengine.nn.data.PackedTokenDataset;
import org.dynamisengine.nn.data.TokenCorpus;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class TokenCorpusTest {
    @TempDir
    Path temporary;

    @Test
    void fileCorpusMatchesDefensiveHeapCopyAndReopenedShuffledCursor() throws Exception {
        int[] original = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        var documents = List.of(original, new int[0], new int[]{4}, new int[]{8, 7, 6, 5});
        Path path = temporary.resolve("corpus.nnjt");
        TokenCorpus.write(path, documents);
        try (var heap = TokenCorpus.of(documents); var file = TokenCorpus.open(path); var context = ExecutionContext.cpu();
             var a = PackedTokenDataset.builder(heap).sequenceLength(3).vocabularySize(10).build();
             var b = PackedTokenDataset.builder(file).sequenceLength(3).vocabularySize(10).build();
             var first = DataLoader.builder(context, a).batchSize(2).shuffle(true).seed(42).build();
             var second = DataLoader.builder(context, b).batchSize(2).shuffle(true).seed(42).build()) {
            assertEquals(heap.identity(), file.identity());
            original[0] = 0;
            assertArrayEquals(new int[]{1, 2, 3}, heap.read(0, 0, 3));
            assertEquals(a.checkpointIdentity(), b.checkpointIdentity());
            try (var ignored = first.next()) {
            }
            second.restore(first.state());
            while (first.hasNext()) {
                try (var x = first.next(); var y = second.next()) {
                    for (String field : List.of("tokens", "labels", "positions")) {
                        try (var p = x.get(field); var q = y.get(field)) {
                            assertArrayEquals(p.toIntArray(), q.toIntArray());
                        }
                    }
                    try (var p = x.get("allowed"); var q = y.get("allowed")) {
                        assertArrayEquals(p.toBooleanArray(), q.toBooleanArray());
                    }
                }
            }
            assertThrows(IndexOutOfBoundsException.class, () -> file.read(0, 8, 2));
        }
        try (var reopened = TokenCorpus.open(path)) {
            assertArrayEquals(new int[]{8, 9}, reopened.read(0, 7, 2));
        }
    }

    @Test
    void packingShiftsOnlyWithinDocumentsResetsPositionsAndKeepsPaddingRowsFinite() throws Exception {
        try (var corpus = TokenCorpus.of(List.of(new int[]{1, 2, 3}, new int[]{4, 5, 6, 7}, new int[0], new int[]{9}));
             var context = ExecutionContext.cpu(); var data = PackedTokenDataset.builder(corpus).sequenceLength(4).vocabularySize(10).build()) {
            assertEquals(2, data.size());
            try (var batch = data.batch(context, new int[]{0, 1}); var tokens = batch.get("tokens"); var labels = batch.get("labels");
                 var positions = batch.get("positions"); var mask = batch.get("allowed")) {
                assertEquals(Shape.of(2, 4), tokens.shape());
                assertEquals(Shape.of(2, 1, 4, 4), mask.shape());
                assertArrayEquals(new int[]{1, 2, 4, 5, 6, 0, 0, 0}, tokens.toIntArray());
                assertArrayEquals(new int[]{2, 3, 5, 6, 7, -100, -100, -100}, labels.toIntArray());
                assertArrayEquals(new int[]{0, 1, 0, 1, 0, 0, 0, 0}, positions.toIntArray());
                boolean[] allowed = mask.toBooleanArray();
                assertTrue(allowed[1 * 4]);
                assertFalse(allowed[2 * 4]);
                assertTrue(allowed[3 * 4 + 2]);
                assertFalse(allowed[2]);
                assertFalse(allowed[16 + 4]);
                for (int q = 0; q < 8; q++) {
                    assertTrue(allowed[q * 4 + q % 4]);
                }
            }
            assertEquals(0, context.liveAllocations());
        }
    }

    @Test
    void unPackedRowsKeepAllLongDocumentPairsAndIdentitiesCoverContentAndLayout() throws Exception {
        try (var corpus = TokenCorpus.of(List.of(new int[]{1, 2, 3, 4, 5, 6, 7}, new int[]{2, 3}));
             var changed = TokenCorpus.of(List.of(new int[]{1, 2, 3, 4, 5, 6, 8}, new int[]{2, 3})); var context = ExecutionContext.cpu();
             var data = PackedTokenDataset.builder(corpus).sequenceLength(4).vocabularySize(10).packDocuments(false).build();
             var packed = PackedTokenDataset.builder(corpus).sequenceLength(4).vocabularySize(10).build();
             var other = PackedTokenDataset.builder(changed).sequenceLength(4).vocabularySize(10).packDocuments(false).build()) {
            assertEquals(3, data.size());
            assertEquals(2, packed.size());
            assertNotEquals(data.checkpointIdentity(), packed.checkpointIdentity());
            assertNotEquals(data.checkpointIdentity(), other.checkpointIdentity());
            try (var batch = data.batch(context, new int[]{0, 1, 2}); var labels = batch.get("labels")) {
                assertArrayEquals(new int[]{2, 3, 4, 5, 6, 7, -100, -100, 3, -100, -100, -100}, labels.toIntArray());
            }
        }
    }

    @Test
    void malformedFilesAndFailedWritesDoNotReplaceAnExistingCorpus() throws Exception {
        Path path = temporary.resolve("tokens.nnjt");
        TokenCorpus.write(path, List.of(new int[]{1, 2}));
        byte[] valid = Files.readAllBytes(path);
        assertThrows(IllegalArgumentException.class, () -> TokenCorpus.write(path, List.of(new int[]{-1})));
        assertArrayEquals(valid, Files.readAllBytes(path));
        for (int length : new int[]{0, 8, 12, valid.length - 1}) {
            Files.write(path, Arrays.copyOf(valid, length));
            assertThrows(IOException.class, () -> TokenCorpus.open(path));
        }
        for (int offset : new int[]{0, 8, 12, 16}) {
            byte[] corrupt = valid.clone();
            ByteBuffer.wrap(corrupt).putInt(offset, -1);
            Files.write(path, corrupt);
            assertThrows(IOException.class, () -> TokenCorpus.open(path));
        }
        Files.write(path, Arrays.copyOf(valid, valid.length + 1));
        assertThrows(IOException.class, () -> TokenCorpus.open(path));
    }

    @Test
    void invalidTokensAndConfigurationsAllocateNoBatchTensorsAndOwnershipIsExplicit() throws Exception {
        try (var corpus = TokenCorpus.of(List.of(new int[]{1, 8})); var context = ExecutionContext.cpu()) {
            assertThrows(IllegalArgumentException.class, () -> PackedTokenDataset.builder(corpus).vocabularySize(5).ignoreIndex(1).build());
            assertThrows(IllegalArgumentException.class, () -> PackedTokenDataset.builder(corpus).vocabularySize(5).sequenceLength(0).build());
            var data = PackedTokenDataset.builder(corpus).vocabularySize(5).build();
            assertThrows(IllegalArgumentException.class, () -> data.batch(context, new int[]{0}));
            assertEquals(0, context.liveAllocations());
            data.close();
            assertThrows(IllegalStateException.class, data::size);
            assertEquals(1, corpus.documentCount());
        }
        var closed = TokenCorpus.of(List.of());
        closed.close();
        assertThrows(IllegalStateException.class, closed::identity);
    }
}

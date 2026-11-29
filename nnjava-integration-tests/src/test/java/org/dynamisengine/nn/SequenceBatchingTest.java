package org.dynamisengine.nn;

import org.dynamisengine.nn.data.*;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.junit.jupiter.api.Test;

import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

class SequenceBatchingTest {
    private static List<Integer> take(DataLoader loader) {
        var result = new ArrayList<Integer>();
        while (loader.hasNext()) {
            try (var batch = loader.next(); var tokens = batch.get("tokens")) {
                int[] values = tokens.toIntArray();
                int width = (int) tokens.shape().dimension(1);
                for (int row = 0; row < tokens.shape().dimension(0); row++) result.add(values[row * width]);
            }
        }
        return result;
    }

    private static Map<String, Integer> contexts(ExecutionContext context, SequenceDataset data, boolean trim) {
        var result = new TreeMap<String, Integer>();
        for (int row = 0; row < data.size(); row++) {
            try (var batch = trim ? data.batch(context, new int[]{row}, data.sequenceLength(row)) : data.batch(context, new int[]{row});
                 var tokens = batch.get("tokens"); var labels = batch.get("labels"); var positions = batch.get("positions"); var allowed = batch.get("allowed")) {
                int[] t = tokens.toIntArray(), y = labels.toIntArray(), p = positions.toIntArray();
                boolean[] a = allowed.toBooleanArray();
                for (int q = 0; q < data.sequenceLength(row); q++) {
                    StringBuilder key = new StringBuilder().append(y[q]).append(':').append(p[q]);
                    for (int k = 0; k < t.length; k++)
                        if (a[q * t.length + k]) key.append('/').append(t[k]).append('@').append(p[k]);
                    result.merge(key.toString(), 1, Integer::sum);
                }
                for (int q = data.sequenceLength(row); q < t.length; q++) {
                    assertEquals(-100, y[q]);
                    for (int k = 0; k < t.length; k++) assertEquals(q == k, a[q * t.length + k]);
                }
            }
        }
        return result;
    }

    @Test
    void budgetBoundsPaddedSlotsRatherThanOnlyTheSumOfLengths() {
        try (var context = ExecutionContext.cpu(); var data = new Sequences(2, 3, 4, 10, 2, 2, 2, 9, 1);
             var loader = DataLoader.builder(context, data).batchSize(4).tokenBudget(12).build()) {
            assertEquals(5, loader.batchesPerEpoch());
            var ids = new ArrayList<Integer>();
            var shapes = new ArrayList<Shape>();
            while (loader.hasNext()) {
                try (var batch = loader.next(); var tokens = batch.get("tokens")) {
                    shapes.add(tokens.shape());
                    assertTrue(tokens.shape().elements() <= 12);
                    int width = (int) tokens.shape().dimension(1);
                    int[] values = tokens.toIntArray();
                    int maximum = 0;
                    for (int row = 0; row < tokens.shape().dimension(0); row++) {
                        int id = values[row * width];
                        ids.add(id);
                        maximum = Math.max(maximum, data.lengths[id]);
                    }
                    assertEquals(maximum, width);
                }
            }
            assertEquals(List.of(Shape.of(3, 4), Shape.of(1, 10), Shape.of(3, 2), Shape.of(1, 9), Shape.of(1, 1)), shapes);
            assertEquals(List.of(0, 1, 2, 3, 4, 5, 6, 7, 8), ids);
            assertEquals(5, loader.consumedBatches());
            assertEquals(0, loader.remainingBatches());
            assertThrows(NoSuchElementException.class, loader::next);
        }
    }

    @Test
    void dynamicPaddingAlonePreservesOrderAndMaximumExampleCount() {
        try (var context = ExecutionContext.cpu(); var data = new Sequences(2, 5, 1, 3);
             var loader = DataLoader.builder(context, data).batchSize(3).dynamicPadding(true).build()) {
            try (var first = loader.next(); var values = first.get("tokens")) {
                assertEquals(Shape.of(3, 5), values.shape());
            }
            try (var last = loader.next(); var values = last.get("tokens")) {
                assertEquals(Shape.of(1, 3), values.shape());
            }
            assertFalse(loader.state().batchingIdentity().isEmpty());
        }
    }

    @Test
    void bucketsRetainSeededOrderForEqualLengthsAndResumeAcrossEpochs() {
        try (var context = ExecutionContext.cpu(); var same = new Sequences(3, 3, 3, 3, 3, 3, 3, 3, 3);
             var plain = DataLoader.builder(context, same).batchSize(3).shuffle(true).seed(123).build();
             var bucketed = DataLoader.builder(context, same).batchSize(3).lengthBucketSize(4).shuffle(true).seed(123).build()) {
            for (int epoch = 0; epoch < 3; epoch++) {
                assertEquals(take(plain), take(bucketed));
                plain.nextEpoch();
                bucketed.nextEpoch();
            }
        }
        try (var context = ExecutionContext.cpu(); var data = new Sequences(9, 1, 5, 2, 8, 3, 7, 4, 6);
             var first = DataLoader.builder(context, data).batchSize(4).tokenBudget(18).lengthBucketSize(5).shuffle(true).seed(77).build();
             var restored = DataLoader.builder(context, data).batchSize(4).tokenBudget(18).lengthBucketSize(5).shuffle(true).seed(77).build()) {
            try (var ignored = first.next()) {
            }
            var state = DataLoader.State.fromMetadata(first.state().metadata());
            restored.restore(state);
            assertEquals(first.remainingBatches(), restored.remainingBatches());
            assertEquals(take(first), take(restored));
            first.nextEpoch();
            restored.nextEpoch();
            var order = take(first);
            assertEquals(order, take(restored));
            assertEquals(9, new HashSet<>(order).size());
            for (int start = 0; start < order.size(); start += 5) {
                for (int i = start + 1; i < Math.min(order.size(), start + 5); i++)
                    assertTrue(data.lengths[order.get(i - 1)] <= data.lengths[order.get(i)]);
            }
        }
    }

    @Test
    void policyLengthAndNonboundaryMismatchesRejectWithoutMovingCursor() {
        try (var context = ExecutionContext.cpu(); var data = new Sequences(2, 3, 4, 10, 2);
             var a = DataLoader.builder(context, data).batchSize(4).tokenBudget(12).build();
             var other = DataLoader.builder(context, data).batchSize(4).tokenBudget(13).build()) {
            try (var ignored = a.next()) {
            }
            var state = a.state();
            var before = other.state();
            assertEquals(3, state.cursor());
            assertEquals(1, a.consumedBatches(state));
            assertThrows(IllegalArgumentException.class, () -> other.restore(state));
            assertEquals(before, other.state());
            assertThrows(IllegalArgumentException.class, () -> a.restore(new DataLoader.State(state.seed(), state.epoch(), 1, state.batchSize(), state.shuffle(), state.dropLast(), state.size(), state.batchingIdentity())));
            assertEquals(state, a.state());
            assertThrows(IllegalArgumentException.class, () -> a.restore(new DataLoader.State(state.seed(), state.epoch(), state.cursor(), state.batchSize(), state.shuffle(), state.dropLast(), state.size())));
            assertNotEquals(data.checkpointIdentity(), a.datasetIdentity());
            var invalid = new LinkedHashMap<>(state.metadata());
            invalid.put("loader.batching", "");
            assertThrows(IllegalArgumentException.class, () -> DataLoader.State.fromMetadata(invalid));
            assertEquals(state.batchingIdentity(), state.atStart().batchingIdentity());
        }
    }

    @Test
    void materializationAndChangedLengthFailuresDoNotConsumeSamplesOrAllocateTensors() {
        try (var context = ExecutionContext.cpu(); var data = new Sequences(2, 3, 4);
             var loader = DataLoader.builder(context, data).batchSize(4).tokenBudget(12).build()) {
            var before = loader.state();
            data.fail = true;
            assertThrows(IllegalArgumentException.class, loader::next);
            assertEquals(before, loader.state());
            assertEquals(0, context.liveAllocations());
            data.lengths[1] = 5;
            assertThrows(IllegalArgumentException.class, loader::next);
            assertEquals(before, loader.state());
            assertEquals(0, context.liveAllocations());
            try (var changed = DataLoader.builder(context, data).batchSize(4).tokenBudget(12).build()) {
                assertThrows(IllegalArgumentException.class, () -> changed.restore(before));
            }
            data.lengths[1] = 3;
            assertEquals(List.of(0, 1, 2), take(loader));
            assertEquals(0, context.liveAllocations());
        }
    }

    @Test
    void dropLastKeepsBudgetFullBatchesAndDropsOnlyAnIncompleteTerminalBatch() {
        try (var context = ExecutionContext.cpu(); var full = new Sequences(6, 6, 6, 6); var tail = new Sequences(6, 6, 2);
             var a = DataLoader.builder(context, full).batchSize(4).tokenBudget(12).dropLast(true).build();
             var b = DataLoader.builder(context, tail).batchSize(4).tokenBudget(12).dropLast(true).build()) {
            assertEquals(List.of(0, 1, 2, 3), take(a));
            assertEquals(2, a.consumedBatches());
            assertEquals(List.of(0, 1), take(b));
            assertEquals(2, b.state().cursor());
            var state = b.state();
            b.restore(state);
            assertFalse(b.hasNext());
            b.nextEpoch();
            assertEquals(List.of(0, 1), take(b));
        }
    }

    @Test
    void invalidLengthsBudgetsAndUnsupportedDatasetsFailBeforeMaterialization() {
        try (var context = ExecutionContext.cpu(); var over = new Sequences(13); var zero = new Sequences(0);
             var plain = new Dataset() {
                 @Override
                 public long size() {
                     return 1;
                 }

                 @Override
                 public Batch batch(ExecutionContext c, int[] indices) {
                     throw new AssertionError("Must not materialize");
                 }
             }) {
            assertThrows(IllegalArgumentException.class, () -> DataLoader.builder(context, over).tokenBudget(12).build());
            assertThrows(IllegalArgumentException.class, () -> DataLoader.builder(context, zero).dynamicPadding(true).build());
            assertThrows(IllegalArgumentException.class, () -> DataLoader.builder(context, plain).tokenBudget(12).build());
            assertThrows(IllegalArgumentException.class, () -> DataLoader.builder(context, plain).tokenBudget(0));
            assertThrows(IllegalArgumentException.class, () -> DataLoader.builder(context, plain).lengthBucketSize(0));
            assertEquals(0, over.materializations);
            assertEquals(0, context.liveAllocations());
        }
    }

    @Test
    void emptySequenceDatasetsAndLegacySevenFieldStatesRemainSupported() {
        try (var context = ExecutionContext.cpu(); var data = new Sequences(2, 3, 4, 1, 5);
             var empty = new Sequences(); var old = new DataLoader(context, data, 2, false, false, 9);
             var loader = DataLoader.builder(context, empty).tokenBudget(16).lengthBucketSize(8).build()) {
            assertEquals(0, loader.remainingBatches());
            assertFalse(loader.hasNext());
            loader.restore(loader.state());
            loader.nextEpoch();
            assertEquals(7, old.state().metadata().size());
            assertEquals(data.checkpointIdentity(), old.datasetIdentity());
            assertEquals(new DataLoader.State(9, 0, 0, 2, false, false, 5), old.state());
            old.restore(DataLoader.State.fromMetadata(Map.of("loader.seed", "9", "loader.epoch", "0", "loader.cursor", "4", "loader.batchSize", "2", "loader.shuffle", "false", "loader.dropLast", "false", "loader.size", "5")));
            assertEquals(List.of(4), take(old));
            old.restore(old.state());
            assertFalse(old.hasNext());
        }
    }

    @Test
    void preservingPackingKeepsCanonicalContextsAndResponseMasksAcrossLongDocuments() throws Exception {
        try (var context = ExecutionContext.cpu();
             var corpus = TokenCorpus.of(List.of(new int[]{1, 2, 3}, new int[]{4, 5, 6, 7, 8, 9, 10, 11}, new int[]{12, 13, 14, 15}));
             var mask = TokenCorpus.of(List.of(new int[]{0, 0, 1}, new int[]{0, 0, 0, 0, 1, 1, 1, 1}, new int[]{0, 0, 1, 1}));
             var plain = PackedTokenDataset.builder(corpus).lossMask(mask).vocabularySize(16).sequenceLength(5).packing(TokenPacking.NONE).build();
             var preserve = PackedTokenDataset.builder(corpus).lossMask(mask).vocabularySize(16).sequenceLength(5).packing(TokenPacking.PRESERVE_CONTEXT).build();
             var fill = PackedTokenDataset.builder(corpus).lossMask(mask).vocabularySize(16).sequenceLength(5).build()) {
            assertEquals(contexts(context, plain, false), contexts(context, preserve, false));
            assertEquals(contexts(context, plain, false), contexts(context, preserve, true));
            assertNotEquals(contexts(context, plain, false), contexts(context, fill, false));
            assertNotEquals(preserve.checkpointIdentity(), fill.checkpointIdentity());
            assertTrue(preserve.size() <= plain.size());
            assertThrows(IllegalArgumentException.class, () -> preserve.batch(context, new int[]{0}, 1));
            assertThrows(IllegalArgumentException.class, () -> preserve.batch(context, new int[]{0}, 6));
            assertEquals(0, context.liveAllocations());
        }
    }

    private static final class Sequences implements SequenceDataset {
        final int[] lengths;
        boolean fail;
        int materializations;

        Sequences(int... lengths) {
            this.lengths = lengths.clone();
        }

        @Override
        public long size() {
            return lengths.length;
        }

        @Override
        public String checkpointIdentity() {
            return "sequence-fixture";
        }

        @Override
        public int sequenceLength(int index) {
            return lengths[index];
        }

        @Override
        public Batch batch(ExecutionContext context, int[] indices) {
            return batch(context, indices, 16);
        }

        @Override
        public Batch batch(ExecutionContext context, int[] indices, int width) {
            materializations++;
            if (fail) {
                fail = false;
                throw new IllegalArgumentException("Injected materialization failure");
            }
            int[] values = new int[indices.length * width];
            Arrays.fill(values, -1);
            for (int row = 0; row < indices.length; row++) {
                if (lengths[indices[row]] > width) throw new IllegalArgumentException("Truncation");
                Arrays.fill(values, row * width, row * width + lengths[indices[row]], indices[row]);
            }
            return new Batch(Map.of("tokens", context.tensor(values, Shape.of(indices.length, width))));
        }
    }
}

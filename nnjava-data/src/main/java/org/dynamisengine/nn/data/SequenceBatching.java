package org.dynamisengine.nn.data;

import java.nio.ByteBuffer;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HexFormat;

/**
 * Deterministic CPU metadata planning; never materializes a dataset or numerical tensor.
 */
final class SequenceBatching {
    private final SequenceDataset sequences;
    private final int[] lengths;
    private final long tokenBudget;
    private final int bucketSize;
    private final String identity;

    SequenceBatching(Dataset dataset, int size, long tokenBudget, int bucketSize, boolean dynamicPadding) {
        this.tokenBudget = tokenBudget;
        this.bucketSize = bucketSize;
        if (!dynamicPadding && tokenBudget == 0 && bucketSize == 0) {
            sequences = null;
            lengths = null;
            identity = "";
            return;
        }
        if (!(dataset instanceof SequenceDataset sequence))
            throw new IllegalArgumentException("Sequence batching requires SequenceDataset length metadata");
        sequences = sequence;
        lengths = new int[size];
        try {
            var digest = MessageDigest.getInstance("SHA-256");
            var word = ByteBuffer.allocate(Integer.BYTES);
            for (int i = 0; i < size; i++) {
                int length = sequence.sequenceLength(i);
                if (length <= 0 || tokenBudget > 0 && length > tokenBudget) {
                    throw new IllegalArgumentException("Invalid or over-budget sequence length at index " + i);
                }
                lengths[i] = length;
                word.clear();
                word.putInt(length);
                digest.update(word.array());
            }
            identity = "sequence-batches:v1:tokens=" + tokenBudget + ":bucket=" + bucketSize + ":lengths=" + HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException(impossible);
        }
    }

    String identity() {
        return identity;
    }

    void sort(int[] order) {
        if (bucketSize == 0) return;
        for (int start = 0; start < order.length; ) {
            int end = (int) Math.min(order.length, (long) start + bucketSize);
            Integer[] bucket = new Integer[end - start];
            for (int i = start; i < end; i++) bucket[i - start] = order[i];
            // Object sorting is stable: equal lengths retain their seeded shuffle order.
            Arrays.sort(bucket, Comparator.comparingInt(i -> lengths[i]));
            for (int i = start; i < end; i++) order[i] = bucket[i - start];
            start = end;
        }
    }

    Plan plan(int[] order, int batchSize, boolean dropLast) {
        var ends = new ArrayList<Integer>();
        var widths = new ArrayList<Integer>();
        for (int start = 0; start < order.length; ) {
            int end = start, width = 0;
            while (end < order.length && end - start < batchSize) {
                int nextWidth = sequences == null ? 0 : Math.max(width, lengths[order[end]]);
                if (tokenBudget > 0 && (long) nextWidth * (end - start + 1) > tokenBudget) break;
                width = nextWidth;
                end++;
            }
            if (end == start) throw new IllegalStateException("Sequence cannot fit a validated token budget");
            boolean canAddRow = end - start < batchSize && (tokenBudget == 0 || (long) width * (end - start + 1) <= tokenBudget);
            if (dropLast && end == order.length && canAddRow) break;
            ends.add(end);
            widths.add(width);
            start = end;
        }
        return new Plan(ends.stream().mapToInt(Integer::intValue).toArray(), widths.stream().mapToInt(Integer::intValue).toArray());
    }

    Batch batch(org.dynamisengine.nn.runtime.ExecutionContext context, Dataset dataset, int[] indices, int width) {
        if (sequences == null) return dataset.batch(context, indices);
        for (int index : indices) {
            if (sequences.sequenceLength(index) != lengths[index])
                throw new IllegalArgumentException("Sequence length metadata changed at index " + index);
        }
        return sequences.batch(context, indices, width);
    }

    record Plan(int[] ends, int[] widths) {
    }
}

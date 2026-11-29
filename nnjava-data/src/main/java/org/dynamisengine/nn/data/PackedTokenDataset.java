package org.dynamisengine.nn.data;

import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

import java.util.*;

/**
 * Deterministic document-local next-token pairs, optionally packed into fixed-width rows.
 * Borrows its corpus. Only the requested batch is materialized, including its quadratic CPU mask.
 */
public final class PackedTokenDataset implements SequenceDataset {
    private final TokenCorpus corpus;
    private final TokenCorpus lossMask;
    private final int width, vocabulary, padding, ignore;
    private final List<List<Fragment>> rows;
    private final String identity;
    private final boolean selectedTargets;
    private boolean closed;

    private PackedTokenDataset(Builder builder) {
        corpus = builder.corpus;
        width = builder.width;
        vocabulary = builder.vocabulary;
        padding = builder.padding;
        ignore = builder.ignore;
        lossMask = builder.lossMask;
        selectedTargets = builder.selectedTargets;
        if (width < 1 || vocabulary < 1 || padding < 0 || padding >= vocabulary || ignore >= 0 && ignore < vocabulary) {
            throw new IllegalArgumentException("Invalid token dataset width, vocabulary, padding, or ignore index");
        }
        var result = new ArrayList<List<Fragment>>();
        var row = new ArrayList<Fragment>();
        int used = 0;
        if (lossMask != null && lossMask.documentCount() != corpus.documentCount()) {
            throw new IllegalArgumentException("Loss mask document count mismatch");
        }
        for (int document = 0; document < corpus.documentCount(); document++) {
            if (lossMask != null && lossMask.documentLength(document) != corpus.documentLength(document)) {
                throw new IllegalArgumentException("Loss mask document length mismatch");
            }
            int pairs = Math.max(0, corpus.documentLength(document) - 1), offset = 0;
            while (offset < pairs) {
                int count;
                if (builder.packing == TokenPacking.PRESERVE_CONTEXT) {
                    count = Math.min(width, pairs - offset);
                    if (count > width - used) {
                        result.add(List.copyOf(row));
                        row.clear();
                        used = 0;
                    }
                } else {
                    count = Math.min(width - used, pairs - offset);
                }
                row.add(new Fragment(document, offset, used, count));
                used += count;
                offset += count;
                if (used == width) {
                    result.add(List.copyOf(row));
                    row.clear();
                    used = 0;
                }
            }
            if (builder.packing == TokenPacking.NONE && used > 0) {
                result.add(List.copyOf(row));
                row.clear();
                used = 0;
            }
        }
        if (used > 0) {
            result.add(List.copyOf(row));
        }
        rows = List.copyOf(result);
        identity = "packed-tokens:v1:" + corpus.identity() + ":" + width + ":" + vocabulary + ":" + padding + ":" + ignore + ":" + (builder.packing != TokenPacking.NONE)
                + (lossMask == null ? "" : ":loss-mask:" + lossMask.identity())
                + (builder.packing == TokenPacking.PRESERVE_CONTEXT ? ":preserve-context:v1" : "")
                + (selectedTargets ? ":selected-targets:v1" : "");
    }

    public static Builder builder(TokenCorpus corpus) {
        return new Builder(corpus);
    }

    @Override
    public long size() {
        ensureOpen();
        return rows.size();
    }

    @Override
    public String checkpointIdentity() {
        ensureOpen();
        corpus.identity();
        if (lossMask != null) {
            lossMask.identity();
        }
        return identity;
    }

    /**
     * Fields: tokens/labels [B,T], positions [B,1,T], allowed [B,1,T,T]. True means allowed.
     * With selectedTargets, also emits INT32 selected_indices/selected_labels [N] in flattened row order.
     */
    @Override
    public Batch batch(ExecutionContext context, int[] indices) {
        return batch(context, indices, width);
    }

    @Override
    public int sequenceLength(int index) {
        ensureOpen();
        var last = rows.get(index).getLast();
        return last.column + last.count;
    }

    @Override
    public Batch batch(ExecutionContext context, int[] indices, int paddedLength) {
        ensureOpen();
        context.ensureOpen();
        Objects.requireNonNull(indices);
        for (int index : indices) {
            Objects.checkIndex(index, rows.size());
            if (sequenceLength(index) > paddedLength)
                throw new IllegalArgumentException("Padded width would truncate a sequence");
        }
        if (paddedLength < 1 || paddedLength > width)
            throw new IllegalArgumentException("Padded width must be within the configured sequence length");
        int width = paddedLength;
        int elements = Math.multiplyExact(indices.length, width);
        int[] tokens = new int[elements], labels = new int[elements], positions = new int[elements];
        boolean[] allowed = new boolean[Math.multiplyExact(elements, width)];
        Arrays.fill(tokens, padding);
        Arrays.fill(labels, ignore);
        for (int b = 0; b < indices.length; b++) {
            // Padding queries attend only to themselves, avoiding fully masked softmax rows.
            for (int q = 0; q < width; q++) {
                allowed[(b * width + q) * width + q] = true;
            }
            for (Fragment fragment : rows.get(indices[b])) {
                int[] data = corpus.read(fragment.document, fragment.offset, fragment.count + 1);
                int[] mask = lossMask == null ? null : lossMask.read(fragment.document, fragment.offset, fragment.count + 1);
                if (mask != null) {
                    for (int flag : mask) {
                        if (flag != 0 && flag != 1) {
                            throw new IllegalArgumentException("Loss mask values must be 0 or 1");
                        }
                    }
                }
                for (int token : data) {
                    if (token < 0 || token >= vocabulary) {
                        throw new IllegalArgumentException("Corpus token outside dataset vocabulary");
                    }
                }
                for (int i = 0; i < fragment.count; i++) {
                    int q = fragment.column + i, index = b * width + q;
                    tokens[index] = data[i];
                    labels[index] = mask == null || mask[i + 1] == 1 ? data[i + 1] : ignore;
                    positions[index] = i;
                    for (int k = fragment.column; k <= q; k++) {
                        allowed[index * width + k] = true;
                    }
                }
            }
        }
        var fields = new LinkedHashMap<String, Tensor>();
        try {
            fields.put("tokens", context.tensor(tokens, Shape.of(indices.length, width)));
            fields.put("labels", context.tensor(labels, Shape.of(indices.length, width)));
            fields.put("positions", context.tensor(positions, Shape.of(indices.length, 1, width)));
            fields.put("allowed", context.tensor(allowed, Shape.of(indices.length, 1, width, width)));
            if (selectedTargets) {
                int count = 0;
                for (int label : labels) if (label != ignore) count++;
                int[] selectedIndices = new int[count], selectedLabels = new int[count];
                for (int i = 0, next = 0; i < labels.length; i++) {
                    if (labels[i] != ignore) {
                        selectedIndices[next] = i;
                        selectedLabels[next++] = labels[i];
                    }
                }
                fields.put("selected_indices", context.tensor(selectedIndices, Shape.of(count)));
                fields.put("selected_labels", context.tensor(selectedLabels, Shape.of(count)));
            }
            return new Batch(fields);
        } catch (RuntimeException | Error error) {
            fields.values().forEach(Tensor::close);
            throw error;
        }
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("Token dataset is closed");
        }
    }

    @Override
    public void close() {
        closed = true;
    }

    private record Fragment(int document, int offset, int column, int count) {
    }

    public static final class Builder {
        private final TokenCorpus corpus;
        private TokenCorpus lossMask;
        private int width = 128, vocabulary, padding, ignore = -100;
        private TokenPacking packing = TokenPacking.FILL_ROWS;
        private boolean selectedTargets;

        private Builder(TokenCorpus corpus) {
            this.corpus = Objects.requireNonNull(corpus);
        }

        public Builder sequenceLength(int value) {
            width = value;
            return this;
        }

        public Builder vocabularySize(int value) {
            vocabulary = value;
            return this;
        }

        public Builder paddingToken(int value) {
            padding = value;
            return this;
        }

        public Builder ignoreIndex(int value) {
            ignore = value;
            return this;
        }

        public Builder packDocuments(boolean value) {
            packing = value ? TokenPacking.FILL_ROWS : TokenPacking.NONE;
            return this;
        }

        public Builder packing(TokenPacking value) {
            packing = Objects.requireNonNull(value);
            return this;
        }

        /** Also materialize compact labels and flattened row indexes, without removing decoder context. */
        public Builder selectedTargets(boolean value) {
            selectedTargets = value;
            return this;
        }

        /**
         * Borrows matching 0/1 flags selecting original tokens as prediction targets, before shifting.
         */
        public Builder lossMask(TokenCorpus value) {
            lossMask = Objects.requireNonNull(value);
            return this;
        }

        public PackedTokenDataset build() {
            return new PackedTokenDataset(this);
        }
    }
}

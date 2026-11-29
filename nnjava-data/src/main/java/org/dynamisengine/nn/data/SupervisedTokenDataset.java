package org.dynamisengine.nn.data;

import org.dynamisengine.nn.runtime.ExecutionContext;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Copied SFT fixtures; disk workloads can supply two corpora to PackedTokenDataset.lossMask.
 */
public final class SupervisedTokenDataset implements SequenceDataset {
    private final TokenCorpus tokens, mask;
    private final PackedTokenDataset packed;

    private SupervisedTokenDataset(Builder builder) {
        tokens = TokenCorpus.of(builder.documents);
        mask = TokenCorpus.of(builder.masks);
        try {
            packed = PackedTokenDataset.builder(tokens).lossMask(mask).sequenceLength(builder.width).vocabularySize(builder.vocabulary)
                    .paddingToken(builder.padding).ignoreIndex(builder.ignore).packing(builder.packing).selectedTargets(builder.selectedTargets).build();
        } catch (RuntimeException | Error error) {
            closeHeap(tokens);
            closeHeap(mask);
            throw error;
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    private static void closeHeap(TokenCorpus value) {
        try {
            value.close();
        } catch (IOException error) {
            throw new UncheckedIOException(error);
        }
    }

    @Override
    public long size() {
        return packed.size();
    }

    @Override
    public Batch batch(ExecutionContext context, int[] indices) {
        return packed.batch(context, indices);
    }

    @Override
    public int sequenceLength(int index) {
        return packed.sequenceLength(index);
    }

    @Override
    public Batch batch(ExecutionContext context, int[] indices, int paddedLength) {
        return packed.batch(context, indices, paddedLength);
    }

    @Override
    public String checkpointIdentity() {
        return packed.checkpointIdentity();
    }

    @Override
    public void close() {
        packed.close();
        closeHeap(tokens);
        closeHeap(mask);
    }

    public static final class Builder {
        private final List<int[]> documents = new ArrayList<>(), masks = new ArrayList<>();
        private int width = 128, vocabulary, padding, ignore = -100;
        private TokenPacking packing = TokenPacking.FILL_ROWS;
        private boolean selectedTargets;

        private Builder() {
        }

        /**
         * Prompt includes any desired BOS; response includes any desired EOS.
         */
        public Builder example(int[] prompt, int[] response) {
            Objects.requireNonNull(prompt);
            Objects.requireNonNull(response);
            if (prompt.length == 0 || response.length == 0) {
                throw new IllegalArgumentException("Nonempty prompt and response required");
            }
            int[] tokens = new int[Math.addExact(prompt.length, response.length)];
            System.arraycopy(prompt, 0, tokens, 0, prompt.length);
            System.arraycopy(response, 0, tokens, prompt.length, response.length);
            boolean[] mask = new boolean[tokens.length];
            java.util.Arrays.fill(mask, prompt.length, mask.length, true);
            return example(tokens, mask);
        }

        /**
         * Flags align with original token positions, before next-token shifting.
         */
        public Builder example(int[] tokens, boolean[] lossMask) {
            Objects.requireNonNull(tokens);
            Objects.requireNonNull(lossMask);
            if (tokens.length != lossMask.length) {
                throw new IllegalArgumentException("Token/loss-mask lengths differ");
            }
            int[] copy = tokens.clone(), flags = new int[tokens.length];
            for (int i = 0; i < copy.length; i++) {
                if (copy[i] < 0) {
                    throw new IllegalArgumentException("Negative token ID");
                }
                flags[i] = lossMask[i] ? 1 : 0;
            }
            documents.add(copy);
            masks.add(flags);
            return this;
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

        /** Also emit selected_indices/selected_labels; dense tokens, labels and context fields remain available. */
        public Builder selectedTargets(boolean value) {
            selectedTargets = value;
            return this;
        }

        public SupervisedTokenDataset build() {
            return new SupervisedTokenDataset(this);
        }
    }
}

package org.dynamisengine.nn.data;

import org.dynamisengine.nn.runtime.ExecutionContext;

/**
 * Immutable positive input lengths and explicit padded materialization for sequence batching.
 * Length counts input positions, including unsupervised positions, rather than loss targets.
 */
public interface SequenceDataset extends Dataset {
    int sequenceLength(int index);

    /**
     * Materialize every selected row at the supplied width, rejecting truncation.
     */
    Batch batch(ExecutionContext context, int[] indices, int paddedLength);
}

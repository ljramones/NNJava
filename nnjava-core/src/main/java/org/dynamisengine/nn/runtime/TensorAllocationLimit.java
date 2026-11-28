package org.dynamisengine.nn.runtime;

/**
 * Per NNJava tensor buffer payload, not aggregate live storage, provider workspace or driver memory.
 */
public record TensorAllocationLimit(long maxBytes) {
    public TensorAllocationLimit {
        if (maxBytes < 0) {
            throw new IllegalArgumentException("Nonnegative tensor allocation limit required");
        }
    }

    public static TensorAllocationLimit unlimited() {
        return new TensorAllocationLimit(Long.MAX_VALUE);
    }
}

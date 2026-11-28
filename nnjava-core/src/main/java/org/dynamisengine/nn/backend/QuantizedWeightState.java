package org.dynamisengine.nn.backend;

/**
 * Optional frozen matrix storage. Import bytes are original little-endian GGML blocks.
 */
public interface QuantizedWeightState extends AutoCloseable {
    /**
     * Contiguous FP32 [m,columns] to FP32 [m,rows]; provider owns activation rounding policy.
     */
    Completion project(KernelTensor input, KernelTensor output);

    /**
     * Contiguous INT32 indices to FP32 rows, with invalid IDs reported through completion.
     */
    Completion gather(KernelTensor indices, KernelTensor output);

    /**
     * Physical packed weight bytes, excluding pipelines and temporary activations.
     */
    long residentBytes();

    @Override
    void close();

    enum Format {Q4_0}

    record Spec(Format format, int rows, int columns) {
        public Spec {
            java.util.Objects.requireNonNull(format);
            if (rows <= 0 || columns <= 0 || columns % 32 != 0) {
                throw new IllegalArgumentException("Q4_0 requires positive rows and columns divisible by 32");
            }
            Math.multiplyExact((long) rows, columns);
        }

        public long sourceBytes() {
            return Math.multiplyExact((long) rows * (columns / 32), 18);
        }
    }
}

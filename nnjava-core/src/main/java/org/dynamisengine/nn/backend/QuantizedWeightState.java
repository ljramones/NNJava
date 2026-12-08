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

    /** GGML block formats: elements per block and bytes per block. */
    enum Format {
        Q4_0(32, 18), Q4_K(256, 144), Q6_K(256, 210);

        private final int blockElements, blockBytes;

        Format(int blockElements, int blockBytes) {
            this.blockElements = blockElements;
            this.blockBytes = blockBytes;
        }

        public int blockElements() {
            return blockElements;
        }

        public int blockBytes() {
            return blockBytes;
        }
    }

    record Spec(Format format, int rows, int columns) {
        public Spec {
            java.util.Objects.requireNonNull(format);
            if (rows <= 0 || columns <= 0 || columns % format.blockElements() != 0) {
                throw new IllegalArgumentException(format + " requires positive rows and columns divisible by " + format.blockElements());
            }
            Math.multiplyExact((long) rows, columns);
        }

        public long sourceBytes() {
            return Math.multiplyExact((long) rows * (columns / format.blockElements()), format.blockBytes());
        }
    }
}

package org.dynamisengine.nn.pretrained;

/**
 * Unique resident weight payload and each imported source/expanded/packed payload; not total loading heap.
 */
public record WeightLoadLimits(long maxWeightBytes, long maxTensorBytes) {
    public WeightLoadLimits {
        if (maxWeightBytes < 0 || maxTensorBytes < 0 || maxTensorBytes > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Nonnegative weight/import limits required; import payload must fit a Java byte array");
        }
    }

    public static WeightLoadLimits defaults() {
        return new WeightLoadLimits(Long.MAX_VALUE, 256L * 1024 * 1024);
    }
}

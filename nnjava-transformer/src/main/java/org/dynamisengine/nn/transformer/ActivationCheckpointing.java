package org.dynamisengine.nn.transformer;

/**
 * Training execution policy; zero disables recomputation, positive values group adjacent decoder blocks.
 */
public record ActivationCheckpointing(int blocksPerSegment) {
    public ActivationCheckpointing {
        if (blocksPerSegment < 0) {
            throw new IllegalArgumentException("Nonnegative checkpoint segment size required");
        }
    }

    public static ActivationCheckpointing disabled() {
        return new ActivationCheckpointing(0);
    }

    public static ActivationCheckpointing everyBlock() {
        return new ActivationCheckpointing(1);
    }

    public static ActivationCheckpointing segmentsOf(int blocks) {
        if (blocks < 1) {
            throw new IllegalArgumentException("Positive checkpoint segment size required");
        }
        return new ActivationCheckpointing(blocks);
    }

    public boolean enabled() {
        return blocksPerSegment > 0;
    }
}

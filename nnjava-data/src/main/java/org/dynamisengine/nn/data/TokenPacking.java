package org.dynamisengine.nn.data;

/**
 * Packing policies for document-local next-token pairs and their loss masks.
 */
public enum TokenPacking {
    /**
     * Canonical sequence-length fragments, each in its own padded row.
     */
    NONE,
    /**
     * Fill rows greedily, introducing fragment/context boundaries when necessary.
     */
    FILL_ROWS,
    /**
     * Pack canonical fragments without splitting them, preserving unpacked contexts.
     */
    PRESERVE_CONTEXT
}

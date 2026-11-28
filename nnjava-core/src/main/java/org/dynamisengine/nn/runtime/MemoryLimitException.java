package org.dynamisengine.nn.runtime;

/**
 * A declared payload budget was exceeded. Preflight rejection does not submit numerical work.
 */
public final class MemoryLimitException extends IllegalArgumentException {
    private final String resource;
    private final long requiredBytes, limitBytes;

    public MemoryLimitException(String resource, long requiredBytes, long limitBytes) {
        super(resource + " requires " + requiredBytes + " bytes; limit is " + limitBytes + " bytes");
        this.resource = java.util.Objects.requireNonNull(resource);
        this.requiredBytes = requiredBytes;
        this.limitBytes = limitBytes;
    }

    public static void requireWithin(String resource, long requiredBytes, long limitBytes) {
        if (requiredBytes < 0 || limitBytes < 0) {
            throw new IllegalArgumentException("Nonnegative byte counts required");
        }
        if (requiredBytes > limitBytes) {
            throw new MemoryLimitException(resource, requiredBytes, limitBytes);
        }
    }

    public String resource() {
        return resource;
    }

    public long requiredBytes() {
        return requiredBytes;
    }

    public long limitBytes() {
        return limitBytes;
    }
}

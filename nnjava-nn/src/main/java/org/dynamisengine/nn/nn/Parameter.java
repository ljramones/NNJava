package org.dynamisengine.nn.nn;

import org.dynamisengine.nn.tensor.Tensor;

import java.util.Objects;

/**
 * Named ownership of an FP32 leaf, optionally frozen. value() returns an owned retained handle.
 */
public final class Parameter implements AutoCloseable {
    private final String name;
    private final Tensor value;
    private boolean closed;

    public Parameter(String name, Tensor value) {
        this.name = Objects.requireNonNull(name, "name");
        if (name.isBlank()) {
            throw new IllegalArgumentException("A parameter needs a name");
        }
        org.dynamisengine.nn.tensor.TensorAccess.validateParameter(value);
        this.value = value.retain();
    }

    public String name() {
        return name;
    }

    public Tensor value() {
        if (closed) {
            throw new IllegalStateException("Parameter is closed");
        }
        return value.retain();
    }

    public boolean isTrainable() {
        try (var tensor = value()) {
            return tensor.requiresGrad();
        }
    }

    /**
     * Shared leaf aliases change together; freezing clears any previous leaf gradient.
     */
    public Parameter trainable(boolean trainable) {
        try (var tensor = value()) {
            org.dynamisengine.nn.tensor.TensorAccess.trainable(tensor, trainable);
        }
        return this;
    }

    /**
     * Storage mutation generation, for invalidating inference state after weight updates.
     */
    public long mutationVersion() {
        if (closed) {
            throw new IllegalStateException("Parameter is closed");
        }
        return org.dynamisengine.nn.tensor.TensorAccess.storageVersion(value);
    }

    public void clearGradient() {
        try (Tensor tensor = value()) {
            tensor.clearGradient();
        }
    }

    @Override
    public void close() {
        if (!closed) {
            value.close();
            closed = true;
        }
    }
}

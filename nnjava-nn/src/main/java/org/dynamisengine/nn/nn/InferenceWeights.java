package org.dynamisengine.nn.nn;

import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.runtime.QuantizedWeights;
import org.dynamisengine.nn.tensor.Shape;

import java.util.Map;

/**
 * Explicit canonical parameter paths for frozen matrices. Borrowed until layers retain their handles.
 */
public final class InferenceWeights {
    private final Map<String, QuantizedWeights> matrices;
    private final String prefix;

    private InferenceWeights(Map<String, QuantizedWeights> matrices, String prefix) {
        this.matrices = matrices;
        this.prefix = prefix;
    }

    public static InferenceWeights of(Map<String, QuantizedWeights> matrices) {
        return new InferenceWeights(Map.copyOf(matrices), "");
    }

    public static InferenceWeights none() {
        return of(Map.of());
    }

    public long residentBytes() {
        var seen = new java.util.HashSet<Long>();
        long bytes = 0;
        for (var weight : matrices.values()) {
            if (seen.add(weight.storageId())) {
                bytes = Math.addExact(bytes, weight.residentBytes());
            }
        }
        return bytes;
    }

    public InferenceWeights scope(String name) {
        ModelBuild.name(name);
        return new InferenceWeights(matrices, prefix + name + ".");
    }

    /**
     * Validate every supplied binding before allocating any model parameters. Missing bindings use FP32 storage.
     */
    public void validate(ExecutionContext context, Map<String, Shape> expected) {
        ModelBuild.context(context);
        for (var entry : matrices.entrySet()) {
            var weight = entry.getValue();
            var spec = weight.specification();
            if (weight.executionContext() != context || !Shape.of(spec.rows(), spec.columns()).equals(expected.get(entry.getKey()))) {
                throw new IllegalArgumentException("Unknown, wrong-context or wrong-shape inference matrix: " + entry.getKey());
            }
        }
    }

    public Linear linear(ExecutionContext context, String name, int inputs, int outputs, long seed, boolean bias, ParameterInitialization initialization) {
        var weight = matrices.get(prefix + name + ".weight");
        if (weight != null && (weight.specification().columns() != inputs || weight.specification().rows() != outputs)) {
            throw new IllegalArgumentException("Frozen linear dimensions differ: " + prefix + name);
        }
        return weight == null ? new Linear(context, inputs, outputs, seed, bias, initialization) : new Linear(context, weight, bias);
    }

    public Embedding embedding(ExecutionContext context, String name, int vocabulary, int width, long seed, ParameterInitialization initialization) {
        var weight = matrices.get(prefix + name + ".weight");
        if (weight != null && (weight.specification().rows() != vocabulary || weight.specification().columns() != width)) {
            throw new IllegalArgumentException("Frozen embedding dimensions differ: " + prefix + name);
        }
        return weight == null ? new Embedding(context, vocabulary, width, seed, initialization) : new Embedding(context, weight);
    }
}

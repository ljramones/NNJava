package org.dynamisengine.nn.training;

import org.dynamisengine.nn.nn.Parameter;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

import java.util.*;
import java.util.function.Function;

public final class Gradients {
    private static final int MAX_BATCH_TENSORS = 256;
    // Bound queued finite-mask work; a single larger gradient still uses its normal reduction.
    private static final long MAX_BATCH_ELEMENTS = 8 * 1024 * 1024 / Float.BYTES;

    private Gradients() {
    }

    public static void requireFinite(Tensor gradient) {
        try (Tensor finite = Ops.isFinite(gradient); Tensor all = Ops.all(finite)) {
            if (!all.toBooleanArray()[0]) {
                throw new ArithmeticException("Nonfinite gradient; optimizer update aborted");
            }
        }
    }

    /**
     * Validate borrowed gradients with one compact flag readback per bounded batch/context.
     * No gradient is changed or closed; an empty collection needs no device work.
     */
    public static void requireFinite(Collection<Tensor> gradients) {
        List<Tensor> values = List.copyOf(gradients);
        for (List<Integer> batch : batches(values)) {
            try (Tensor flags = scalarResults(values, batch, gradient -> {
                try (Tensor finite = Ops.isFinite(gradient)) {
                    return Ops.all(finite);
                }
            })) {
                for (boolean finite : flags.toBooleanArray()) {
                    if (!finite) {
                        throw new ArithmeticException("Nonfinite gradient; optimizer update aborted");
                    }
                }
            }
        }
    }

    /**
     * Scales each unique accumulated leaf gradient once, outside a tape.
     */
    public static void scale(Collection<Parameter> parameters, float factor) {
        if (!Float.isFinite(factor) || factor <= 0) {
            throw new IllegalArgumentException("Positive finite gradient scale required");
        }
        Set<Long> seen = new HashSet<>();
        for (Parameter parameter : parameters) {
            try (Tensor value = parameter.value()) {
                if (seen.add(value.id()) && value.hasGradient()) {
                    try (Tensor gradient = value.gradient(); Tensor scaled = Ops.scale(gradient, factor)) {
                        value.context().assign(gradient, scaled);
                    }
                }
            }
        }
    }

    /**
     * Return the unclipped global norm and scale each unique gradient once.
     */
    public static double clipGlobalNorm(Collection<Parameter> parameters, double maximum) {
        if (!Double.isFinite(maximum) || maximum <= 0) {
            throw new IllegalArgumentException("Positive finite gradient norm required");
        }
        Set<Long> seen = new HashSet<>();
        List<Tensor> gradients = new ArrayList<>();
        try {
            for (Parameter parameter : parameters) {
                try (Tensor value = parameter.value()) {
                    if (seen.add(value.id()) && value.hasGradient()) {
                        Tensor gradient = value.gradient();
                        gradients.add(gradient);
                    }
                }
            }
            requireFinite(gradients);
            float[] magnitudes = new float[gradients.size()];
            for (List<Integer> batch : batches(gradients)) {
                try (Tensor packed = scalarResults(gradients, batch, Ops::norm)) {
                    float[] values = packed.toFloatArray();
                    for (int i = 0; i < values.length; i++) {
                        magnitudes[batch.get(i)] = values[i];
                    }
                }
            }
            double norm = 0;
            for (int i = 0; i < gradients.size(); i++) {
                double local = magnitudes[i];
                if (Double.isInfinite(local)) {
                    local = 0;
                    for (float component : gradients.get(i).toFloatArray()) {
                        local = Math.hypot(local, component);
                    }
                }
                norm = Math.hypot(norm, local);
            }
            float factor = (float) Math.min(1, maximum / norm);
            if (factor < 1) {
                for (Tensor gradient : gradients) {
                    try (Tensor scaled = Ops.scale(gradient, factor)) {
                        gradient.context().assign(gradient, scaled);
                    }
                }
            }
            return norm;
        } finally {
            gradients.forEach(Tensor::close);
        }
    }

    private static List<List<Integer>> batches(List<Tensor> gradients) {
        Map<ExecutionContext, List<Integer>> contexts = new LinkedHashMap<>();
        for (int i = 0; i < gradients.size(); i++) {
            contexts.computeIfAbsent(gradients.get(i).context(), ignored -> new ArrayList<>()).add(i);
        }
        List<List<Integer>> batches = new ArrayList<>();
        for (List<Integer> indices : contexts.values()) {
            List<Integer> batch = new ArrayList<>();
            long elements = 0;
            for (int index : indices) {
                long size = gradients.get(index).shape().elements();
                if (!batch.isEmpty() && (batch.size() == MAX_BATCH_TENSORS || size > MAX_BATCH_ELEMENTS - elements)) {
                    batches.add(batch);
                    batch = new ArrayList<>();
                    elements = 0;
                }
                batch.add(index);
                elements = Math.min(MAX_BATCH_ELEMENTS, elements + Math.min(size, MAX_BATCH_ELEMENTS));
            }
            if (!batch.isEmpty()) {
                batches.add(batch);
            }
        }
        return batches;
    }

    private static Tensor scalarResults(List<Tensor> gradients, List<Integer> batch,
                                        Function<Tensor, Tensor> operation) {
        List<Tensor> results = new ArrayList<>();
        try {
            for (int index : batch) {
                try (Tensor scalar = operation.apply(gradients.get(index))) {
                    results.add(Ops.reshape(scalar, Shape.of(1)));
                }
            }
            return results.size() == 1 ? results.getFirst().retain() : Ops.concat(0, results.toArray(Tensor[]::new));
        } finally {
            results.forEach(Tensor::close);
        }
    }
}

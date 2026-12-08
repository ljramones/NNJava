package org.dynamisengine.nn.nn;

import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Projection over the last axis; weights are [outputs, inputs].
 */
public final class Linear extends AbstractModule implements UnaryModule {
    private final long inputFeatures;
    private final long outputFeatures;
    private final Parameter weight;
    private final Parameter bias;
    private org.dynamisengine.nn.runtime.QuantizedWeights frozen;
    private LoraAdapter lora;
    private Tensor mergeBackup;
    private long mergedBaseVersion, mergedDownVersion, mergedUpVersion;

    /**
     * Frozen provider matrix; retains storage, with no FP32 weight allocation or gradient parameter.
     */
    public Linear(ExecutionContext context, org.dynamisengine.nn.runtime.QuantizedWeights weight, boolean withBias) {
        super(context);
        if (weight.executionContext() != context) {
            throw new IllegalArgumentException("Weight belongs to another context");
        }
        var spec = weight.specification();
        inputFeatures = spec.columns();
        outputFeatures = spec.rows();
        this.weight = null;
        frozen = weight.retain();
        try {
            bias = withBias ? constantParameter("bias", Shape.of(outputFeatures), 0) : null;
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
        training(false);
    }

    public Linear(ExecutionContext context, long inputs, long outputs, long seed) {
        this(context, inputs, outputs, seed, true);
    }

    public Linear(ExecutionContext context, long inputs, long outputs, long seed, boolean withBias) {
        this(context, inputs, outputs, seed, withBias, ParameterInitialization.DEFAULT);
    }

    public Linear(ExecutionContext context, long inputs, long outputs, long seed, boolean withBias, ParameterInitialization initialization) {
        super(context);
        if (inputs <= 0 || outputs <= 0) {
            throw new IllegalArgumentException("Positive feature counts required");
        }
        inputFeatures = inputs;
        outputFeatures = outputs;
        try (Tensor initial = java.util.Objects.requireNonNull(initialization).normal(context, Shape.of(outputs, inputs), seed, (float) Math.sqrt(1.0 / inputs))) {
            weight = register("weight", initial);
        }
        try {
            bias = withBias ? constantParameter("bias", Shape.of(outputs), 0) : null;
        } catch (RuntimeException error) {
            close();
            throw error;
        }
    }

    /**
     * Share an existing trainable matrix, retaining independent ownership of its value.
     */
    public Linear(ExecutionContext context, Parameter sharedWeight, boolean withBias) {
        super(context);
        try (Tensor shared = sharedWeight.value()) {
            context.requireContext(shared);
            if (shared.shape().rank() != 2) {
                throw new IllegalArgumentException("Shared weight must be a matrix");
            }
            outputFeatures = shared.shape().dimension(0);
            inputFeatures = shared.shape().dimension(1);
            if (outputFeatures == 0 || inputFeatures == 0) {
                throw new IllegalArgumentException("Empty shared weight");
            }
            weight = register("weight", shared);
        }
        try {
            bias = withBias ? constantParameter("bias", Shape.of(outputFeatures), 0) : null;
        } catch (RuntimeException error) {
            close();
            throw error;
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    @Override
    public Tensor forward(Tensor input) {
        ensureOpen();
        if (mergeBackup != null) {
            validateMerged();
            return project(input);
        }
        if (lora == null) {
            return project(input);
        }
        try (var base = project(input); var delta = lora.forward(input)) {
            return Ops.add(base, delta);
        }
    }

    private Tensor project(Tensor input) {
        ensureOpen();
        if (frozen != null) {
            if (isTraining()) {
                throw new IllegalStateException("Quantized linear layers require evaluation mode");
            }
            try (var projected = frozen.project(input)) {
                if (bias == null) {
                    return projected.retain();
                }
                try (var b = bias.value()) {
                    return Ops.add(projected, b);
                }
            }
        }
        context.requireContext(input);
        Shape shape = input.shape();
        if (shape.rank() < 1 || shape.dimension(shape.rank() - 1) != inputFeatures) {
            throw new IllegalArgumentException("Linear last axis must equal " + inputFeatures);
        }
        Shape result = shape.prefix(shape.rank() - 1).append(outputFeatures);
        try (Tensor packed = Ops.contiguous(input); Tensor matrix = Ops.reshape(packed, Shape.of(shape.elements() / inputFeatures, inputFeatures));
             Tensor w = weight.value(); Tensor transposed = Ops.transpose(w); Tensor projected = Ops.matmul(matrix, transposed);
             Tensor shaped = Ops.reshape(projected, result)) {
            if (bias == null) {
                return shaped.retain();
            }
            try (Tensor b = bias.value()) {
                return Ops.add(shaped, b);
            }
        }
    }

    @Override
    public void close() {
        try {
            super.close();
        } finally {
            if (mergeBackup != null) {
                mergeBackup.close();
                mergeBackup = null;
            }
            if (frozen != null) {
                frozen.close();
            }
        }
    }

    @Override
    public boolean hasFrozenWeights() {
        ensureOpen();
        return frozen != null;
    }

    public long inputFeatures() {
        ensureOpen();
        return inputFeatures;
    }

    public long outputFeatures() {
        ensureOpen();
        return outputFeatures;
    }

    LoraAdapter adapter() {
        ensureOpen();
        return lora;
    }

    Parameter baseWeight() {
        ensureOpen();
        if (frozen != null) {
            throw new UnsupportedOperationException("QLoRA is not supported");
        }
        return weight;
    }

    void attach(LoraAdapter value) {
        if (lora != null || frozen != null) {
            throw new IllegalStateException("Linear already adapted or quantized");
        }
        lora = register("lora", value);
    }

    void detach(LoraAdapter value) {
        removeChild("lora", value);
        lora = null;
        value.close();
    }

    boolean merged() {
        ensureOpen();
        return mergeBackup != null;
    }

    void validateMerge() {
        ensureOpen();
        if (lora == null || isTraining() || !lora.evaluationMode() || context.activeTape() != null || weight.isTrainable()) {
            throw new IllegalStateException("Merge requires a frozen base, evaluation mode and no gradient tape");
        }
        try (var value = weight.value()) {
            org.dynamisengine.nn.tensor.TensorAccess.validateTrainability(value);
        }
        if (mergeBackup != null) {
            validateMerged();
        }
    }

    void merge() {
        validateMerge();
        if (mergeBackup != null) {
            return;
        }
        try (var value = weight.value()) {
            Tensor backup = Ops.copy(value);
            try (var delta = lora.delta(); var combined = Ops.add(value, delta)) {
                context.assign(value, combined);
                context.synchronize();
                mergeBackup = backup;
                mergedBaseVersion = weight.mutationVersion();
                mergedDownVersion = lora.down.mutationVersion();
                mergedUpVersion = lora.up.mutationVersion();
            } finally {
                if (mergeBackup != backup) {
                    backup.close();
                }
            }
        }
    }

    void validateUnmerge() {
        ensureOpen();
        if (context.activeTape() != null) {
            throw new IllegalStateException("Unmerge outside a gradient tape");
        }
        if (mergeBackup != null && weight.mutationVersion() != mergedBaseVersion) {
            throw new IllegalStateException("Merged base was modified; cannot overwrite newer weights");
        }
    }

    void unmerge() {
        validateUnmerge();
        if (mergeBackup == null) {
            return;
        }
        try (var value = weight.value()) {
            context.assign(value, mergeBackup);
            context.synchronize();
        }
        mergeBackup.close();
        mergeBackup = null;
    }

    private void validateMerged() {
        if (isTraining() || !lora.evaluationMode() || context.activeTape() != null || weight.mutationVersion() != mergedBaseVersion
                || lora.down.mutationVersion() != mergedDownVersion || lora.up.mutationVersion() != mergedUpVersion) {
            throw new IllegalStateException("Merged projection changed or training requested; unmerge before continuing");
        }
    }

    @Override
    public void training(boolean value) {
        if (value && mergeBackup != null) {
            throw new IllegalStateException("Unmerge before training");
        }
        super.training(value);
    }

    @Override
    public void validatePersistentState() {
        ensureOpen();
        if (mergeBackup != null) {
            throw new IllegalStateException("Unmerge before saving/restoring model state");
        }
        children().values().forEach(Module::validatePersistentState);
    }

    public record Definition(String name, long inputFeatures, long outputFeatures, boolean bias, long seed)
            implements ModelDefinition<Linear> {
        public Definition {
            ModelBuild.name(name);
            if (inputFeatures <= 0 || outputFeatures <= 0) {
                throw new IllegalArgumentException("Positive feature counts required");
            }
            Shape.of(outputFeatures, inputFeatures);
        }

        public static Definition fromSpec(org.dynamisengine.nn.model.ComponentSpec spec) {
            spec.require("nnjava.linear", 1, "inputs", "outputs", "bias", "seed");
            if (!spec.children().isEmpty()) {
                throw new IllegalArgumentException("Linear definition cannot have children");
            }
            return new Definition(spec.name(), spec.longValue("inputs"), spec.longValue("outputs"), spec.booleanValue("bias"), spec.longValue("seed"));
        }

        @Override
        public void validate(ExecutionContext context) {
            validate(context, ParameterInitialization.DEFAULT);
        }

        @Override
        public void validate(ExecutionContext context, ParameterInitialization initialization) {
            ModelBuild.context(context);
            java.util.Objects.requireNonNull(initialization).validate(context, name + ".weight", Shape.of(outputFeatures, inputFeatures));
            if (bias) {
                ModelBuild.parameter(context, name + ".bias", Shape.of(outputFeatures), false);
            }
            ModelBuild.require(context, name, org.dynamisengine.nn.tensor.DType.FP32,
                    org.dynamisengine.nn.backend.Operation.COPY, org.dynamisengine.nn.backend.Operation.FILL,
                    org.dynamisengine.nn.backend.Operation.MATMUL, org.dynamisengine.nn.backend.Operation.SUM_TO);
            if (bias) {
                ModelBuild.require(context, name, org.dynamisengine.nn.tensor.DType.FP32, org.dynamisengine.nn.backend.Operation.ADD);
            }
        }

        @Override
        public Linear build(ExecutionContext context) {
            validate(context);
            return new Linear(context, inputFeatures, outputFeatures, seed, bias);
        }

        @Override
        public Linear build(ExecutionContext context, ParameterInitialization initialization) {
            validate(context, initialization);
            return new Linear(context, inputFeatures, outputFeatures, seed, bias, initialization);
        }

        @Override
        public org.dynamisengine.nn.model.ComponentSpec specification() {
            return new org.dynamisengine.nn.model.ComponentSpec("nnjava.linear", 1, name,
                    java.util.Map.of("inputs", Long.toString(inputFeatures), "outputs", Long.toString(outputFeatures),
                            "bias", Boolean.toString(bias), "seed", Long.toString(seed)), java.util.List.of());
        }
    }

    public static final class Builder {
        private String name = "linear";
        private long inputs, outputs, seed;
        private boolean bias = true;

        private Builder() {
        }

        public Builder name(String value) {
            ModelBuild.name(value);
            name = value;
            return this;
        }

        public Builder inputFeatures(long value) {
            inputs = value;
            return this;
        }

        public Builder outputFeatures(long value) {
            outputs = value;
            return this;
        }

        public Builder bias(boolean value) {
            bias = value;
            return this;
        }

        public Builder seed(long value) {
            seed = value;
            return this;
        }

        public Definition define() {
            return new Definition(name, inputs, outputs, bias, seed);
        }

        public Linear build(ExecutionContext context) {
            return define().build(context);
        }

        public Linear build(ExecutionContext context, ParameterInitialization initialization) {
            return define().build(context, initialization);
        }
    }

    @Override
    protected java.util.Map<String, org.dynamisengine.nn.runtime.QuantizedWeights> localFrozenWeights() {
        return frozen == null ? java.util.Map.of() : java.util.Map.of("weight", frozen);
    }
}

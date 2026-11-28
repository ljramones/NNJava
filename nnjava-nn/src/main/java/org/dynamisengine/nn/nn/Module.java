package org.dynamisengine.nn.nn;

import java.util.Map;

/**
 * Base contract for user-defined modules. Implementations own their registered parameters.
 */
public interface Module extends AutoCloseable {
    Map<String, Parameter> namedParameters();

    /**
     * Monotonic module-tree generation, used by cached sessions.
     */
    default long structureVersion() {
        return children().values().stream().mapToLong(Module::structureVersion).sum();
    }

    default Map<String, Parameter> trainableParameters() {
        return Parameters.trainable(this);
    }

    /**
     * Check that named parameter/state archives represent the current execution state.
     */
    default void validatePersistentState() {
        children().values().forEach(Module::validatePersistentState);
    }

    default Map<String, Module> children() {
        return Map.of();
    }

    /**
     * Whether inference storage exists outside namedParameters; ordinary StateDict cannot represent it.
     */
    default boolean hasFrozenWeights() {
        return children().values().stream().anyMatch(Module::hasFrozenWeights);
    }

    default Map<String, String> configuration() {
        return Map.of("$type", getClass().getName());
    }

    /**
     * Training execution policies, separate from architecture and model-only weights.
     */
    default Map<String, String> trainingConfiguration() {
        var result = new java.util.LinkedHashMap<String, String>();
        children().forEach((prefix, child) -> child.trainingConfiguration().forEach((name, value) -> result.put(prefix + "." + name, value)));
        return Map.copyOf(result);
    }

    default Map<String, Long> trainingState() {
        return Map.of("$training", isTraining() ? 1L : 0L);
    }

    default void validateTrainingState(Map<String, Long> state) {
        if (!state.keySet().equals(trainingState().keySet()) || state.get("$training") < 0 || state.get("$training") > 1) {
            throw new IllegalArgumentException("Incompatible module training state");
        }
    }

    default void restoreTrainingState(Map<String, Long> state) {
        validateTrainingState(state);
        training(state.get("$training") == 1);
    }

    boolean isTraining();

    void training(boolean training);

    @Override
    void close();
}

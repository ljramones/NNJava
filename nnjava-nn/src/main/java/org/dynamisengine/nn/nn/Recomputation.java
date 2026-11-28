package org.dynamisengine.nn.nn;

import org.dynamisengine.nn.tensor.Tensor;

import java.util.*;
import java.util.function.Function;

/**
 * Activation checkpointing for explicit module regions; borrows modules and input handles.
 */
public final class Recomputation {
    private Recomputation() {
    }

    public static Tensor forward(UnaryModule module, Tensor input) {
        return apply(List.of(module), List.of(input), values -> module.forward(values.getFirst()));
    }

    /**
     * Declare every module used by the function and use its supplied tensor arguments.
     * All mutable/random state must participate in Module.trainingState(). No external side effects.
     */
    public static Tensor apply(List<? extends Module> modules, List<Tensor> inputs, Function<List<Tensor>, Tensor> forward) {
        modules = List.copyOf(modules);
        inputs = List.copyOf(inputs);
        Objects.requireNonNull(forward);
        if (modules.isEmpty() || inputs.isEmpty()) {
            throw new IllegalArgumentException("A module region and boundary input are required");
        }
        var context = inputs.getFirst().context();
        var tape = context.activeTape();
        if (tape == null) {
            return forward.apply(inputs);
        }
        var states = modules.stream().map(State::new).toList();
        var parameters = new ArrayList<Tensor>();
        try {
            for (var module : modules) {
                module.validatePersistentState();
                if (module.hasFrozenWeights()) {
                    throw new UnsupportedOperationException("Recomputation requires ordinary FP32 parameter storage");
                }
                module.namedParameters().values().forEach(parameter -> parameters.add(parameter.value()));
            }
            return tape.checkpoint(inputs, parameters, new Function<>() {
                private boolean initial = true;
                private List<Map<String, Long>> after;

                @Override
                public Tensor apply(List<Tensor> values) {
                    if (initial) {
                        initial = false;
                        try {
                            Tensor result = Objects.requireNonNull(forward.apply(values));
                            try {
                                after = states.stream().map(state -> Map.copyOf(state.module.trainingState())).toList();
                                return result;
                            } catch (RuntimeException | Error error) {
                                result.close();
                                throw error;
                            }
                        } catch (RuntimeException | Error error) {
                            restore(states, states.stream().map(state -> state.before).toList(), error);
                            throw error;
                        }
                    }
                    states.forEach(State::validate);
                    var current = states.stream().map(state -> Map.copyOf(state.module.trainingState())).toList();
                    Tensor result = null;
                    Throwable failure = null;
                    try {
                        restore(states, states.stream().map(state -> state.before).toList(), null);
                        result = Objects.requireNonNull(forward.apply(values));
                        for (int i = 0; i < states.size(); i++) {
                            if (!after.get(i).equals(states.get(i).module.trainingState())) {
                                throw new IllegalStateException("Checkpoint forward changed its state transition");
                            }
                        }
                        return result;
                    } catch (RuntimeException | Error error) {
                        failure = error;
                        if (result != null) {
                            result.close();
                        }
                        throw error;
                    } finally {
                        restore(states, current, failure);
                    }
                }
            });
        } finally {
            parameters.forEach(Tensor::close);
        }
    }

    private static void restore(List<State> states, List<Map<String, Long>> values, Throwable failure) {
        for (int i = 0; i < states.size(); i++) {
            try {
                states.get(i).module.restoreTrainingState(values.get(i));
            } catch (RuntimeException | Error cleanup) {
                if (failure == null) {
                    throw cleanup;
                }
                if (cleanup != failure) {
                    failure.addSuppressed(cleanup);
                }
            }
        }
    }

    private static final class State {
        final Module module;
        final long structure;
        final Map<String, Long> before, bindings;
        final Map<String, String> configuration, execution;

        State(Module module) {
            this.module = module;
            structure = module.structureVersion();
            before = Map.copyOf(module.trainingState());
            configuration = Map.copyOf(module.configuration());
            execution = Map.copyOf(module.trainingConfiguration());
            bindings = bindings(module);
        }

        static Map<String, Long> bindings(Module module) {
            var result = new LinkedHashMap<String, Long>();
            module.namedParameters().forEach((name, parameter) -> {
                try (var value = parameter.value()) {
                    result.put(name, value.id());
                }
            });
            return result;
        }

        void validate() {
            if (structure != module.structureVersion() || !configuration.equals(module.configuration())
                    || !execution.equals(module.trainingConfiguration()) || !bindings.equals(bindings(module))) {
                throw new IllegalStateException("Checkpoint module structure/configuration changed");
            }
        }
    }
}

package org.dynamisengine.nn.nn;

import org.dynamisengine.nn.backend.Operation;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.TensorAccess;

import java.util.*;
import java.util.function.Predicate;

/**
 * Attaches owned low-rank branches to existing FP32 Linear modules. This handle borrows the model.
 */
public final class Lora {
    private final Module model;
    private final Definition definition;
    private final Map<String, Linear> layers;

    private Lora(Module model, Definition definition, Map<String, Linear> layers) {
        this.model = model;
        this.definition = definition;
        this.layers = Collections.unmodifiableMap(new LinkedHashMap<>(layers));
    }

    public static Builder builder(Module model) {
        return new Builder(model);
    }

    public static String prefix(String target) {
        return target.equals("$") ? "lora." : target + ".lora.";
    }

    private static Map<String, Module> modules(Module model) {
        var result = new LinkedHashMap<String, Module>();
        collect(model, "$", result, new IdentityHashMap<>());
        return result;
    }

    private static void collect(Module module, String path, Map<String, Module> result, IdentityHashMap<Module, Boolean> seen) {
        if (seen.put(module, true) != null) {
            throw new IllegalArgumentException("LoRA requires distinct module instances per path; shared parameters are supported");
        }
        result.put(path, module);
        module.children().forEach((name, child) -> collect(child, path.equals("$") ? name : path + "." + name, result, seen));
    }

    public Module model() {
        return model;
    }

    public Definition definition() {
        return definition;
    }

    public Map<String, Parameter> adapterParameters() {
        var result = new LinkedHashMap<String, Parameter>();
        layers.forEach((path, linear) -> linear.adapter().namedParameters().forEach((name, parameter) -> result.put(prefix(path) + name, parameter)));
        return Collections.unmodifiableMap(result);
    }

    public Map<String, Parameter> baseParameters() {
        var result = new LinkedHashMap<>(model.namedParameters());
        result.keySet().removeAll(adapterParameters().keySet());
        return Collections.unmodifiableMap(result);
    }

    public boolean isMerged() {
        return layers.values().stream().anyMatch(Linear::merged);
    }

    public void requireUnmerged() {
        model.validatePersistentState();
        if (isMerged()) {
            throw new IllegalStateException("Unmerge adapters first");
        }
    }

    public void merge() {
        if (modules(model).values().stream().anyMatch(Module::isTraining)) {
            throw new IllegalStateException("Merge requires model evaluation mode");
        }
        var counts = new HashMap<Long, Integer>();
        model.namedParameters().values().forEach(parameter -> {
            try (var value = parameter.value()) {
                counts.merge(value.id(), 1, Integer::sum);
            }
        });
        for (var linear : layers.values()) {
            linear.validateMerge();
            try (var value = linear.baseWeight().value()) {
                if (counts.get(value.id()) != 1) {
                    throw new IllegalStateException("Cannot merge into a tied/shared base weight; use unmerged inference");
                }
            }
        }
        layers.values().forEach(Linear::merge);
    }

    public void unmerge() {
        layers.values().forEach(Linear::validateUnmerge);
        layers.values().forEach(Linear::unmerge);
    }

    public record Definition(int rank, float alpha, float dropout, long seed, boolean freezeBase,
                             List<String> targets) {
        public Definition {
            if (rank < 1 || !Float.isFinite(alpha) || alpha <= 0 || alpha / rank == 0 || !Float.isFinite(dropout) || dropout < 0 || dropout >= 1) {
                throw new IllegalArgumentException("Invalid LoRA rank, alpha or dropout");
            }
            targets = List.copyOf(new TreeSet<>(targets));
            if (targets.isEmpty() || targets.stream().anyMatch(String::isBlank)) {
                throw new IllegalArgumentException("Explicit nonempty LoRA targets required");
            }
        }

        public static Definition fromMetadata(Map<String, String> values) {
            if (!"1".equals(values.get("lora.version")) || !Set.of("true", "false").contains(values.get("lora.freezeBase"))) {
                throw new IllegalArgumentException("Unknown LoRA definition metadata");
            }
            int count = Integer.parseInt(values.get("lora.targetCount"));
            if (count < 1 || count > values.size()) {
                throw new IllegalArgumentException("Invalid LoRA target count");
            }
            var targets = new ArrayList<String>();
            for (int i = 0; i < count; i++) {
                targets.add(Objects.requireNonNull(values.get("lora.target." + i)));
            }
            if (new HashSet<>(targets).size() != count) {
                throw new IllegalArgumentException("Duplicate LoRA target");
            }
            var definition = new Definition(Integer.parseInt(values.get("lora.rank")), Float.parseFloat(values.get("lora.alpha")), Float.parseFloat(values.get("lora.dropout")),
                    Long.parseLong(values.get("lora.seed")), Boolean.parseBoolean(values.get("lora.freezeBase")), targets);
            if (!definition.metadata().keySet().equals(values.keySet())) {
                throw new IllegalArgumentException("Unknown LoRA definition fields");
            }
            return definition;
        }

        private Map<String, Linear> resolve(Module model, boolean requireUnadapted) {
            if (model.hasFrozenWeights()) {
                throw new UnsupportedOperationException("LoRA currently requires FP32 base weights; QLoRA is separate");
            }
            var all = modules(model);
            var result = new LinkedHashMap<String, Linear>();
            if (requireUnadapted && all.values().stream().anyMatch(value -> value instanceof Linear linear && linear.adapter() != null)) {
                throw new IllegalStateException("Model already has LoRA; rebuild its base before applying another definition");
            }
            for (String target : targets) {
                if (!(all.get(target) instanceof Linear linear)) {
                    throw new IllegalArgumentException("LoRA target is not an FP32 Linear: " + target);
                }
                linear.baseWeight();
                result.put(target, linear);
            }
            for (var parameter : model.namedParameters().values()) {
                try (var value = parameter.value()) {
                    TensorAccess.validateTrainability(value);
                }
            }
            return result;
        }

        public Map<String, Shape> adapterShapes(Module model) {
            var result = new LinkedHashMap<String, Shape>();
            resolve(model, false).forEach((path, linear) -> {
                result.put(prefix(path) + "down", Shape.of(rank, linear.inputFeatures()));
                result.put(prefix(path) + "up", Shape.of(linear.outputFeatures(), rank));
            });
            return Collections.unmodifiableMap(result);
        }

        public Lora applyTo(Module model) {
            return applyTo(model, ParameterInitialization.DEFAULT);
        }

        public Lora applyTo(Module model, ParameterInitialization initialization) {
            Objects.requireNonNull(initialization);
            var selected = resolve(model, true);
            for (var entry : selected.entrySet()) {
                var linear = entry.getValue();
                try (var weight = linear.baseWeight().value()) {
                    var context = weight.context();
                    initialization.validate(context, entry.getKey() + ".lora.down", Shape.of(rank, linear.inputFeatures()));
                    ModelBuild.parameter(context, entry.getKey() + ".lora.up", Shape.of(linear.outputFeatures(), rank), false);
                    ModelBuild.require(context, entry.getKey() + ".lora", DType.FP32, Operation.COPY, Operation.FILL, Operation.MATMUL, Operation.ADD, Operation.SCALE, Operation.SUM_TO);
                    new Layers.DropoutSpec(dropout).validate(context, Shape.of(linear.inputFeatures()), entry.getKey() + ".lora.dropout");
                }
            }
            var created = new LinkedHashMap<String, LoraAdapter>();
            try {
                for (var entry : selected.entrySet()) {
                    try (var weight = entry.getValue().baseWeight().value()) {
                        created.put(entry.getKey(), new LoraAdapter(weight.context(), entry.getValue().inputFeatures(), entry.getValue().outputFeatures(), this, ModelBuild.seed(seed, entry.getKey()), initialization));
                    }
                }
                created.forEach((path, adapter) -> selected.get(path).attach(adapter));
                var result = new Lora(model, this, selected);
                if (freezeBase) {
                    var names = result.adapterParameters().keySet();
                    Parameters.trainOnly(model, names::contains);
                }
                return result;
            } catch (RuntimeException | Error error) {
                created.forEach((path, adapter) -> {
                    try {
                        if (selected.get(path).adapter() == adapter) {
                            selected.get(path).detach(adapter);
                        } else {
                            adapter.close();
                        }
                    } catch (RuntimeException cleanup) {
                        error.addSuppressed(cleanup);
                        adapter.close();
                    }
                });
                throw error;
            }
        }

        public Map<String, String> metadata() {
            var values = new LinkedHashMap<String, String>();
            values.put("lora.version", "1");
            values.put("lora.rank", Integer.toString(rank));
            values.put("lora.alpha", Float.toHexString(alpha));
            values.put("lora.dropout", Float.toHexString(dropout));
            values.put("lora.seed", Long.toString(seed));
            values.put("lora.freezeBase", Boolean.toString(freezeBase));
            values.put("lora.targetCount", Integer.toString(targets.size()));
            for (int i = 0; i < targets.size(); i++) {
                values.put("lora.target." + i, targets.get(i));
            }
            return Collections.unmodifiableMap(values);
        }
    }

    public static final class Builder {
        private final Module model;
        private final Set<String> targets = new LinkedHashSet<>(), suffixes = new LinkedHashSet<>();
        private int rank = 8;
        private Float alpha;
        private float dropout;
        private long seed;
        private boolean freezeBase = true;
        private ParameterInitialization initialization = ParameterInitialization.DEFAULT;
        private Predicate<String> selection;

        private Builder(Module model) {
            this.model = Objects.requireNonNull(model);
        }

        public Builder targets(String... paths) {
            targets.addAll(List.of(paths));
            return this;
        }

        public Builder targetSuffixes(String... values) {
            suffixes.addAll(List.of(values));
            return this;
        }

        public Builder matching(Predicate<String> predicate) {
            selection = Objects.requireNonNull(predicate);
            return this;
        }

        public Builder rank(int value) {
            rank = value;
            return this;
        }

        public Builder alpha(float value) {
            alpha = value;
            return this;
        }

        public Builder dropout(float value) {
            dropout = value;
            return this;
        }

        public Builder seed(long value) {
            seed = value;
            return this;
        }

        public Builder freezeBase(boolean value) {
            freezeBase = value;
            return this;
        }

        public Builder initialization(ParameterInitialization value) {
            initialization = Objects.requireNonNull(value);
            return this;
        }

        public Definition define() {
            var all = modules(model);
            var selected = new LinkedHashSet<>(targets);
            for (String suffix : suffixes) {
                if (suffix.isBlank()) {
                    throw new IllegalArgumentException("Nonempty target suffix required");
                }
                var matches = all.entrySet().stream().filter(entry -> entry.getValue() instanceof Linear
                        && (entry.getKey().equals(suffix) || entry.getKey().endsWith("." + suffix))).map(Map.Entry::getKey).toList();
                if (matches.isEmpty()) {
                    throw new IllegalArgumentException("LoRA suffix matched no Linear: " + suffix);
                }
                selected.addAll(matches);
            }
            if (selection != null) {
                all.forEach((path, module) -> {
                    if (module instanceof Linear && selection.test(path)) {
                        selected.add(path);
                    }
                });
            }
            var result = new Definition(rank, alpha == null ? rank : alpha, dropout, seed, freezeBase, List.copyOf(selected));
            result.resolve(model, true);
            return result;
        }

        public Lora apply() {
            return define().applyTo(model, initialization);
        }
    }
}

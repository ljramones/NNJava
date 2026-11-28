package org.dynamisengine.nn.nn;

import org.dynamisengine.nn.tensor.TensorAccess;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.*;
import java.util.function.Predicate;

/**
 * Explicit alias-aware trainable-parameter selection, configured before optimizer construction.
 */
public final class Parameters {
    private Parameters() {
    }

    public static Map<String, Parameter> trainable(Module model) {
        var result = new LinkedHashMap<String, Parameter>();
        model.namedParameters().forEach((name, parameter) -> {
            if (parameter.isTrainable()) {
                result.put(name, parameter);
            }
        });
        return Collections.unmodifiableMap(result);
    }

    public static void trainOnly(Module model, String... names) {
        var requested = Set.of(names);
        if (requested.isEmpty() || !model.namedParameters().keySet().containsAll(requested)) {
            throw new IllegalArgumentException("Unknown or empty trainable parameter names");
        }
        trainOnly(model, requested::contains);
    }

    public static void trainOnly(Module model, Predicate<String> selection) {
        configure(model, Objects.requireNonNull(selection), true);
    }

    public static void freeze(Module model) {
        configure(model, name -> false, false);
    }

    public static void unfreeze(Module model) {
        configure(model, name -> true, false);
    }

    private static void configure(Module model, Predicate<String> selection, boolean requireMatch) {
        var selected = new HashSet<Long>();
        var unique = new LinkedHashMap<Long, Parameter>();
        for (var entry : model.namedParameters().entrySet()) {
            try (var value = entry.getValue().value()) {
                TensorAccess.validateTrainability(value);
                unique.putIfAbsent(value.id(), entry.getValue());
                if (selection.test(entry.getKey())) {
                    selected.add(value.id());
                }
            }
        }
        if (requireMatch && selected.isEmpty()) {
            throw new IllegalArgumentException("Trainable selection matched no parameters");
        }
        unique.forEach((id, parameter) -> parameter.trainable(selected.contains(id)));
    }

    public static String trainabilitySignature(Module model) {
        try {
            var digest = MessageDigest.getInstance("SHA-256");
            var owners = new HashMap<Long, String>();
            for (var entry : new TreeMap<>(model.namedParameters()).entrySet()) {
                try (var value = entry.getValue().value()) {
                    String canonical = owners.computeIfAbsent(value.id(), id -> entry.getKey());
                    digest.update((entry.getKey() + "\0" + canonical + "\0" + value.dtype() + ":" + value.shape() + ":" + value.requiresGrad() + "\n").getBytes(StandardCharsets.UTF_8));
                }
            }
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException(impossible);
        }
    }
}

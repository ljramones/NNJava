package org.dynamisengine.nn.tokenizers.burrtoken;

import org.dynamisengine.nn.tokenizers.Tokenizer;
import org.dynamisengine.nn.tokenizers.TokenizerProvider;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.Map;
import java.util.Set;

/**
 * {@code TokenizerProviders.create("burrtoken", Map.of("profile", "smollm2-135m", "tokenizer", "/path/tokenizer.json"))}.
 * The profile pins the exact tokenizer file and BurrToken definition; anything else is refused, never substituted.
 */
public final class BurrTokenProvider implements TokenizerProvider {
    public static final String ID = "burrtoken";

    @Override
    public String id() {
        return ID;
    }

    @Override
    public Tokenizer create(Map<String, String> configuration) {
        if (!configuration.keySet().equals(Set.of("profile", "tokenizer"))) {
            throw new IllegalArgumentException("burrtoken requires exactly the profile and tokenizer settings");
        }
        var profile = Profile.named(configuration.get("profile"));
        try {
            return BurrTokenTokenizer.load(profile, Path.of(configuration.get("tokenizer")));
        } catch (IOException failure) {
            throw new UncheckedIOException(failure);
        }
    }
}

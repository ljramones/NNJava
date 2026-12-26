package example;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;
import java.util.TreeMap;

import org.dynamisengine.nn.tokenizers.TokenizerProviders;

/** External consumer: selects the optional provider by ID only; the application never names its classes. */
public final class Main {
    public static void main(String[] args) throws Exception {
        String file = Path.of(args[0]).toString();
        System.out.println("module " + Main.class.getModule().getName());
        System.out.println("providers " + TokenizerProviders.available());
        try (var tokenizer = TokenizerProviders.create("burrtoken", Map.of("profile", "smollm2-135m", "tokenizer", file))) {
            System.out.println("ids " + Arrays.toString(tokenizer.encode("Hello world 2026")));
            System.out.println("provenance " + new TreeMap<>(tokenizer.provenance()));
        }
        try {
            TokenizerProviders.create("burrtoken", Map.of("profile", "smollm", "tokenizer", file)).close();
            System.out.println("UNEXPECTED: family name accepted");
        } catch (IllegalArgumentException refused) {
            System.out.println("refused " + refused.getMessage());
        }
    }
}

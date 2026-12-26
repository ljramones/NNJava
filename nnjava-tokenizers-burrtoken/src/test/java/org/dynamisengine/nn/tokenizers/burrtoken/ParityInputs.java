package org.dynamisengine.nn.tokenizers.burrtoken;

import org.dynamisengine.nn.tokenizers.burrtoken.ParityHarness.Input;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.SplittableRandom;
import java.util.stream.Stream;

/**
 * Deterministic synthetic and public inputs: adversarial categories, seeded mixed-script text and NNJava's own Java
 * sources (Apache-2.0, this repository). No corpus, weights or private text.
 */
final class ParityInputs {
    static final long SEED = 20261223L;

    private static final String[] FRAGMENTS = {
            "the", "The", " quick", "brown", "fox", " jumps", "over", " lazy", "dog", ".", ",", "!", "?", ";", ":",
            "'s", "'S", "'t", "'re", "'ve", "'m", "'ll", "'d", "\u2019s", "don't", "I'M", " ", "  ", "   ", "\t", "\n",
            "\r\n", "\r", "\n\n", " \n", "\u00a0", "\u2003", "\u3000", "\u2028", "\u2029", "\u0085", "\u200b", "\ufeff",
            "0", "1", "42", "2026", "3.14159", "1,234", "-7e-3", "\u0663\u0664", "\u2460", "\u216b", "\uff11\uff12", "\u00bd",
            "caf\u00e9", "e\u0301", "a\u0308\u0332", "\u00c5ngstr\u00f6m", "na\u00efve", "\u1e9e", "\u0130stanbul",
            "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac", "\u0420\u0443\u0441\u0441\u043a\u0438\u0439",
            "\u4e2d\u6587", "\u6f22\u5b57\u306e\u30c6\u30ad\u30b9\u30c8", "\ud55c\uad6d\uc5b4", "\u0627\u0644\u0639\u0631\u0628\u064a\u0629",
            "\u05e2\u05d1\u05e8\u05d9\u05ea", "\u0939\u093f\u0928\u094d\u0926\u0940", "\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22",
            "\ud83d\ude00", "\ud83d\udc4d\ud83c\udffd", "\ud83d\udc68\u200d\ud83d\udc69\u200d\ud83d\udc67", "\ud83c\udde8\ud83c\udde6",
            "\u2764\ufe0f", "\ud834\udd1e", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|im_", "|>", "<|", "<|endoftext",
            "<repo_name>", "<file_sep>", "<filename>", "<jupyter_code>", "<s>", "</s>", "{", "}", "()", "->", "==", "!=",
            "public static void main(String[] args) {", "x += 1;", "// comment", "/* block */", "\"quoted\"", "\\n",
            "https://example.org/a?b=c&d=e", "user@example.org", "#!/bin/sh", "\u0000", "\u0001", "\u0004", "\u001b",
            "\u007f", "\u0080", "\u00ff", "\u0100"
    };

    private ParityInputs() {
    }

    static List<Input> fixed() {
        var inputs = new ArrayList<Input>();
        add(inputs, "empty", "");
        for (String text : List.of(" ", "  ", "\t", "\n", "\r\n", "\n\n\n", " \t \n ", "\u00a0", "\u3000", "\u2028", "\u200b",
                "trailing  ", "  leading", "a  b", "a\tb", "a\r\nb", "a\n\nb", "line1\r\nline2\r\n")) {
            add(inputs, "whitespace", text);
        }
        for (String text : List.of("caf\u00e9", "cafe\u0301", "e\u0301\u0302\u0303", "Z\u0351\u0360a\u0335lgo", "\u00c5\u212b",
                "a\u0308", "\u1100\u1161\u11a8", "\u0928\u093f", "\u0e01\u0e34")) {
            add(inputs, "combining", text);
        }
        for (String text : List.of("\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac \u03ba\u03b5\u03af\u03bc\u03b5\u03bd\u03bf",
                "\u0420\u0443\u0441\u0441\u043a\u0438\u0439 \u0442\u0435\u043a\u0441\u0442", "\u4e2d\u6587\u6d4b\u8bd5\u3002",
                "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8", "\ud55c\uad6d\uc5b4 \ubb38\uc7a5",
                "\u0627\u0644\u0644\u063a\u0629 \u0627\u0644\u0639\u0631\u0628\u064a\u0629", "\u05e2\u05d1\u05e8\u05d9\u05ea",
                "\u0939\u093f\u0928\u094d\u0926\u0940 \u092d\u093e\u0937\u093e", "\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22",
                "\u10e5\u10d0\u10e0\u10d7\u10e3\u10da\u10d8", "\u0531\u0580\u0574\u0565\u0576")) {
            add(inputs, "non-latin", text);
        }
        for (String text : List.of("\ud83d\ude00", "emoji \ud83d\ude00\ud83d\udc4d\ud83c\udffd done",
                "\ud83d\udc68\u200d\ud83d\udc69\u200d\ud83d\udc67\u200d\ud83d\udc66", "\ud83c\udde8\ud83c\udde6\ud83c\uddfa\ud83c\uddf8",
                "\u2764\ufe0f\u2764", "\ud83e\udd16\ud83e\udde0", "\ud83d\ude00".repeat(40))) {
            add(inputs, "emoji", text);
        }
        for (String text : List.of("<|endoftext|>", "<|endoftext|><|endoftext|>", "a<|endoftext|>b", "<|im_start|>user\nhi<|im_end|>",
                "<|im_start|><|im_end|>", "<|im_", "<|endoftext", "|><|", "<repo_name>x<file_sep>y<filename>z",
                "<jupyter_start><jupyter_code>print(1)<jupyter_output>", "<s>hello</s>", "<|endoftext|> <|endoftext|>",
                " <|im_end|>\n", "<<|endoftext|>>", "<|ENDOFTEXT|>")) {
            add(inputs, "special-looking", text);
        }
        for (String text : List.of("a\u0004b", "\u0000", "\u0001\u0002\u0003", "tab\u000bvertical", "\u007f", "esc\u001b[0m",
                "\u0080\u0081", "\u00ff\u0100")) {
            add(inputs, "control-or-missing-byte", text);
        }
        for (String text : List.of("\ud800", "a\udc00b", "end\ud83d", "\udfff\ud800", "ok\ud83d\ude00\ud83d")) {
            add(inputs, "unpaired-surrogate", text);
        }
        for (String text : List.of("abc123def", "a 1 b", "x\n\ny", "123456789", "3.14159", "1,234,567", "\u0663\u0664\u0665",
                "\u2460\u2461", "\u216b\u2162", "\uff11\uff12\uff13", "v2.0.0", "don't", "DON'T", "it\u2019s", "' s", " 's",
                "he's they'll we've I'm you'd", "a.b,c;d:e", "foo-bar_baz", "CamelCaseWords", "snake_case_words")) {
            add(inputs, "piece-boundary", text);
        }
        for (String text : List.of(" ".repeat(4096), "a".repeat(4096), "9".repeat(2048), "\n".repeat(1024), "ab".repeat(2048),
                " \t\n".repeat(700), "\u4e2d".repeat(1024), "x ".repeat(2048), "=".repeat(3000), "\r\n".repeat(800))) {
            add(inputs, "long-run", text);
        }
        return inputs;
    }

    static List<Input> generated(int count) {
        var random = new SplittableRandom(SEED);
        var inputs = new ArrayList<Input>();
        for (int i = 0; i < count; i++) {
            var text = new StringBuilder();
            int pieces = random.nextInt(0, 24);
            for (int p = 0; p < pieces; p++) {
                if (random.nextInt(10) == 0) {
                    text.appendCodePoint(random.nextInt(0x20, 0x2FFF)); // any BMP letter, mark, symbol or space
                } else {
                    text.append(FRAGMENTS[random.nextInt(FRAGMENTS.length)]);
                }
            }
            // Keep scalar text: drop a generated lone surrogate, which the unpaired category covers.
            add(inputs, "generated", text.toString().replaceAll("[\\ud800-\\udfff]", "?"));
        }
        return inputs;
    }

    /** NNJava's own Java sources: real code with comments, generics, string literals and indentation. */
    static List<Input> javaSources(Path repository, int limit) throws IOException {
        var inputs = new ArrayList<Input>();
        try (Stream<Path> files = Files.walk(repository.resolve("nnjava-tokenizers/src/main/java"))) {
            for (Path file : files.filter(p -> p.toString().endsWith(".java")).sorted().limit(limit).toList()) {
                add(inputs, "java-source", Files.readString(file, StandardCharsets.UTF_8));
            }
        }
        try (Stream<Path> files = Files.walk(repository.resolve("nnjava-data/src/main/java"))) {
            for (Path file : files.filter(p -> p.toString().endsWith(".java")).sorted().limit(limit).toList()) {
                add(inputs, "java-source", Files.readString(file, StandardCharsets.UTF_8));
            }
        }
        return inputs;
    }

    /** SHA-256 over category and text, each length-prefixed: identifies the exact fixture in receipts. */
    static String digest(List<Input> inputs) {
        try {
            var digest = MessageDigest.getInstance("SHA-256");
            for (var input : inputs) {
                for (String part : List.of(input.category(), input.text())) {
                    byte[] bytes = part.getBytes(StandardCharsets.UTF_16BE);
                    digest.update(java.nio.ByteBuffer.allocate(4).putInt(bytes.length).array());
                    digest.update(bytes);
                }
            }
            return HexFormat.of().formatHex(digest.digest());
        } catch (java.security.NoSuchAlgorithmException impossible) {
            throw new IllegalStateException(impossible);
        }
    }

    private static void add(List<Input> inputs, String category, String text) {
        inputs.add(new Input(category, text));
    }
}

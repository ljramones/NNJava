package org.dynamisengine.nn.tokenizers.burrtoken;

import org.dynamisengine.nn.tokenizers.EncodeOptions;
import org.dynamisengine.nn.tokenizers.Tokenizer;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Compares NNJava's legacy encoder with the BurrToken adapter on every input under every encode mode. An input either
 * encodes to identical IDs in both, or is refused by both; anything else is a divergence. Expected refusals are counted
 * apart from successful encodes, per category and mode, and each input is counted once per mode.
 */
final class ParityHarness {
    record Input(String category, String text) {
    }

    record Divergence(String category, String mode, int index, String detail) {
    }

    static final class Summary {
        final Map<String, int[]> counts = new TreeMap<>(); // category|mode -> {encoded, refused}
        final List<Divergence> divergences = new ArrayList<>();
        long comparedIds, reconstructedBytes;
        int reconstructionFailures;

        int encoded() {
            return counts.values().stream().mapToInt(c -> c[0]).sum();
        }

        int refused() {
            return counts.values().stream().mapToInt(c -> c[1]).sum();
        }
    }

    static Map<String, EncodeOptions> modes(Tokenizer tokenizer) {
        var all = tokenizer.vocabulary().specialTokens().keySet().toArray(String[]::new);
        var modes = new LinkedHashMap<String, EncodeOptions>();
        modes.put("plain", EncodeOptions.plain());
        modes.put("bos", EncodeOptions.plain().withBos());
        modes.put("eos", EncodeOptions.plain().withEos());
        modes.put("bos+eos", EncodeOptions.plain().withBos().withEos());
        modes.put("special", EncodeOptions.plain().allowSpecial(all));
        modes.put("special+bos", EncodeOptions.plain().allowSpecial(all).withBos());
        return modes;
    }

    /** Also records, per input, the adapter's IDs in the plain and special modes (null when refused) for oracles. */
    static Summary compare(Tokenizer legacy, Tokenizer candidate, List<Input> inputs, List<int[][]> idsOut) {
        var summary = new Summary();
        var modes = modes(legacy);
        for (int index = 0; index < inputs.size(); index++) {
            var input = inputs.get(index);
            int[][] recorded = new int[2][];
            for (var mode : modes.entrySet()) {
                int[] expected = null, actual = null;
                RuntimeException expectedFailure = null, actualFailure = null;
                try {
                    expected = legacy.encode(input.text, mode.getValue());
                } catch (IllegalArgumentException failure) {
                    expectedFailure = failure;
                }
                try {
                    actual = candidate.encode(input.text, mode.getValue());
                } catch (IllegalArgumentException failure) {
                    actualFailure = failure;
                }
                var count = summary.counts.computeIfAbsent(input.category + "|" + mode.getKey(), k -> new int[2]);
                if (expected != null && actual != null) {
                    if (!Arrays.equals(expected, actual)) {
                        int at = Arrays.mismatch(expected, actual);
                        summary.divergences.add(new Divergence(input.category, mode.getKey(), index,
                                "first differing ID position " + at + " of " + expected.length + "/" + actual.length));
                    } else {
                        count[0]++;
                        summary.comparedIds += actual.length;
                        if (mode.getKey().equals("plain")) {
                            reconstruct(candidate, input.text, actual, summary);
                        }
                    }
                } else if (expected == null && actual == null) {
                    count[1]++;
                } else {
                    summary.divergences.add(new Divergence(input.category, mode.getKey(), index,
                            expected == null ? "legacy refused (" + expectedFailure.getMessage() + "), BurrToken encoded"
                                    : "BurrToken refused (" + actualFailure.getMessage() + "), legacy encoded"));
                }
                if (mode.getKey().equals("plain")) {
                    recorded[0] = actual;
                } else if (mode.getKey().equals("special")) {
                    recorded[1] = actual;
                }
            }
            if (idsOut != null) {
                idsOut.add(recorded);
            }
        }
        return summary;
    }

    /** Byte-level BPE is lossless when every byte has a token: the pieces must rebuild the exact UTF-8 input. */
    private static void reconstruct(Tokenizer tokenizer, String text, int[] ids, Summary summary) {
        var bytes = new ByteArrayOutputStream();
        for (int id : ids) {
            bytes.writeBytes(tokenizer.vocabulary().tokenBytes(id));
        }
        byte[] source = text.getBytes(StandardCharsets.UTF_8);
        if (Arrays.equals(source, bytes.toByteArray())) {
            summary.reconstructedBytes += source.length;
        } else {
            summary.reconstructionFailures++;
        }
    }

    /** JSON string with every non-ASCII and control character escaped, so lone surrogates survive. */
    static String json(String text) {
        var out = new StringBuilder("\"");
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c == '"' || c == '\\') {
                out.append('\\').append(c);
            } else if (c < 0x20 || c > 0x7e) {
                out.append(String.format("\\u%04x", (int) c));
            } else {
                out.append(c);
            }
        }
        return out.append('"').toString();
    }

    static String json(int[] ids) {
        return ids == null ? "null" : Arrays.toString(ids).replace(" ", "");
    }

    static String report(Summary summary) {
        var out = new StringBuilder("{\n  \"encoded\": " + summary.encoded() + ",\n  \"refused_by_both\": " + summary.refused()
                + ",\n  \"divergences\": " + summary.divergences.size() + ",\n  \"compared_ids\": " + summary.comparedIds
                + ",\n  \"reconstructed_utf8_bytes\": " + summary.reconstructedBytes
                + ",\n  \"reconstruction_failures\": " + summary.reconstructionFailures + ",\n  \"first_divergence\": ");
        out.append(summary.divergences.isEmpty() ? "null" : json(summary.divergences.getFirst().toString()));
        out.append(",\n  \"by_category_and_mode\": {");
        String separator = "\n";
        for (var entry : summary.counts.entrySet()) {
            out.append(separator).append("    ").append(json(entry.getKey())).append(": {\"encoded\": ").append(entry.getValue()[0])
                    .append(", \"refused_by_both\": ").append(entry.getValue()[1]).append('}');
            separator = ",\n";
        }
        return out.append("\n  }\n}\n").toString();
    }
}

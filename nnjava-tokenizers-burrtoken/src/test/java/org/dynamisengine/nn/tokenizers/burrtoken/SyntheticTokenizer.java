package org.dynamisengine.nn.tokenizers.burrtoken;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * A small invented tokenizer.json with SmolLM2's pipeline (individual digits, GPT-2 byte level, three controls) and two
 * bytes deliberately absent (0x04, 0x7F), so strict refusals are exercised without any model file.
 */
final class SyntheticTokenizer {
    static final List<String> CONTROLS = List.of("<|endoftext|>", "<|im_start|>", "<|im_end|>");
    static final Set<Integer> MISSING = Set.of(0x04, 0x7f);
    static final List<String> MERGES = List.of("h e", "l l", "he ll", "hell o", "Ġ w", "o r", "l d", "Ġw or", "Ġwor ld",
            "Ġ Ġ", "ĠĠ ĠĠ", "Ċ Ċ", "' s", "t h", "th e", "Ġ the", "1 2", "Ã ©", "Ġ <", "< |", "| >", "e n", "Ġ a", "a n", "an d");

    private SyntheticTokenizer() {
    }

    static Path write(Path directory, List<String> merges, Map<Integer, Integer> idSwap) throws IOException {
        var vocab = new LinkedHashMap<String, Integer>();
        for (String control : CONTROLS) {
            vocab.put(control, vocab.size());
        }
        String[] symbols = byteSymbols();
        for (int b = 0; b < 256; b++) {
            if (!MISSING.contains(b)) {
                vocab.put(symbols[b], vocab.size());
            }
        }
        for (String merge : MERGES) { // IDs never depend on the rank order under test
            vocab.putIfAbsent(merge.replace(" ", ""), vocab.size());
        }
        if (!idSwap.isEmpty()) {
            var swapped = new LinkedHashMap<String, Integer>();
            vocab.forEach((token, id) -> swapped.put(token, idSwap.getOrDefault(id, id)));
            vocab = swapped;
        }
        var json = new StringBuilder("{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[");
        for (int i = 0; i < CONTROLS.size(); i++) {
            json.append(i == 0 ? "" : ",").append("{\"id\":").append(vocab.get(CONTROLS.get(i))).append(",\"content\":")
                    .append(ParityHarness.json(CONTROLS.get(i)))
                    .append(",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}");
        }
        json.append("],\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Digits\",")
                .append("\"individual_digits\":true},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,")
                .append("\"use_regex\":true}]},\"post_processor\":null,\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,")
                .append("\"trim_offsets\":true,\"use_regex\":true},\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,")
                .append("\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,")
                .append("\"ignore_merges\":false,\"vocab\":{");
        String separator = "";
        for (var entry : vocab.entrySet()) {
            json.append(separator).append(ParityHarness.json(entry.getKey())).append(':').append(entry.getValue());
            separator = ",";
        }
        json.append("},\"merges\":[");
        separator = "";
        for (String merge : merges) {
            json.append(separator).append(ParityHarness.json(merge));
            separator = ",";
        }
        json.append("]}}");
        Path file = directory.resolve("tokenizer.json");
        Files.writeString(file, json, StandardCharsets.UTF_8);
        return file;
    }

    static Path write(Path directory) throws IOException {
        return write(directory, MERGES, Map.of());
    }

    static List<String> swappedMerges(int first, int second) {
        var merges = new ArrayList<>(MERGES);
        merges.set(first, MERGES.get(second));
        merges.set(second, MERGES.get(first));
        return merges;
    }

    // GPT-2's reversible bytes_to_unicode alphabet.
    static String[] byteSymbols() {
        String[] symbols = new String[256];
        int extra = 0;
        for (int b = 0; b < 256; b++) {
            boolean direct = b >= 33 && b <= 126 || b >= 161 && b <= 172 || b >= 174;
            symbols[b] = Character.toString(direct ? b : 256 + extra++);
        }
        return symbols;
    }
}

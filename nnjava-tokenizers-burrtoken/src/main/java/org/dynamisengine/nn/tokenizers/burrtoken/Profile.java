package org.dynamisengine.nn.tokenizers.burrtoken;

import org.dynamisengine.burrtoken.TokenizerDefinition;
import org.dynamisengine.nn.formats.JsonDocuments;

import java.io.IOException;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * A tokenizer file NNJava already verifies, bound to the BurrToken rule set and definition identity that encode it
 * exactly. The file pin selects the profile; neither a family name nor a file shape is ever enough.
 *
 * @param name           configuration value selecting this profile
 * @param fileSha256     SHA-256 of the exact tokenizer.json bytes
 * @param definitionId   BurrToken definition identity the converted file must produce
 * @param preTokenizer   BurrToken (GGUF tokenizer.ggml.pre) rule name
 * @param endOfText      control spelling used as BOS and EOS, as NNJava's {@code TokenizerAssets.Options.gpt2()} does
 */
record Profile(String name, String fileSha256, String definitionId, String preTokenizer, String endOfText) {
    /**
     * HuggingFaceTB/SmolLM2-135M at revision 93efa2f0 (tools/pretrained/smollm2-135m.json): 49,152 IDs, 17 controls,
     * individual digits then GPT-2 byte-level splitting, no normalizer. BurrToken 2.0.0 qualified this rule set
     * ({@code smollm}) against llama.cpp b12977 from the same file.
     */
    static final Profile SMOLLM2_135M = new Profile("smollm2-135m",
            "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
            "burr.bpe.v1:846a403d451d6bfaaa9accc818c6277c5e02389205170d3a08e0f65272b29f96",
            "smollm", "<|endoftext|>");

    static final List<Profile> SUPPORTED = List.of(SMOLLM2_135M);

    Profile {
        Objects.requireNonNull(name);
        Objects.requireNonNull(fileSha256);
        Objects.requireNonNull(definitionId);
        Objects.requireNonNull(preTokenizer);
        Objects.requireNonNull(endOfText);
    }

    static Profile named(String name) {
        for (var profile : SUPPORTED) {
            if (profile.name.equals(name)) {
                return profile;
            }
        }
        throw new IllegalArgumentException("Unsupported burrtoken profile: " + name + "; supported: "
                + SUPPORTED.stream().map(Profile::name).toList());
    }

    /**
     * The same conversion BurrToken's own SmolLM2 qualification fixture uses: tokens in ID order, special added tokens
     * as controls (type 3), every other token normal (type 1), merges in rank order, end-of-text as BOS and EOS.
     */
    TokenizerDefinition definition(Map<String, Object> document) throws IOException {
        requirePipeline(document);
        var model = JsonDocuments.object(document.get("model"), "model");
        var vocab = JsonDocuments.object(model.get("vocab"), "vocab");
        String[] tokens = new String[vocab.size()];
        for (var entry : vocab.entrySet()) {
            long id = JsonDocuments.integer(entry.getValue(), "token ID");
            if (id < 0 || id >= tokens.length || tokens[(int) id] != null) {
                throw new IOException("Vocabulary IDs must be dense and unique");
            }
            tokens[(int) id] = entry.getKey();
        }
        int[] types = new int[tokens.length];
        java.util.Arrays.fill(types, 1);
        var controls = new HashSet<Integer>();
        for (var value : JsonDocuments.array(document.getOrDefault("added_tokens", List.of()), "added_tokens")) {
            var token = JsonDocuments.object(value, "added_token");
            long id = JsonDocuments.integer(token.get("id"), "added token ID");
            String content = JsonDocuments.string(token.get("content"), "content");
            if (!Boolean.TRUE.equals(token.get("special")) || id < 0 || id >= tokens.length
                    || !content.equals(tokens[(int) id]) || !controls.add((int) id)) {
                throw new IOException("Added tokens must be distinct special vocabulary entries");
            }
            types[(int) id] = 3;
        }
        var rules = JsonDocuments.array(model.get("merges"), "merges");
        String[] merges = new String[rules.size()];
        for (int rank = 0; rank < merges.length; rank++) {
            Object rule = rules.get(rank);
            if (rule instanceof String text) {
                merges[rank] = text;
            } else {
                var pair = JsonDocuments.array(rule, "merge");
                if (pair.size() != 2) {
                    throw new IOException("Invalid merge pair at rank " + rank);
                }
                merges[rank] = JsonDocuments.string(pair.get(0), "left") + " " + JsonDocuments.string(pair.get(1), "right");
            }
        }
        Object end = vocab.get(endOfText);
        if (end == null || types[(int) JsonDocuments.integer(end, "end of text")] != 3) {
            throw new IOException("Profile " + name + " requires the control " + endOfText);
        }
        int endId = (int) JsonDocuments.integer(end, "end of text");
        return new TokenizerDefinition("gpt2", preTokenizer, Map.of(), tokens, types, merges, endId, endId);
    }

    /** Individual digits, then byte-level splitting with the GPT-2 regex and no prefix space; no normalizer. */
    private static void requirePipeline(Map<String, Object> document) throws IOException {
        if (document.get("normalizer") != null || document.get("truncation") != null || document.get("padding") != null) {
            throw new IOException("Profile requires no normalizer, truncation or padding");
        }
        var pre = JsonDocuments.object(document.get("pre_tokenizer"), "pre_tokenizer");
        var stages = JsonDocuments.array(pre.get("pretokenizers"), "pretokenizers");
        if (!"Sequence".equals(pre.get("type")) || stages.size() != 2) {
            throw new IOException("Profile requires a Digits then ByteLevel pre-tokenizer sequence");
        }
        var digits = JsonDocuments.object(stages.getFirst(), "Digits");
        var bytes = JsonDocuments.object(stages.getLast(), "ByteLevel");
        if (!digits.equals(Map.of("type", "Digits", "individual_digits", true)) || !"ByteLevel".equals(bytes.get("type"))
                || !Boolean.FALSE.equals(bytes.get("add_prefix_space")) || !Boolean.TRUE.equals(bytes.get("use_regex"))) {
            throw new IOException("Profile requires individual digits then ByteLevel without prefix space, with regex");
        }
        var model = JsonDocuments.object(document.get("model"), "model");
        if (!"BPE".equals(model.get("type"))) {
            throw new IOException("Profile requires a BPE model");
        }
    }
}

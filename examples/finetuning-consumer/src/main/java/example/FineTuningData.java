package example;

import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.*;

import org.dynamisengine.nn.data.SupervisedTokenDataset;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.tokenizers.Tokenizer;
import org.dynamisengine.nn.tokenizers.TokenizerAssets;
import org.dynamisengine.nn.tokenizers.TokenizerProviders;

/**
 * Application-owned text recipe. Library APIs consume its explicit token documents and loss masks.
 */
final class FineTuningData {
    private FineTuningData() {
    }

    static Map<String, Object> tokenize(Path directory, Path data, int vocabulary, int sequence) throws Exception {
        return tokenize(directory, data, vocabulary, sequence, null, null);
    }

    /**
     * Without a provider this is the original recipe and output. With one (for example {@code burrtoken}) the
     * provider is created by ID with an explicit profile and the model directory's tokenizer.json, never by
     * fallback; the framing stays here, is validated, and the IDs are recorded with the provider's provenance.
     */
    static Map<String, Object> tokenize(Path directory, Path data, int vocabulary, int sequence, String provider, String profile) throws Exception {
        var document = JsonDocuments.read(data);
        if (!document.keySet().equals(Set.of("schema", "name", "provenance", "train", "validation")) || number(document, "schema") != 1) {
            throw new IllegalArgumentException("Unknown data schema");
        }
        var result = Reports.map("name", document.get("name"), "provenance", document.get("provenance"), "source_sha256", Reports.hash(data));
        var ids = new HashSet<String>();
        var prompts = new HashSet<String>();
        try (var tokenizer = open(directory, provider, profile)) {
            if (tokenizer.vocabulary().size() != vocabulary) {
                throw new IllegalArgumentException("Tokenizer vocabulary differs from model");
            }
            int bos = tokenizer.vocabulary().bosTokenId().orElseThrow(), eos = tokenizer.vocabulary().eosTokenId().orElseThrow();
            for (String split : List.of("train", "validation")) {
                var examples = new ArrayList<Map<String, Object>>();
                for (var item : JsonDocuments.array(document.get(split), split)) {
                    var row = JsonDocuments.object(item, "example");
                    if (!row.keySet().equals(Set.of("id", "prompt", "response"))) {
                        throw new IllegalArgumentException("Unknown example fields");
                    }
                    String id = (String) row.get("id"), prompt = (String) row.get("prompt"), response = (String) row.get("response");
                    if (id.isBlank() || prompt.isBlank() || response.isBlank() || !ids.add(id) || !prompts.add(prompt)) {
                        throw new IllegalArgumentException("Empty/duplicate example or overlapping split");
                    }
                    int[] p = tokenizer.encode(prompt), r = tokenizer.encode(response);
                    int[] input = new int[p.length + 1], target = Arrays.copyOf(r, r.length + 1);
                    input[0] = bos;
                    System.arraycopy(p, 0, input, 1, p.length);
                    target[r.length] = eos;
                    if (r.length == 0 || input.length + target.length - 1 > sequence) {
                        throw new IllegalArgumentException("Example exceeds one bounded context: " + id);
                    }
                    if (provider != null) {
                        requireFraming(tokenizer, input, target, bos, eos, id);
                    }
                    examples.add(Reports.map("id", id, "prompt_ids", input, "response_ids", target));
                }
                if (examples.isEmpty()) {
                    throw new IllegalArgumentException("Empty data split");
                }
                result.put(split, examples);
            }
            result.put("bos", bos);
            result.put("eos", eos);
            result.put("padding", eos);
            if (provider != null) {
                if (tokenizer.provenance().isEmpty()) {
                    throw new IllegalStateException("Tokenizer provider " + provider + " records no provenance");
                }
                var record = new LinkedHashMap<String, Object>(new TreeMap<>(tokenizer.provenance())); // stable key order for any provider
                record.put("framing", "caller: BOS + prompt as context, response + EOS as targets; text encoded without control parsing");
                record.put("token_ids_sha256", tokenIds(result, null));
                result.put("tokenizer", record);
            }
        }
        return result;
    }

    private static Tokenizer open(Path directory, String provider, String profile) throws Exception {
        Path file = directory.resolve("tokenizer.json");
        if (provider == null) {
            if (profile != null) {
                throw new IllegalArgumentException("--tokenizer-profile requires --tokenizer-provider");
            }
            return TokenizerAssets.huggingFace(file, TokenizerAssets.Options.gpt2());
        }
        if (profile == null) {
            throw new IllegalArgumentException("--tokenizer-provider " + provider + " requires an explicit --tokenizer-profile");
        }
        return TokenizerProviders.create(provider, Map.of("profile", profile, "tokenizer", file.toString()));
    }

    /** One BOS opens the context, one EOS closes the targets and no control ID appears in between. */
    private static void requireFraming(Tokenizer tokenizer, int[] input, int[] target, int bos, int eos, String id) {
        var vocabulary = tokenizer.vocabulary();
        boolean framed = input[0] == bos && target[target.length - 1] == eos;
        for (int i = 1; framed && i < input.length; i++) {
            framed = !vocabulary.isSpecial(input[i]);
        }
        for (int i = 0; framed && i < target.length - 1; i++) {
            framed = !vocabulary.isSpecial(target[i]);
        }
        if (!framed) {
            throw new IllegalStateException("Unexpected control-token framing in example " + id);
        }
    }

    /**
     * SHA-256 of "split TAB id TAB prompt ids TAB response ids LF" per example (decimal IDs, comma separated), in
     * split then file order. Dense IDs are first mapped back to source IDs when the data was remapped.
     */
    static String tokenIds(Map<String, Object> data, List<?> denseToSource) throws Exception {
        var digest = MessageDigest.getInstance("SHA-256");
        for (String split : List.of("train", "validation")) {
            for (Object item : JsonDocuments.array(data.get(split), split)) {
                var row = JsonDocuments.object(item, "example");
                var line = new StringBuilder(split).append('\t').append(row.get("id"));
                for (String field : List.of("prompt_ids", "response_ids")) {
                    line.append('\t');
                    int[] ids = ints(row.get(field));
                    for (int i = 0; i < ids.length; i++) {
                        line.append(i == 0 ? "" : ",").append(denseToSource == null ? ids[i] : ((Number) denseToSource.get(ids[i])).intValue());
                    }
                }
                digest.update(line.append('\n').toString().getBytes(StandardCharsets.UTF_8));
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    /**
     * Prepared data made through an explicit provider must still hold the IDs, and name the tokenizer file, that the
     * provider recorded; data without a tokenizer record is the original contract and passes unchanged.
     */
    static void verifyTokenizer(Map<String, Object> prepared) throws Exception {
        var data = JsonDocuments.object(prepared.get("data"), "data");
        if (!data.containsKey("tokenizer")) {
            return;
        }
        var record = JsonDocuments.object(data.get("tokenizer"), "tokenizer");
        Object mapping = prepared.get("dense_to_source_token_ids");
        String actual = tokenIds(data, mapping == null ? null : JsonDocuments.array(mapping, "dense_to_source_token_ids"));
        if (!actual.equals(record.get("token_ids_sha256"))) {
            throw new IllegalStateException("Prepared token IDs differ from their recorded tokenizer provenance (stale or edited data)");
        }
        if (prepared.containsKey("tokenizer_sha256") && !prepared.get("tokenizer_sha256").equals(record.get("tokenizer_file_sha256"))) {
            throw new IllegalStateException("Prepared data names a different tokenizer file than its provider recorded");
        }
    }

    static int number(Map<String, Object> document, String key) {
        return Math.toIntExact(((Number) document.get(key)).longValue());
    }

    static int[] ints(Object value) throws Exception {
        if (value instanceof int[] array) {
            return array.clone();
        }
        var list = JsonDocuments.array(value, "ids");
        int[] ids = new int[list.size()];
        for (int i = 0; i < ids.length; i++) {
            ids[i] = Math.toIntExact(((Number) list.get(i)).longValue());
        }
        return ids;
    }

    static SupervisedTokenDataset dataset(Map<String, Object> prepared, String split) throws Exception {
        verifyTokenizer(prepared);
        var data = JsonDocuments.object(prepared.get("data"), "data");
        var builder = SupervisedTokenDataset.builder().vocabularySize(number(prepared, "vocabulary")).sequenceLength(number(prepared, "sequence"))
                .paddingToken(number(data, "padding")).packDocuments(false).selectedTargets(selected(prepared));
        for (var item : JsonDocuments.array(data.get(split), split)) {
            var row = JsonDocuments.object(item, "example");
            builder.example(ints(row.get("prompt_ids")), ints(row.get("response_ids")));
        }
        return builder.build();
    }

    static boolean selected(Map<String, Object> prepared) {
        Object value = prepared.getOrDefault("selected_targets", false);
        if (!(value instanceof Boolean flag)) throw new IllegalArgumentException("selected_targets must be boolean");
        return flag;
    }
}

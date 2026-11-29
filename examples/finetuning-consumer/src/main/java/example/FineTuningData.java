package example;

import java.nio.file.Path;
import java.util.*;

import org.dynamisengine.nn.data.SupervisedTokenDataset;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.tokenizers.TokenizerAssets;

/**
 * Application-owned text recipe. Library APIs consume its explicit token documents and loss masks.
 */
final class FineTuningData {
    private FineTuningData() {
    }

    static Map<String, Object> tokenize(Path directory, Path data, int vocabulary, int sequence) throws Exception {
        var document = JsonDocuments.read(data);
        if (!document.keySet().equals(Set.of("schema", "name", "provenance", "train", "validation")) || number(document, "schema") != 1) {
            throw new IllegalArgumentException("Unknown data schema");
        }
        var result = Reports.map("name", document.get("name"), "provenance", document.get("provenance"), "source_sha256", Reports.hash(data));
        var ids = new HashSet<String>();
        var prompts = new HashSet<String>();
        try (var tokenizer = TokenizerAssets.huggingFace(directory.resolve("tokenizer.json"), TokenizerAssets.Options.gpt2())) {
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
        }
        return result;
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

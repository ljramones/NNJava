package example;

import org.dynamisengine.nn.data.SupervisedTokenDataset;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.runtime.ExecutionContext;

import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.*;

/**
 * Application-owned corpus and vocabulary; measures the existing packing policy before changing it.
 */
public final class PackingSurveyConsumer {
    private PackingSurveyConsumer() {
    }

    public static void main(String[] args) throws Exception {
        Map<String, String> options = new HashMap<>();
        for (int i = 0; i < args.length; i += 2) options.put(args[i], args[i + 1]);
        Path model = Path.of(options.get("--model-dir")), source = Path.of(options.get("--data"));
        int sequence = Integer.parseInt(options.getOrDefault("--sequence", "32"));
        if (sequence < 1 || sequence > 256) throw new IllegalArgumentException("Sequence length must be 1..256");
        var data = FineTuningData.tokenize(model, source, 49152, 256, options.get("--tokenizer-provider"), options.get("--tokenizer-profile"));
        var vocabulary = new TreeSet<Integer>();
        for (String split : List.of("train", "validation")) {
            for (Object item : JsonDocuments.array(data.get(split), split)) {
                var row = JsonDocuments.object(item, "example");
                for (String field : List.of("prompt_ids", "response_ids"))
                    for (int id : FineTuningData.ints(row.get(field))) vocabulary.add(id);
            }
        }
        var mapping = new ArrayList<>(vocabulary);
        for (String split : List.of("train", "validation")) {
            var examples = new ArrayList<Map<String, Object>>();
            for (Object item : JsonDocuments.array(data.get(split), split)) {
                var row = new LinkedHashMap<>(JsonDocuments.object(item, "example"));
                for (String field : List.of("prompt_ids", "response_ids")) {
                    int[] ids = FineTuningData.ints(row.get(field));
                    for (int i = 0; i < ids.length; i++) ids[i] = Collections.binarySearch(mapping, ids[i]);
                    row.put(field, ids);
                }
                examples.add(row);
            }
            data.put(split, examples);
        }
        for (String field : List.of("bos", "eos", "padding"))
            data.put(field, Collections.binarySearch(mapping, FineTuningData.number(data, field)));
        int size = 16;
        while (size < mapping.size()) size *= 2;
        var prepared = Reports.map("schema", 1, "kind", "caller-defined-data-efficiency", "sequence", sequence, "vocabulary", size,
                "source_vocabulary", 49152, "dense_to_source_token_ids", mapping, "data", data,
                "tokenizer_sha256", Reports.hash(model.resolve("tokenizer.json")), "dataset_sha256", Reports.hash(source),
                "scope", "Compact application vocabulary and configurable model; no pretrained weights or model-quality claim.");
        var results = new LinkedHashMap<String, Object>();
        try (var context = ExecutionContext.cpu()) {
            for (String split : List.of("train", "validation")) {
                try (var plain = dataset(prepared, split, false); var packed = dataset(prepared, split, true)) {
                    var reference = contexts(context, plain);
                    var actual = contexts(context, packed);
                    int matched = reference.entrySet().stream().mapToInt(e -> Math.min(e.getValue(), actual.getOrDefault(e.getKey(), 0))).sum();
                    long pairs = 0, targets = 0;
                    for (Object item : JsonDocuments.array(data.get(split), split)) {
                        var row = JsonDocuments.object(item, "example");
                        int[] prompt = FineTuningData.ints(row.get("prompt_ids")), response = FineTuningData.ints(row.get("response_ids"));
                        pairs += prompt.length + response.length - 1;
                        targets += response.length;
                    }
                    results.put(split, Reports.map("examples", JsonDocuments.array(data.get(split), split).size(), "input_pairs", pairs, "supervised_targets", targets,
                            "unpacked_rows", plain.size(), "fill_rows", packed.size(), "unpacked_padding_fraction", 1 - pairs / (double) (plain.size() * sequence),
                            "fill_padding_fraction", 1 - pairs / (double) (packed.size() * sequence), "matching_supervised_contexts", matched,
                            "unpacked_context_sha256", contextHash(reference), "fill_context_sha256", contextHash(actual)));
                }
            }
        }
        prepared.put("existing_packing_survey", results);
        Reports.write(Path.of(options.get("--output")), prepared);
        System.out.println("Measured original fixed-row packing and supervised context identities");
    }

    static SupervisedTokenDataset dataset(Map<String, Object> prepared, String split, boolean pack) throws Exception {
        var data = JsonDocuments.object(prepared.get("data"), "data");
        var builder = SupervisedTokenDataset.builder().sequenceLength(FineTuningData.number(prepared, "sequence"))
                .vocabularySize(FineTuningData.number(prepared, "vocabulary")).paddingToken(FineTuningData.number(data, "padding")).packDocuments(pack);
        for (Object item : JsonDocuments.array(data.get(split), split)) {
            var row = JsonDocuments.object(item, "example");
            builder.example(FineTuningData.ints(row.get("prompt_ids")), FineTuningData.ints(row.get("response_ids")));
        }
        return builder.build();
    }

    static Map<String, Integer> contexts(ExecutionContext context, SupervisedTokenDataset dataset) {
        var result = new TreeMap<String, Integer>();
        for (int index = 0; index < dataset.size(); index++) {
            try (var batch = dataset.batch(context, new int[]{index}); var tokens = batch.get("tokens"); var labels = batch.get("labels");
                 var positions = batch.get("positions"); var allowed = batch.get("allowed")) {
                int[] t = tokens.toIntArray(), y = labels.toIntArray(), p = positions.toIntArray();
                boolean[] a = allowed.toBooleanArray();
                for (int q = 0; q < y.length; q++)
                    if (y[q] != -100) {
                        var key = new StringBuilder().append(y[q]).append(':').append(p[q]);
                        for (int k = 0; k < t.length; k++)
                            if (a[q * t.length + k]) key.append('/').append(t[k]).append('@').append(p[k]);
                        result.merge(key.toString(), 1, Integer::sum);
                    }
            }
        }
        return result;
    }

    static String contextHash(Map<String, Integer> contexts) throws Exception {
        var digest = MessageDigest.getInstance("SHA-256");
        new TreeMap<>(contexts).forEach((key, count) -> digest.update((key + "=" + count + "\n").getBytes(StandardCharsets.UTF_8)));
        return HexFormat.of().formatHex(digest.digest());
    }
}

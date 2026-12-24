package org.dynamisengine.nn.tokenizers.burrtoken;

import org.dynamisengine.nn.tokenizers.Tokenizer;
import org.dynamisengine.nn.tokenizers.TokenizerAssets;
import org.dynamisengine.nn.tokenizers.TokenizerProviders;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Opt-in replacement parity on NNJava's verified SmolLM2-135M profile: {@code -Dnnjava.smollm2.tokenizer=PATH} names
 * the pinned tokenizer.json (tools/pretrained/smollm2-135m.json); {@code -Dnnjava.burrtoken.receipts=DIR} writes
 * receipts and the oracle exchange file. "Legacy" is NNJava's TokenizerAssets.huggingFace(path, Options.gpt2()), the path
 * the fine-tuning consumers use. Since BurrToken became NNJava's only encoder, that loader encodes with BurrToken too;
 * parity with the replaced encoder itself is {@link FrozenEncoderParityTest}.
 */
@EnabledIfSystemProperty(named = "nnjava.smollm2.tokenizer", matches = ".+")
class SmolLm2ParityTest {
    static Path tokenizerFile() {
        return Path.of(System.getProperty("nnjava.smollm2.tokenizer"));
    }

    static Tokenizer burrtoken() {
        return TokenizerProviders.create("burrtoken", Map.of("profile", "smollm2-135m", "tokenizer", tokenizerFile().toString()));
    }

    static Path repository() {
        return Path.of(System.getProperty("user.dir")).getParent();
    }

    @Test
    void everyIdControlAndRefusalMatchesNNJavaOnTheRealProfile() throws IOException {
        try (var legacy = TokenizerAssets.huggingFace(tokenizerFile(), TokenizerAssets.Options.gpt2()); var candidate = burrtoken()) {
            assertEquals(49152, candidate.vocabulary().size());
            assertEquals(17, candidate.vocabulary().specialTokens().size());
            assertEquals(legacy.vocabulary().specialTokens(), candidate.vocabulary().specialTokens());
            var provenance = candidate.provenance();
            assertEquals(Profile.SMOLLM2_135M.definitionId(), provenance.get("definition_id"));
            assertEquals(Profile.SMOLLM2_135M.fileSha256(), provenance.get("tokenizer_file_sha256"));
            boolean vector = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent();
            assertEquals(vector ? "VECTOR" : "SCALAR", provenance.get("encoder_path"), "the packed SmolLM2 route actually taken");

            var inputs = new ArrayList<>(ParityInputs.fixed());
            inputs.addAll(ParityInputs.generated(4000));
            inputs.addAll(ParityInputs.javaSources(repository(), 40));
            var ids = new ArrayList<int[][]>();
            var summary = ParityHarness.compare(legacy, candidate, inputs, ids);
            writeReceipts(inputs, ids, summary, provenance);
            assertEquals(List.of(), summary.divergences, () -> ParityHarness.report(summary));
            assertEquals(0, summary.reconstructionFailures);
            // SmolLM2 has no token for some control bytes (U+0004 among them): both refuse, neither drops input.
            assertTrue(summary.counts.get("control-or-missing-byte|plain")[1] > 0);
            assertEquals(0, summary.counts.get("java-source|plain")[1], "every Java source encodes");
            assertEquals(0, summary.counts.get("non-latin|plain")[1] + summary.counts.get("emoji|plain")[1]);
        }
    }

    @Test
    void decodedTextAndRawPiecesFollowNNJavasContract() throws IOException {
        try (var legacy = TokenizerAssets.huggingFace(tokenizerFile(), TokenizerAssets.Options.gpt2()); var candidate = burrtoken()) {
            for (int id = 0; id < legacy.vocabulary().size(); id++) {
                assertArrayEquals(legacy.vocabulary().tokenBytes(id), candidate.vocabulary().tokenBytes(id), "raw piece " + id);
            }
            for (var input : ParityInputs.fixed()) {
                int[] ids;
                try {
                    ids = candidate.encode(input.text());
                } catch (IllegalArgumentException refused) {
                    continue;
                }
                assertEquals(input.text(), candidate.decode(ids), input.category());
                assertEquals(legacy.decode(ids), candidate.decode(ids));
            }
        }
    }

    private static void writeReceipts(List<ParityHarness.Input> inputs, List<int[][]> ids, ParityHarness.Summary summary,
                                      Map<String, String> provenance) throws IOException {
        String directory = System.getProperty("nnjava.burrtoken.receipts", "");
        if (directory.isBlank()) {
            return;
        }
        boolean vector = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent();
        Path out = Files.createDirectories(Path.of(directory));
        String label = vector ? "vector" : "scalar";
        var categories = new java.util.TreeMap<String, Integer>();
        inputs.forEach(input -> categories.merge(input.category(), 1, Integer::sum));
        var report = new StringBuilder("{\n  \"profile\": \"smollm2-135m\",\n  \"jvm\": " + ParityHarness.json(label)
                + ",\n  \"inputs\": " + inputs.size() + ",\n  \"inputs_sha256\": " + ParityHarness.json(ParityInputs.digest(inputs))
                + ",\n  \"generated_seed\": " + ParityInputs.SEED + ",\n  \"input_categories\": {");
        String separator = "\n";
        for (var entry : categories.entrySet()) {
            report.append(separator).append("    ").append(ParityHarness.json(entry.getKey())).append(": ").append(entry.getValue());
            separator = ",\n";
        }
        report.append("\n  },\n  \"provenance\": {");
        separator = "\n";
        for (var entry : new java.util.TreeMap<>(provenance).entrySet()) {
            report.append(separator).append("    ").append(ParityHarness.json(entry.getKey())).append(": ").append(ParityHarness.json(entry.getValue()));
            separator = ",\n";
        }
        report.append("\n  },\n  \"parity\": ").append(ParityHarness.report(summary).strip().replace("\n", "\n  ")).append("\n}\n");
        Files.writeString(out.resolve("smollm2-parity-" + label + ".json"), report, StandardCharsets.UTF_8);
        // Exchange file for the independent Hugging Face oracle: the adapter's IDs with controls parsed and not.
        var lines = new StringBuilder();
        for (int i = 0; i < inputs.size(); i++) {
            lines.append("{\"index\":").append(i).append(",\"category\":").append(ParityHarness.json(inputs.get(i).category()))
                    .append(",\"text\":").append(ParityHarness.json(inputs.get(i).text()))
                    .append(",\"plain\":").append(ParityHarness.json(ids.get(i)[0]))
                    .append(",\"special\":").append(ParityHarness.json(ids.get(i)[1])).append("}\n");
        }
        Files.writeString(out.resolve("smollm2-oracle-exchange-" + label + ".jsonl"), lines, StandardCharsets.UTF_8);
    }
}

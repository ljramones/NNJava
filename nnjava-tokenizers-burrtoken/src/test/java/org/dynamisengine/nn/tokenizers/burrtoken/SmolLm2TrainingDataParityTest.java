package org.dynamisengine.nn.tokenizers.burrtoken;

import org.dynamisengine.nn.data.Batch;
import org.dynamisengine.nn.data.DataLoader;
import org.dynamisengine.nn.data.PackedTokenDataset;
import org.dynamisengine.nn.data.SequenceDataset;
import org.dynamisengine.nn.data.SupervisedTokenDataset;
import org.dynamisengine.nn.data.TokenCorpus;
import org.dynamisengine.nn.data.TokenPacking;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.nn.NormalizationKind;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Tensor;
import org.dynamisengine.nn.tokenizers.EncodeOptions;
import org.dynamisengine.nn.tokenizers.Tokenizer;
import org.dynamisengine.nn.tokenizers.TokenizerAssets;
import org.dynamisengine.nn.training.Optimizers;
import org.dynamisengine.nn.training.Trainer;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Opt-in: the canonical NNJava training sequence built from the same text by the legacy encoder and by BurrToken must
 * be identical at every stage, from token documents to one optimizer update of a tiny synthetic model. Framing (BOS,
 * EOS, loss masks, packing, positions, padding) stays in NNJava code shared by both arms; only the encoder differs, and
 * both arms run on the same CPU runtime, so any difference is the tokenizer's.
 */
@EnabledIfSystemProperty(named = "nnjava.smollm2.tokenizer", matches = ".+")
class SmolLm2TrainingDataParityTest {
    private static final int WIDTH = 64, VOCABULARY = 49152;

    @TempDir
    Path directory;

    record Example(String prompt, String response) {
    }

    /** tools/pretrained/data-efficiency-fixture.json (caller-owned, in this repository) plus generated encodable text. */
    static List<Example> examples() throws IOException {
        var document = JsonDocuments.read(SmolLm2ParityTest.repository().resolve("tools/pretrained/data-efficiency-fixture.json"));
        var examples = new ArrayList<Example>();
        for (String split : List.of("train", "validation")) {
            for (Object item : JsonDocuments.array(document.get(split), split)) {
                var row = JsonDocuments.object(item, "example");
                examples.add(new Example((String) row.get("prompt"), (String) row.get("response")));
            }
        }
        return examples;
    }

    /** Pretraining framing owned by the caller: BOS, the plain-encoded text, EOS. */
    static int[] document(Tokenizer tokenizer, String text) {
        int[] body = tokenizer.encode(text, EncodeOptions.plain());
        int[] framed = new int[body.length + 2];
        framed[0] = tokenizer.vocabulary().bosTokenId().orElseThrow();
        System.arraycopy(body, 0, framed, 1, body.length);
        framed[framed.length - 1] = tokenizer.vocabulary().eosTokenId().orElseThrow();
        return framed;
    }

    static List<String> texts() throws IOException {
        var texts = new ArrayList<String>();
        for (var example : examples()) {
            texts.add(example.prompt + "\n" + example.response);
        }
        for (var input : ParityInputs.generated(300)) {
            if (!input.text().contains("\u0004") && !input.text().contains("\u007f") && !input.text().contains("\u0000")
                    && !input.text().contains("\u0001") && !input.text().contains("\u001b")) {
                texts.add(input.text());
            }
        }
        return texts;
    }

    static List<int[]> encodeSerial(Tokenizer tokenizer, List<String> texts) {
        var documents = new ArrayList<int[]>();
        for (String text : texts) {
            documents.add(document(tokenizer, text));
        }
        return documents;
    }

    /** Eight workers share one immutable tokenizer; results are kept in input order. */
    static List<int[]> encodeParallel(Tokenizer tokenizer, List<String> texts) throws Exception {
        try (var pool = Executors.newFixedThreadPool(8)) {
            var futures = new ArrayList<Future<int[]>>();
            for (String text : texts) {
                futures.add(pool.submit(() -> document(tokenizer, text)));
            }
            var documents = new ArrayList<int[]>();
            for (var future : futures) {
                documents.add(future.get());
            }
            return documents;
        }
    }

    @Test
    void tokenDocumentsPackedBatchesAndOneUpdateAreIdentical() throws Exception {
        var receipt = new LinkedHashMap<String, Object>();
        List<String> texts = texts();
        try (var legacy = TokenizerAssets.huggingFace(SmolLm2ParityTest.tokenizerFile(), TokenizerAssets.Options.gpt2());
             var candidate = SmolLm2ParityTest.burrtoken()) {
            var legacyDocuments = encodeSerial(legacy, texts);
            var candidateDocuments = encodeSerial(candidate, texts);
            for (int i = 0; i < texts.size(); i++) {
                assertArrayEquals(legacyDocuments.get(i), candidateDocuments.get(i), "document " + i);
            }
            long tokens = candidateDocuments.stream().mapToLong(d -> d.length).sum();
            receipt.put("documents", texts.size());
            receipt.put("tokens_with_framing", tokens);

            // Repeat, parallel and reversed-order ingestion.
            for (int run = 0; run < 2; run++) {
                var parallel = encodeParallel(candidate, texts);
                for (int i = 0; i < texts.size(); i++) {
                    assertArrayEquals(candidateDocuments.get(i), parallel.get(i), "parallel run " + run + " document " + i);
                }
            }
            var reversed = encodeSerial(candidate, texts.reversed());
            for (int i = 0; i < texts.size(); i++) {
                assertArrayEquals(candidateDocuments.get(i), reversed.get(texts.size() - 1 - i), "order-independent document " + i);
            }

            try (var legacyCorpus = TokenCorpus.of(legacyDocuments); var candidateCorpus = TokenCorpus.of(candidateDocuments)) {
                assertEquals(legacyCorpus.identity(), candidateCorpus.identity());
                receipt.put("corpus_identity", candidateCorpus.identity());
                Path file = directory.resolve("corpus.nnjt");
                TokenCorpus.write(file, candidateDocuments);
                try (var reopened = TokenCorpus.open(file)) {
                    assertEquals(candidateCorpus.identity(), reopened.identity(), "serialized corpus reopens with the same identity");
                    for (int d = 0; d < reopened.documentCount(); d++) {
                        assertArrayEquals(candidateDocuments.get(d), reopened.read(d, 0, reopened.documentLength(d)));
                    }
                    try (var context = ExecutionContext.cpu()) {
                        var packing = new LinkedHashMap<String, Object>();
                        for (var policy : TokenPacking.values()) {
                            try (var a = packed(legacyCorpus, policy); var b = packed(reopened, policy)) {
                                packing.put(policy.name(), compareBatches(context, a, b));
                            }
                        }
                        receipt.put("packed_token_dataset", packing);
                        receipt.put("supervised_token_dataset", supervised(context, legacy, candidate));
                        receipt.put("one_update", oneUpdate(context, legacyCorpus, reopened));
                    }
                }
            }
            receipt.put("encoder_path", candidate.provenance().get("encoder_path"));
            receipt.put("definition_id", candidate.provenance().get("definition_id"));
        }
        writeReceipt(receipt);
    }

    private static PackedTokenDataset packed(TokenCorpus corpus, TokenPacking policy) {
        return PackedTokenDataset.builder(corpus).sequenceLength(WIDTH).vocabularySize(VOCABULARY).paddingToken(0).packing(policy).build();
    }

    /** Every row of both datasets: identity, tokens, next-token labels, positions and attention masks, plus boundaries. */
    private static Map<String, Object> compareBatches(ExecutionContext context, SequenceDataset a, SequenceDataset b) {
        assertEquals(a.checkpointIdentity(), b.checkpointIdentity());
        assertEquals(a.size(), b.size());
        int boundaries = 0;
        for (int row = 0; row < a.size(); row++) {
            try (Batch x = a.batch(context, new int[]{row}); Batch y = b.batch(context, new int[]{row})) {
                assertEquals(x.names(), y.names());
                for (String name : x.names()) {
                    try (Tensor left = x.get(name); Tensor right = y.get(name)) {
                        if (name.equals("allowed")) {
                            assertArrayEquals(left.toBooleanArray(), right.toBooleanArray(), name + " row " + row);
                        } else {
                            assertArrayEquals(left.toIntArray(), right.toIntArray(), name + " row " + row);
                        }
                    }
                }
                int[] positions, labels;
                try (Tensor p = y.get("positions"); Tensor l = y.get("labels")) {
                    positions = p.toIntArray();
                    labels = l.toIntArray();
                }
                for (int i = 1; i < positions.length; i++) {
                    if (positions[i] == 0 && labels[i] != -100) {
                        boundaries++; // a second fragment starts inside the row: a packing boundary
                    }
                }
            }
        }
        var result = new LinkedHashMap<String, Object>();
        result.put("identity", b.checkpointIdentity());
        result.put("rows", b.size());
        result.put("in_row_fragment_boundaries", boundaries);
        return result;
    }

    /** The fine-tuning consumers' framing: BOS + prompt as context, response + EOS as the only targets. */
    private static Map<String, Object> supervised(ExecutionContext context, Tokenizer legacy, Tokenizer candidate) throws IOException {
        var result = new LinkedHashMap<String, Object>();
        for (var policy : List.of(TokenPacking.NONE, TokenPacking.FILL_ROWS)) {
            try (var a = supervisedDataset(legacy, policy); var b = supervisedDataset(candidate, policy)) {
                result.put(policy.name(), compareBatches(context, a, b));
            }
        }
        return result;
    }

    private static SupervisedTokenDataset supervisedDataset(Tokenizer tokenizer, TokenPacking policy) throws IOException {
        int bos = tokenizer.vocabulary().bosTokenId().orElseThrow(), eos = tokenizer.vocabulary().eosTokenId().orElseThrow();
        var builder = SupervisedTokenDataset.builder().sequenceLength(256).vocabularySize(VOCABULARY).paddingToken(eos).packing(policy);
        for (var example : examples()) {
            int[] p = tokenizer.encode(example.prompt), r = tokenizer.encode(example.response);
            int[] input = new int[p.length + 1], target = Arrays.copyOf(r, r.length + 1);
            input[0] = bos;
            System.arraycopy(p, 0, input, 1, p.length);
            target[r.length] = eos;
            builder.example(input, target);
        }
        return builder.build();
    }

    /** Same seed, same model, same optimizer: identical loss before and after one AdamW step, identical checkpoint. */
    private Map<String, Object> oneUpdate(ExecutionContext context, TokenCorpus legacyCorpus, TokenCorpus candidateCorpus) throws IOException {
        var definition = CausalLanguageModel.builder().name("burrtoken-parity").vocabularySize(VOCABULARY).modelWidth(8).blockCount(1)
                .contextLength(WIDTH).attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions())
                .feedForward(f -> f.hiddenWidth(16).swiGlu()).normalization(NormalizationKind.RMS).tieInputOutputEmbeddings(true)
                .seed(7).define();
        var result = new LinkedHashMap<String, Object>();
        var outcomes = new ArrayList<double[]>();
        var checkpoints = new ArrayList<Path>();
        for (var corpus : List.of(legacyCorpus, candidateCorpus)) {
            Path checkpoint = directory.resolve("checkpoint-" + checkpoints.size() + ".nnj");
            try (var data = packed(corpus, TokenPacking.FILL_ROWS); var model = definition.build(context);
                 var training = DataLoader.builder(context, data).batchSize(2).build();
                 var evaluation = DataLoader.builder(context, data).batchSize(2).build();
                 var trainer = Trainer.builder().model(model).fields("tokens", "labels")
                         .forward("document-packed-causal:v1", batch -> predict(model, batch))
                         .optimizer(Optimizers.adamW().learningRate(.01f).weightDecay(.001f).define()).build()) {
                model.training(false);
                double before = trainer.evaluate(evaluation).loss();
                trainer.fit(training, evaluation, 1, 1);
                double after = trainer.evaluate(evaluation).loss();
                trainer.save(checkpoint, training);
                outcomes.add(new double[]{before, after, trainer.progress().steps()});
                checkpoints.add(checkpoint);
            }
        }
        assertArrayEquals(outcomes.get(0), outcomes.get(1), "loss before, loss after and steps");
        assertEquals(1.0, outcomes.get(1)[2], "exactly one optimizer update");
        assertNotEquals(outcomes.get(1)[0], outcomes.get(1)[1], "the update changed the model");
        assertEquals(-1, Files.mismatch(checkpoints.get(0), checkpoints.get(1)), "checkpoints are byte-identical");
        result.put("loss_before", outcomes.get(1)[0]);
        result.put("loss_after_one_update", outcomes.get(1)[1]);
        result.put("optimizer_steps", (long) outcomes.get(1)[2]);
        result.put("checkpoint_sha256", BurrTokenTokenizer.sha256(Files.readAllBytes(checkpoints.get(1))));
        result.put("checkpoints_byte_identical", true);
        return result;
    }

    private static Tensor predict(CausalLanguageModel model, Batch batch) {
        try (var tokens = batch.get("tokens"); var allowed = batch.get("allowed"); var positions = batch.get("positions")) {
            return model.forward(tokens, allowed, positions);
        }
    }

    private static void writeReceipt(Map<String, Object> receipt) throws IOException {
        String directory = System.getProperty("nnjava.burrtoken.receipts", "");
        if (directory.isBlank()) {
            return;
        }
        boolean vector = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent();
        Files.createDirectories(Path.of(directory));
        Files.writeString(Path.of(directory, "smollm2-training-data-" + (vector ? "vector" : "scalar") + ".json"),
                render(receipt, "") + "\n", StandardCharsets.UTF_8);
    }

    @SuppressWarnings("unchecked")
    private static String render(Object value, String indent) {
        if (value instanceof Map<?, ?> map) {
            var out = new StringBuilder("{");
            String separator = "\n";
            for (var entry : ((Map<String, Object>) map).entrySet()) {
                out.append(separator).append(indent).append("  ").append(ParityHarness.json(entry.getKey())).append(": ")
                        .append(render(entry.getValue(), indent + "  "));
                separator = ",\n";
            }
            return out.append('\n').append(indent).append('}').toString();
        }
        return value instanceof String text ? ParityHarness.json(text) : String.valueOf(value);
    }
}

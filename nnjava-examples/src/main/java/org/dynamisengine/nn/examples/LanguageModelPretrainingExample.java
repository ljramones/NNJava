package org.dynamisengine.nn.examples;

import org.dynamisengine.nn.data.Batch;
import org.dynamisengine.nn.data.DataLoader;
import org.dynamisengine.nn.data.PackedTokenDataset;
import org.dynamisengine.nn.data.TokenCorpus;
import org.dynamisengine.nn.io.ModelDefinitions;
import org.dynamisengine.nn.nn.NormalizationKind;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Tensor;
import org.dynamisengine.nn.training.LearningRateSchedule;
import org.dynamisengine.nn.training.Optimizers;
import org.dynamisengine.nn.training.Trainer;
import org.dynamisengine.nn.transformer.CausalLanguageModel;

import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;

/**
 * Offline corpus pretraining, token-normalized accumulation, held-out perplexity, and exact resume.
 */
public final class LanguageModelPretrainingExample {
    private LanguageModelPretrainingExample() {
    }

    public static void main(String[] args) throws Exception {
        var definition = CausalLanguageModel.builder().name("corpus-decoder").vocabularySize(10)
                .modelWidth(8).blockCount(2).contextLength(8).attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions())
                .feedForward(f -> f.hiddenWidth(16).swiGlu()).normalization(NormalizationKind.RMS)
                .tieInputOutputEmbeddings(true).embeddingDropout(.05f).seed(42).define();
        var directory = Files.createTempDirectory("nnjava-pretraining-");
        var corpusPath = directory.resolve("training.nnjt");
        var checkpoint = directory.resolve("partial.nnj");
        var finalA = directory.resolve("original.nnj");
        var finalB = directory.resolve("resumed.nnj");
        var description = directory.resolve("model.nnjd");
        try {
            // The application supplies tokenized documents, including any desired BOS/EOS IDs.
            // Here 9 is EOS and 0 is padding; tokenization/recipes are deliberately application-owned.
            var documents = new ArrayList<int[]>();
            for (int i = 0; i < 8; i++) {
                documents.add(new int[]{1, 2, 3, 1, 2, 3, 9});
                documents.add(new int[]{2, 3, 1, 2, 3, 9});
            }
            TokenCorpus.write(corpusPath, documents);
            ModelDefinitions.write(description, definition.specification());
            var restoredDefinition = CausalLanguageModel.Definition.fromSpec(ModelDefinitions.read(description));
            try (var context = ExecutionContext.cpu(); var corpus = TokenCorpus.open(corpusPath); var reopened = TokenCorpus.open(corpusPath);
                 var heldOut = TokenCorpus.of(List.of(new int[]{1, 2, 3, 1, 2, 3, 9}, new int[]{2, 3, 1, 2, 3, 9}));
                 var data = PackedTokenDataset.builder(corpus).sequenceLength(8).vocabularySize(10).build();
                 var restoredData = PackedTokenDataset.builder(reopened).sequenceLength(8).vocabularySize(10).build();
                 var validationData = PackedTokenDataset.builder(heldOut).sequenceLength(8).vocabularySize(10).build();
                 var model = definition.build(context); var resumed = restoredDefinition.build(context);
                 var training = DataLoader.builder(context, data).batchSize(2).shuffle(true).seed(123).build();
                 var restoredLoader = DataLoader.builder(context, restoredData).batchSize(2).shuffle(true).seed(123).build();
                 var validation = DataLoader.builder(context, validationData).batchSize(2).build();
                 var original = trainer(model); var restored = trainer(resumed)) {
                model.training(false);
                resumed.training(false);
                var before = original.evaluate(validation);
                original.fit(training, validation, 12, 2);
                original.save(checkpoint, training);
                original.fit(training, validation, 12);
                original.save(finalA, training);
                restored.restore(checkpoint, restoredLoader);
                restored.fit(restoredLoader, validation, 12);
                restored.save(finalB, restoredLoader);
                var after = restored.evaluate(validation);
                if (after.loss() >= before.loss() * .6 || !Double.isFinite(after.perplexity())) {
                    throw new AssertionError("Corpus pretraining failed");
                }
                if (Files.mismatch(finalA, finalB) != -1) {
                    throw new AssertionError("Training resume differs");
                }
                System.out.printf("Packed LM held-out CE: %.6f -> %.6f; perplexity: %.3f -> %.3f; tokens: %d; optimizer steps: %d; exact resume verified%n",
                        before.loss(), after.loss(), before.perplexity(), after.perplexity(), after.weight(), restored.progress().steps());
            }
        } finally {
            for (var path : List.of(corpusPath, checkpoint, finalA, finalB, description)) {
                Files.deleteIfExists(path);
            }
            Files.deleteIfExists(directory);
        }
    }

    private static Trainer trainer(CausalLanguageModel model) {
        return Trainer.builder().model(model).fields("tokens", "labels")
                .forward("document-packed-causal:v1", batch -> predict(model, batch)).accumulationSteps(2)
                .optimizer(Optimizers.adamW().learningRate(.025f).weightDecay(.001f)
                        .schedule(LearningRateSchedule.warmupCosine(2, 48, .2f)).define()).clipGlobalNorm(1).build();
    }

    private static Tensor predict(CausalLanguageModel model, Batch batch) {
        try (var tokens = batch.get("tokens"); var allowed = batch.get("allowed"); var positions = batch.get("positions")) {
            return model.forward(tokens, allowed, positions);
        }
    }
}

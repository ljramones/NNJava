package org.dynamisengine.nn;

import org.dynamisengine.nn.data.DataLoader;
import org.dynamisengine.nn.data.Dataset;
import org.dynamisengine.nn.data.SupervisedTokenDataset;
import org.dynamisengine.nn.data.TokenPacking;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.training.BatchForward;
import org.dynamisengine.nn.training.Checkpoint;
import org.dynamisengine.nn.training.Optimizers;
import org.dynamisengine.nn.training.Trainer;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

class SequenceTrainingTest {
    @TempDir
    Path temporary;

    private static CausalLanguageModel.Definition definition(float dropout) {
        return CausalLanguageModel.builder().name("sequence-training").vocabularySize(16).modelWidth(8).blockCount(2).contextLength(16)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions()).feedForward(f -> f.hiddenWidth(12).swiGlu())
                .embeddingDropout(dropout).residualDropout(dropout).tieInputOutputEmbeddings(true).seed(42).define();
    }

    private static SupervisedTokenDataset data(TokenPacking packing, boolean ignored) {
        var builder = SupervisedTokenDataset.builder().vocabularySize(16).sequenceLength(16).packing(packing);
        int index = 0;
        for (int length : new int[]{2, 8, 3, 7, 4, 6, 5, 5, 3}) {
            int response = length >= 3 ? 2 : 1;
            int[] tokens = new int[length + 1];
            boolean[] mask = new boolean[tokens.length];
            for (int i = 0; i < tokens.length; i++) tokens[i] = 1 + (index + i) % 14;
            tokens[tokens.length - 1] = 0;
            if (!ignored) Arrays.fill(mask, tokens.length - response, tokens.length, true);
            builder.example(tokens, mask);
            index++;
        }
        return builder.build();
    }

    private static DataLoader loader(ExecutionContext context, Dataset data) {
        return DataLoader.builder(context, data).batchSize(4).tokenBudget(10).shuffle(false).build();
    }

    private static BatchForward forward(CausalLanguageModel model) {
        return batch -> {
            try (var t = batch.get("tokens"); var a = batch.get("allowed"); var p = batch.get("positions")) {
                return model.forward(t, a, p);
            }
        };
    }

    private static Trainer trainer(CausalLanguageModel model, int accumulation) {
        return Trainer.builder().model(model).fields("tokens", "labels").forward("sequence:v1", forward(model)).accumulationSteps(accumulation)
                .optimizer(Optimizers.sgd().learningRate(.01f).momentum(.5f).define()).build();
    }

    private static void sameWeights(CausalLanguageModel model, StateDict expected, float tolerance) {
        expected.tensors().forEach((name, value) -> {
            try (var parameter = model.namedParameters().get(name).value()) {
                assertArrayEquals(value.floats(), parameter.toFloatArray(), tolerance, name);
            }
        });
    }

    @Test
    void packedAndBudgetedEpochsMatchTheSameTokenWeightedObjectiveAndGradient() throws Exception {
        try (var context = ExecutionContext.cpu(); var plain = data(TokenPacking.NONE, false);
             var packed = data(TokenPacking.PRESERVE_CONTEXT, false); var reference = definition(0).build(context);
             var full = DataLoader.builder(context, plain).batchSize(100).build(); var expected = trainer(reference, 1)) {
            var initial = StateDict.capture(reference);
            double loss = expected.evaluate(full).loss();
            expected.fit(full, 1);
            var finalState = StateDict.capture(reference);
            for (boolean usePacking : new boolean[]{false, true}) {
                try (var model = definition(0).build(context);
                     var batches = usePacking ? DataLoader.builder(context, packed).batchSize(2).dynamicPadding(true).build() : loader(context, plain);
                     var actual = trainer(model, 1000)) {
                    initial.applyTo(model);
                    assertEquals(loss, actual.evaluate(batches).loss(), 2e-6);
                    var result = actual.fit(batches, 1);
                    assertEquals(1, result.progress().steps());
                    assertEquals(17, result.training().weight());
                    sameWeights(model, finalState, 3e-6f);
                    reference.namedParameters().forEach((name, parameter) -> {
                        try (var a = parameter.value(); var b = model.namedParameters().get(name).value(); var da = a.gradient(); var db = b.gradient()) {
                            assertArrayEquals(da.toFloatArray(), db.toFloatArray(), 3e-5f, name);
                        }
                    });
                }
            }
        }
    }

    @Test
    void partialEpochVariableBatchResumeIsByteIdenticalWithDropoutAndTailWindows() throws Exception {
        Path partial = temporary.resolve("partial.nnj"), a = temporary.resolve("a.nnj"), b = temporary.resolve("b.nnj");
        try (var context = ExecutionContext.cpu(); var data = data(TokenPacking.NONE, false);
             var first = loader(context, data); var second = loader(context, data);
             var validation = DataLoader.builder(context, data).batchSize(4).tokenBudget(20).lengthBucketSize(5).shuffle(true).seed(77).build();
             var model = definition(.1f).build(context); var copy = definition(.1f).build(context);
             var trainer = trainer(model, 2); var restored = trainer(copy, 2)) {
            trainer.fit(first, null, 3, 2);
            assertEquals(2, first.consumedBatches());
            assertEquals(2, first.state().cursor());
            assertNotEquals(first.consumedBatches(), first.state().cursor() / first.state().batchSize());
            var cursor = validation.state();
            var random = model.trainingState();
            assertEquals(17, trainer.evaluate(validation).weight());
            assertEquals(cursor, validation.state());
            assertEquals(random, model.trainingState());
            trainer.save(partial, first);
            trainer.fit(first, 3);
            trainer.save(a, first);
            restored.restore(partial, second);
            restored.fit(second, 3);
            restored.save(b, second);
            assertEquals(-1, Files.mismatch(a, b));
            assertEquals(trainer.progress(), restored.progress());
            assertEquals(first.state(), second.state());
            assertEquals(3, trainer.progress().completedEpochs());
        }
    }

    @Test
    void failedSecondMicrobatchRestoresPlanCursorAndRandomStreams() throws Exception {
        try (var context = ExecutionContext.cpu(); var data = data(TokenPacking.NONE, false);
             var first = loader(context, data); var second = loader(context, data);
             var model = definition(.15f).build(context); var expected = definition(.15f).build(context)) {
            var calls = new AtomicInteger();
            BatchForward normal = forward(model);
            try (var actual = Trainer.builder().model(model).fields("tokens", "labels").accumulationSteps(2)
                    .forward("failure-sequence:v1", batch -> {
                        if (calls.incrementAndGet() == 2)
                            throw new IllegalArgumentException("Injected forward failure");
                        return normal.forward(batch);
                    })
                    .optimizer(Optimizers.sgd().learningRate(.01f).momentum(.5f).define()).build();
                 var reference = trainer(expected, 2)) {
                var cursor = first.state();
                var random = model.trainingState();
                var weights = StateDict.capture(model);
                assertThrows(IllegalArgumentException.class, () -> actual.fit(first, null, 1, 2));
                assertEquals(cursor, first.state());
                assertEquals(random, model.trainingState());
                assertEquals(0, actual.progress().steps());
                sameWeights(model, weights, 0);
                actual.fit(first, null, 1, 2);
                reference.fit(second, null, 1, 2);
                sameWeights(model, StateDict.capture(expected), 0);
                assertEquals(actual.progress(), reference.progress());
            }
        }
    }

    @Test
    void missingOrChangedBatchPolicyRejectsCheckpointBeforeModelMutation() throws Exception {
        Path file = temporary.resolve("policy.nnj"), bad = temporary.resolve("missing-policy.nnj");
        try (var context = ExecutionContext.cpu(); var data = data(TokenPacking.NONE, false);
             var first = loader(context, data); var same = loader(context, data);
             var changed = DataLoader.builder(context, data).batchSize(4).tokenBudget(11).build();
             var source = definition(0).build(context); var target = definition(0).build(context);
             var trainer = trainer(source, 2); var restore = trainer(target, 2)) {
            trainer.fit(first, null, 1, 2);
            trainer.save(file, first);
            var weights = StateDict.capture(target);
            var cursor = changed.state();
            assertThrows(IllegalArgumentException.class, () -> restore.restore(file, changed));
            sameWeights(target, weights, 0);
            assertEquals(cursor, changed.state());
            var loaded = Checkpoint.read(file);
            var metadata = new LinkedHashMap<>(loaded.metadata());
            metadata.remove("loader.batching");
            Checkpoint.write(bad, new Checkpoint.Loaded(loaded.model(), loaded.optimizer(), metadata));
            assertThrows(IllegalArgumentException.class, () -> restore.restore(bad, same));
            sameWeights(target, weights, 0);
            assertEquals(0, restore.progress().steps());
            assertEquals(0, same.state().cursor());
        }
    }

    @Test
    void shortFinalWindowUsesTheRemainingBatchPlanAndResumesExactly() throws Exception {
        Path partial = temporary.resolve("tail-partial.nnj"), a = temporary.resolve("tail-a.nnj"), b = temporary.resolve("tail-b.nnj");
        try (var context = ExecutionContext.cpu();
             var data = SupervisedTokenDataset.builder().vocabularySize(16).sequenceLength(16).packDocuments(false)
                     .example(new int[]{1, 2}, new int[]{0})
                     .example(new int[]{1, 2, 3, 4, 5, 6, 7}, new int[]{8, 0})
                     .example(new int[]{1, 2}, new int[]{3, 0}).build();
             var first = loader(context, data); var second = loader(context, data);
             var model = definition(.1f).build(context); var copy = definition(.1f).build(context);
             var actual = trainer(model, 2); var restored = trainer(copy, 2)) {
            assertEquals(3, first.batchesPerEpoch());
            actual.fit(first, null, 1, 1);
            assertEquals(0, first.state().cursor());
            assertEquals(0, actual.progress().steps());
            actual.fit(first, null, 1, 2);
            actual.save(partial, first);
            assertEquals(1, first.remainingBatches());
            var result = actual.fit(first, 1);
            actual.save(a, first);
            restored.restore(partial, second);
            restored.fit(second, 1);
            restored.save(b, second);
            assertEquals(5, result.training().weight());
            assertEquals(2, result.progress().steps());
            assertEquals(-1, Files.mismatch(a, b));
        }
    }

    @Test
    void allIgnoredVariableBatchesAdvanceTheEpochWithoutOptimizerUpdates() throws Exception {
        try (var context = ExecutionContext.cpu(); var data = data(TokenPacking.NONE, true);
             var loader = loader(context, data); var model = definition(.2f).build(context); var trainer = trainer(model, 2)) {
            var initial = StateDict.capture(model);
            var result = trainer.fit(loader, 1);
            assertEquals(0, result.progress().steps());
            assertEquals(1, result.progress().completedEpochs());
            assertEquals(0, result.training().weight());
            sameWeights(model, initial, 0);
            assertEquals(initial.trainingState(), model.trainingState());
            assertEquals(0, loader.state().cursor());
        }
    }
}

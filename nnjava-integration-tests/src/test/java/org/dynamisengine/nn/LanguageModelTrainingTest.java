package org.dynamisengine.nn;

import org.dynamisengine.nn.data.DataLoader;
import org.dynamisengine.nn.data.PackedTokenDataset;
import org.dynamisengine.nn.data.TensorDataset;
import org.dynamisengine.nn.data.TokenCorpus;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.Parameters;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.training.*;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

class LanguageModelTrainingTest {
    @TempDir
    Path temporary;

    private static CausalLanguageModel.Definition definition(float dropout) {
        return CausalLanguageModel.builder().name("packed-lm-test").vocabularySize(10).modelWidth(8).blockCount(2).contextLength(8)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions()).feedForward(f -> f.hiddenWidth(12).swiGlu())
                .embeddingDropout(dropout).seed(42).define();
    }

    private static BatchForward forward(CausalLanguageModel model) {
        return batch -> {
            try (var tokens = batch.get("tokens"); var allowed = batch.get("allowed"); var positions = batch.get("positions")) {
                return model.forward(tokens, allowed, positions);
            }
        };
    }

    private static Trainer trainer(CausalLanguageModel model) {
        return Trainer.builder().model(model).fields("tokens", "labels").forward("packed-causal:v1", forward(model)).accumulationSteps(2)
                .optimizer(Optimizers.adamW().learningRate(.02f).schedule(LearningRateSchedule.warmupCosine(2, 40, .2f)).define())
                .clipGlobalNorm(1).build();
    }

    private static void sameWeights(org.dynamisengine.nn.nn.Module a, org.dynamisengine.nn.nn.Module b, float tolerance) {
        a.namedParameters().forEach((name, parameter) -> {
            try (var x = parameter.value(); var y = b.namedParameters().get(name).value()) {
                assertArrayEquals(x.toFloatArray(), y.toFloatArray(), tolerance, name);
            }
        });
    }

    @Test
    void packedLogitsAndGradientsMatchIndependentDocumentsWithResetRopePositions() throws Exception {
        try (var context = ExecutionContext.cpu(); var corpus = TokenCorpus.of(List.of(new int[]{1, 2, 3}, new int[]{4, 5, 6}));
             var packed = PackedTokenDataset.builder(corpus).sequenceLength(6).vocabularySize(10).build();
             var separate = PackedTokenDataset.builder(corpus).sequenceLength(2).vocabularySize(10).packDocuments(false).build();
             var a = definition(0).build(context); var b = definition(0).build(context);
             var x = packed.batch(context, new int[]{0}); var y = separate.batch(context, new int[]{0, 1});
             var labelsA = x.get("labels"); var labelsB = y.get("labels")) {
            try (var tape = context.gradientTape(); var logits = forward(a).forward(x); var loss = Losses.crossEntropy(logits, labelsA)) {
                float[] values = logits.toFloatArray();
                for (float value : values) {
                    assertTrue(Float.isFinite(value));
                }
                try (var expected = forward(b).forward(y)) {
                    assertArrayEquals(expected.toFloatArray(), java.util.Arrays.copyOf(values, 40), 2e-6f);
                }
                tape.backward(loss);
            }
            try (var tape = context.gradientTape(); var logits = forward(b).forward(y); var loss = Losses.crossEntropy(logits, labelsB)) {
                tape.backward(loss);
            }
            a.namedParameters().forEach((name, parameter) -> {
                try (var av = parameter.value(); var bv = b.namedParameters().get(name).value(); var ag = av.gradient(); var bg = bv.gradient()) {
                    assertArrayEquals(ag.toFloatArray(), bg.toFloatArray(), 2e-5f, name);
                }
            });
        }
    }

    @Test
    void unequalValidTokenMicrobatchesMatchOneCombinedBatchAndFlushTheShortTail() throws Exception {
        try (var context = ExecutionContext.cpu(); var a = new Linear(context, 1, 2, 42); var b = new Linear(context, 1, 2, 42);
             var input = context.tensor(new float[]{1, 2, 3, 4, 5, 6}, Shape.of(3, 2, 1));
             var target = context.tensor(new int[]{1, -100, 0, 1, -100, 0}, Shape.of(3, 2));
             var data = new TensorDataset(Map.of("input", input, "target", target));
             var micro = DataLoader.builder(context, data).batchSize(1).build(); var combined = DataLoader.builder(context, data).batchSize(2).build();
             var first = Trainer.builder().model(a).accumulationSteps(2).clipGlobalNorm(.3).optimizer(Optimizers.sgd().learningRate(.01f).define()).build();
             var second = Trainer.builder().model(b).clipGlobalNorm(.3).optimizer(Optimizers.sgd().learningRate(.01f).define()).build()) {
            var result = first.fit(micro, 1);
            second.fit(combined, 1);
            assertEquals(new Trainer.Progress(1, 2, 3), result.progress());
            sameWeights(a, b, 2e-7f);
            assertEquals(4, result.training().weight());
            assertEquals(3, result.training().batches());
        }
    }

    @Test
    void stopAndPeriodicCheckpointWaitForTheCompleteWindow() throws Exception {
        Path path = temporary.resolve("periodic.nnj");
        var reference = new AtomicReference<Trainer>();
        var calls = new AtomicInteger();
        var events = new AtomicInteger();
        try (var context = ExecutionContext.cpu(); var model = new Linear(context, 1, 2, 42);
             var input = context.tensor(new float[]{1, 2, 3, 4}, Shape.of(4, 1)); var target = context.tensor(new int[]{1, 0, 1, 0}, Shape.of(4));
             var data = new TensorDataset(Map.of("input", input, "target", target)); var loader = DataLoader.builder(context, data).batchSize(1).build();
             var trainer = Trainer.builder().model(model).accumulationSteps(2).checkpointEvery(1, path)
                     .callback(event -> {
                         events.incrementAndGet();
                         return Trainer.Decision.CONTINUE;
                     })
                     .forward("stop-in-window", batch -> {
                         if (calls.incrementAndGet() == 1) {
                             reference.get().requestStop();
                         }
                         try (var x = batch.get("input")) {
                             return model.forward(x);
                         }
                     }).build()) {
            reference.set(trainer);
            var result = trainer.fit(loader, 1);
            assertEquals(Trainer.StopReason.REQUESTED, result.reason());
            assertEquals(new Trainer.Progress(0, 1, 2), result.progress());
            assertEquals(2, calls.get());
            assertEquals(1, events.get());
            assertTrue(Files.exists(path));
            assertEquals("2", Checkpoint.read(path).metadata().get("loader.cursor"));
            trainer.restore(path, loader);
            trainer.fit(loader, 1);
            assertEquals(new Trainer.Progress(1, 2, 4), trainer.progress());
        }
    }

    @Test
    void legacyUnaryCheckpointsRemainReadableAndNewAccumulationSettingsCannotBeIgnored() throws Exception {
        Path path = temporary.resolve("legacy.nnj");
        try (var context = ExecutionContext.cpu(); var model = new Linear(context, 1, 2, 42);
             var input = context.tensor(new float[]{1, 2}, Shape.of(2, 1)); var target = context.tensor(new int[]{1, 0}, Shape.of(2));
             var data = new TensorDataset(Map.of("input", input, "target", target)); var loader = DataLoader.builder(context, data).batchSize(1).build();
             var trainer = Trainer.builder().model(model).build(); var accumulated = Trainer.builder().model(model).accumulationSteps(2).build()) {
            trainer.fit(loader, null, 1, 1);
            trainer.save(path, loader);
            var current = Checkpoint.read(path);
            for (String version : List.of("1", "2", "3")) {
                var metadata = new LinkedHashMap<>(current.metadata());
                metadata.put("trainer.version", version);
                metadata.remove("trainer.execution");
                if (!version.equals("3")) {
                    metadata.remove("trainer.trainability");
                }
                if (version.equals("1")) {
                    metadata.remove("trainer.forward");
                    metadata.remove("trainer.accumulationSteps");
                    metadata.remove("loader.datasetIdentity");
                }
                Checkpoint.write(path, new Checkpoint.Loaded(current.model(), current.optimizer(), metadata));
                trainer.restore(path, loader);
                assertEquals(new Trainer.Progress(0, 1, 1), trainer.progress());
                assertThrows(IllegalArgumentException.class, () -> accumulated.restore(path, loader));
                assertEquals(1, loader.state().cursor());
                try (var frozen = new Linear(context, 1, 2, 99); var fresh = DataLoader.builder(context, data).batchSize(1).build()) {
                    Parameters.trainOnly(frozen, "bias");
                    var before = StateDict.capture(frozen);
                    try (var selected = Trainer.builder().model(frozen).build()) {
                        var error = assertThrows(IllegalArgumentException.class, () -> selected.restore(path, fresh));
                        if (!version.equals("3")) {
                            assertTrue(error.getMessage().contains("Legacy Trainer"));
                        }
                        assertEquals(0, fresh.state().cursor());
                        before.tensors().forEach((name, value) -> {
                            try (var actual = frozen.namedParameters().get(name).value()) {
                                assertArrayEquals(value.floats(), actual.toFloatArray());
                            }
                        });
                    }
                }
            }
        }
    }

    @Test
    void zeroTokenWindowsDoNotAdvanceOptimizerOrScheduleAndLimitsNeverSplitWindows() throws Exception {
        try (var context = ExecutionContext.cpu(); var model = new Linear(context, 1, 2, 42);
             var input = context.tensor(new float[]{1, 2, 3, 4, 5}, Shape.of(5, 1));
             var target = context.tensor(new int[]{-100, -100, 1, -100, 0}, Shape.of(5));
             var data = new TensorDataset(Map.of("input", input, "target", target)); var loader = DataLoader.builder(context, data).batchSize(1).build();
             var trainer = Trainer.builder().model(model).accumulationSteps(2).build()) {
            var none = trainer.fit(loader, null, 1, 1);
            assertEquals(Trainer.StopReason.BATCH_LIMIT, none.reason());
            assertEquals(0, loader.state().cursor());
            var zero = trainer.fit(loader, null, 1, 3);
            assertEquals(new Trainer.Progress(0, 0, 2), zero.progress());
            var rest = trainer.fit(loader, 1);
            assertEquals(new Trainer.Progress(1, 2, 5), rest.progress());
            assertEquals(2, rest.training().weight());
        }
    }

    @Test
    void packedCorpusResumeAtOptimizerBoundaryIsByteIdenticalWithDropoutAndEvaluation() throws Exception {
        Path source = temporary.resolve("corpus.nnjt"), checkpoint = temporary.resolve("run.nnj");
        Path uninterrupted = temporary.resolve("uninterrupted.nnj"), resumed = temporary.resolve("resumed.nnj");
        TokenCorpus.write(source, List.of(new int[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 1}, new int[]{2, 3, 4, 5, 6, 7, 8}));
        try (var context = ExecutionContext.cpu(); var firstCorpus = TokenCorpus.open(source); var secondCorpus = TokenCorpus.open(source);
             var data = PackedTokenDataset.builder(firstCorpus).sequenceLength(3).vocabularySize(10).build();
             var reopened = PackedTokenDataset.builder(secondCorpus).sequenceLength(3).vocabularySize(10).build();
             var a = definition(.15f).build(context); var b = definition(.15f).build(context);
             var first = DataLoader.builder(context, data).batchSize(1).shuffle(true).seed(123).build();
             var second = DataLoader.builder(context, reopened).batchSize(1).shuffle(true).seed(123).build();
             var validation = DataLoader.builder(context, data).batchSize(2).build(); var ta = trainer(a); var tb = trainer(b)) {
            a.training(false);
            b.training(false);
            var partial = ta.fit(first, validation, 3, 3);
            assertEquals(2, partial.progress().batches());
            ta.save(checkpoint, first);
            ta.fit(first, validation, 3);
            ta.save(uninterrupted, first);
            tb.restore(checkpoint, second);
            tb.fit(second, validation, 3);
            tb.save(resumed, second);
            assertArrayEquals(Files.readAllBytes(uninterrupted), Files.readAllBytes(resumed));
            assertEquals(ta.progress(), tb.progress());
            assertEquals(first.state(), second.state());
            sameWeights(a, b, 0);
            var cursor = validation.state();
            var mode = b.trainingState();
            var result = tb.evaluate(validation);
            assertEquals(15, result.weight());
            assertEquals(Math.exp(result.loss()), result.perplexity());
            assertEquals(cursor, validation.state());
            assertEquals(mode, b.trainingState());
        }
    }

    @Test
    void changedCorpusOrForwardBindingOrAccumulationRejectsRestoreBeforeMutation() throws Exception {
        Path checkpoint = temporary.resolve("run.nnj");
        try (var context = ExecutionContext.cpu(); var a = TokenCorpus.of(List.of(new int[]{1, 2, 3, 4})); var b = TokenCorpus.of(List.of(new int[]{1, 2, 3, 5}));
             var data = PackedTokenDataset.builder(a).sequenceLength(2).vocabularySize(10).build();
             var changed = PackedTokenDataset.builder(b).sequenceLength(2).vocabularySize(10).build();
             var model = definition(0).build(context); var first = DataLoader.builder(context, data).batchSize(1).build();
             var second = DataLoader.builder(context, changed).batchSize(1).build(); var trainer = trainer(model);
             var wrong = Trainer.builder().model(model).fields("tokens", "labels").forward("different", forward(model)).build()) {
            trainer.save(checkpoint, first);
            var before = StateDict.capture(model);
            var cursor = second.state();
            assertThrows(IllegalArgumentException.class, () -> trainer.restore(checkpoint, second));
            assertThrows(IllegalArgumentException.class, () -> wrong.restore(checkpoint, first));
            assertEquals(cursor, second.state());
            assertEquals(0, trainer.progress().steps());
            try (var expected = definition(0).build(context)) {
                before.applyTo(expected);
                sameWeights(model, expected, 0);
            }
        }
    }

    @Test
    void failedLaterMicrobatchRollsBackTheWholeWindowIncludingDropoutAndGradients() throws Exception {
        var calls = new AtomicInteger();
        try (var context = ExecutionContext.cpu(); var corpus = TokenCorpus.of(List.of(new int[]{1, 2, 3, 4, 5, 6, 7}));
             var data = PackedTokenDataset.builder(corpus).sequenceLength(2).vocabularySize(10).build();
             var a = definition(.1f).build(context); var b = definition(.1f).build(context);
             var first = DataLoader.builder(context, data).batchSize(1).build(); var second = DataLoader.builder(context, data).batchSize(1).build();
             var original = Trainer.builder().model(a).fields("tokens", "labels").accumulationSteps(2).forward("failure", batch -> {
                 if (calls.incrementAndGet() == 2) {
                     throw new IllegalArgumentException("Injected second-microbatch failure");
                 }
                 return forward(a).forward(batch);
             }).build();
             var expected = Trainer.builder().model(b).fields("tokens", "labels").accumulationSteps(2).forward("normal", forward(b)).build()) {
            var state = first.state();
            var random = a.trainingState();
            assertThrows(IllegalArgumentException.class, () -> original.fit(first, 1));
            assertEquals(state, first.state());
            assertEquals(random, a.trainingState());
            assertEquals(0, original.progress().steps());
            original.fit(first, 1);
            expected.fit(second, 1);
            sameWeights(a, b, 0);
        }
    }

    @Test
    void explicitPositionsRejectForeignWrongShapeAndOutOfContextValuesBeforeAllocating() {
        try (var context = ExecutionContext.cpu(); var other = ExecutionContext.cpu(); var model = definition(0).build(context);
             var tokens = context.tensor(new int[]{1, 2}, Shape.of(1, 2)); var bad = context.tensor(new int[]{0, -1}, Shape.of(1, 1, 2));
             var shape = context.tensor(new int[]{0, 1}, Shape.of(1, 2)); var foreign = other.tensor(new int[]{0, 1}, Shape.of(1, 1, 2))) {
            int before = context.liveAllocations();
            assertThrows(IllegalArgumentException.class, () -> model.forward(tokens, null, bad));
            assertThrows(IllegalArgumentException.class, () -> model.forward(tokens, null, shape));
            assertThrows(IllegalArgumentException.class, () -> model.forward(tokens, null, foreign));
            assertEquals(before, context.liveAllocations());
        }
    }
}

package org.dynamisengine.nn;

import org.dynamisengine.nn.data.DataLoader;
import org.dynamisengine.nn.data.PackedTokenDataset;
import org.dynamisengine.nn.data.SupervisedTokenDataset;
import org.dynamisengine.nn.data.TokenCorpus;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.Parameter;
import org.dynamisengine.nn.nn.Parameters;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.training.AdamW;
import org.dynamisengine.nn.training.Optimizers;
import org.dynamisengine.nn.training.Trainer;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class FineTuningTest {
    @TempDir
    Path temporary;

    private static CausalLanguageModel.Definition definition() {
        return CausalLanguageModel.builder().vocabularySize(10).modelWidth(8).blockCount(1).contextLength(8)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions()).feedForward(f -> f.hiddenWidth(12)).tieInputOutputEmbeddings(false).seed(42).define();
    }

    private static Trainer trainer(CausalLanguageModel model) {
        return Trainer.builder().model(model).fields("tokens", "labels").accumulationSteps(2)
                .forward("sft-packed:v1", batch -> {
                    try (var t = batch.get("tokens"); var m = batch.get("allowed"); var p = batch.get("positions")) {
                        return model.forward(t, m, p);
                    }
                })
                .optimizer(Optimizers.adamW().learningRate(.025f).epsilon(1e-4f).define()).build();
    }

    private static SupervisedTokenDataset data() {
        return SupervisedTokenDataset.builder().vocabularySize(10).sequenceLength(4)
                .example(new int[]{1, 2, 3}, new int[]{4, 5, 9}).example(new int[]{2}, new int[]{6, 9}).build();
    }

    @Test
    void responseMasksShiftWithTargetsAcrossPackingAndFragmentBoundaries() {
        try (var context = ExecutionContext.cpu(); var data = data(); var batch = data.batch(context, new int[]{0, 1});
             var tokens = batch.get("tokens"); var labels = batch.get("labels"); var positions = batch.get("positions"); var allowed = batch.get("allowed")) {
            assertArrayEquals(new int[]{1, 2, 3, 4, 5, 2, 6, 0}, tokens.toIntArray());
            assertArrayEquals(new int[]{-100, -100, 4, 5, 9, 6, 9, -100}, labels.toIntArray());
            assertArrayEquals(new int[]{0, 1, 2, 3, 0, 0, 1, 0}, positions.toIntArray());
            assertFalse(allowed.toBooleanArray()[(4 + 2) * 4]);
            assertTrue(allowed.toBooleanArray()[(4 + 2) * 4 + 1]);
        }
    }

    @Test
    void fileMasksValidateLengthsFlagsAndCheckpointContentIdentityBeforeTensorAllocation() throws Exception {
        Path tokens = temporary.resolve("tokens.nnjt"), mask = temporary.resolve("mask.nnjt");
        TokenCorpus.write(tokens, List.of(new int[]{1, 2, 3, 4}));
        TokenCorpus.write(mask, List.of(new int[]{0, 0, 1, 1}));
        try (var context = ExecutionContext.cpu(); var corpus = TokenCorpus.open(tokens); var flags = TokenCorpus.open(mask);
             var other = TokenCorpus.of(List.of(new int[]{0, 1, 1, 1})); var invalid = TokenCorpus.of(List.of(new int[]{0, 0, 2, 1}));
             var shortMask = TokenCorpus.of(List.of(new int[]{0, 1}));
             var a = PackedTokenDataset.builder(corpus).lossMask(flags).sequenceLength(4).vocabularySize(10).build();
             var b = PackedTokenDataset.builder(corpus).lossMask(other).sequenceLength(4).vocabularySize(10).build();
             var bad = PackedTokenDataset.builder(corpus).lossMask(invalid).sequenceLength(4).vocabularySize(10).build()) {
            assertNotEquals(a.checkpointIdentity(), b.checkpointIdentity());
            assertThrows(IllegalArgumentException.class, () -> PackedTokenDataset.builder(corpus).lossMask(shortMask).vocabularySize(10).build());
            assertThrows(IllegalArgumentException.class, () -> bad.batch(context, new int[]{0}));
            assertEquals(0, context.liveAllocations());
            try (var batch = a.batch(context, new int[]{0}); var labels = batch.get("labels")) {
                assertArrayEquals(new int[]{-100, 3, 4, -100}, labels.toIntArray());
            }
        }
    }

    @Test
    void frozenSharedLeavesClearGradientsAndRetainInputGradientPropagation() {
        try (var context = ExecutionContext.cpu(); var model = new Linear(context, 2, 2, 42, false);
             var x = context.tensor(new float[]{1, 2}, Shape.of(1, 2), true)) {
            var weight = model.namedParameters().get("weight");
            try (var tape = context.gradientTape(); var y = model.forward(x); var loss = Ops.sum(y)) {
                tape.backward(loss);
            }
            try (var value = weight.value(); var alias = new Parameter("alias", value)) {
                assertTrue(value.hasGradient());
                weight.trainable(false);
                assertFalse(alias.isTrainable());
                assertFalse(value.hasGradient());
                try (var tape = context.gradientTape()) {
                    assertThrows(IllegalStateException.class, () -> alias.trainable(true));
                }
            }
            x.clearGradient();
            try (var tape = context.gradientTape(); var y = model.forward(x); var loss = Ops.sum(y)) {
                tape.backward(loss);
            }
            try (var value = weight.value(); var gradient = x.gradient()) {
                assertFalse(value.hasGradient());
                assertTrue(java.util.Arrays.stream(new double[]{gradient.toFloatArray()[0], gradient.toFloatArray()[1]}).anyMatch(v -> v != 0));
            }
            weight.trainable(true);
            assertTrue(weight.isTrainable());
        }
    }

    @Test
    void tiedSelectionIsAliasAwareAndOptimizersAllocateOnlyTrainableSlots() {
        var definition = CausalLanguageModel.builder().vocabularySize(10).modelWidth(8).blockCount(1).contextLength(4).tieInputOutputEmbeddings(true).define();
        try (var context = ExecutionContext.cpu(); var model = definition.build(context)) {
            Parameters.trainOnly(model, "output.weight");
            assertTrue(model.namedParameters().get("embedding.weight").isTrainable());
            assertEquals(2, model.trainableParameters().size());
            try (var optimizer = new AdamW(model.namedParameters(), .01f)) {
                assertEquals(2, optimizer.state().tensors().size());
            }
            String before = Parameters.trainabilitySignature(model);
            assertThrows(IllegalArgumentException.class, () -> Parameters.trainOnly(model, "missing"));
            assertEquals(before, Parameters.trainabilitySignature(model));
            try (var optimizer = new AdamW(model.namedParameters(), .01f)) {
                Parameters.freeze(model);
                assertThrows(IllegalStateException.class, optimizer::step);
            }
            assertThrows(IllegalArgumentException.class, () -> Trainer.builder().model(model).build());
        }
    }

    @Test
    void selectiveSftLeavesFrozenWeightsUntouchedAndResumesByteForByte() throws Exception {
        Path partial = temporary.resolve("partial.nnj"), a = temporary.resolve("a.nnj"), b = temporary.resolve("b.nnj");
        try (var context = ExecutionContext.cpu(); var data = data(); var model = definition().build(context); var copy = definition().build(context);
             var first = DataLoader.builder(context, data).batchSize(1).shuffle(true).seed(123).build(); var second = DataLoader.builder(context, data).batchSize(1).shuffle(true).seed(123).build()) {
            Parameters.trainOnly(model, "output.weight");
            Parameters.trainOnly(copy, "output.weight");
            var initial = StateDict.capture(model);
            try (var trainer = trainer(model); var restored = trainer(copy)) {
                double before = trainer.evaluate(first).loss();
                trainer.fit(first, null, 30, 2);
                trainer.save(partial, first);
                trainer.fit(first, 29);
                trainer.save(a, first);
                restored.restore(partial, second);
                restored.fit(second, 29);
                restored.save(b, second);
                assertEquals(-1, Files.mismatch(a, b));
                assertTrue(trainer.evaluate(first).loss() < before * .7);
                initial.tensors().forEach((name, value) -> {
                    if (!name.equals("output.weight")) {
                        try (var tensor = model.namedParameters().get(name).value()) {
                            assertArrayEquals(value.floats(), tensor.toFloatArray(), name);
                            assertFalse(tensor.hasGradient());
                        }
                    }
                });
            }
        }
    }

    @Test
    void trainabilityAndMaskMismatchesRejectResumeBeforeAnyMutationAndZeroLossSkipsUpdates() throws Exception {
        Path path = temporary.resolve("run.nnj");
        try (var context = ExecutionContext.cpu(); var data = data();
             var masked = SupervisedTokenDataset.builder().vocabularySize(10).sequenceLength(4).example(new int[]{1, 2, 3}, new boolean[]{false, false, false}).build();
             var model = definition().build(context); var loader = DataLoader.builder(context, data).batchSize(1).build();
             var zero = DataLoader.builder(context, masked).batchSize(1).build(); var trainer = trainer(model)) {
            var result = trainer.fit(zero, 2);
            assertEquals(0, result.progress().steps());
            trainer.save(path, zero);
            var weights = StateDict.capture(model);
            var cursor = loader.state();
            assertThrows(IllegalArgumentException.class, () -> trainer.restore(path, loader));
            assertEquals(cursor, loader.state());
            Parameters.trainOnly(model, "output.weight");
            assertThrows(IllegalStateException.class, () -> trainer.fit(zero, 1));
            try (var fresh = trainer(model)) {
                assertThrows(IllegalArgumentException.class, () -> fresh.restore(path, zero));
            }
            weights.tensors().forEach((name, value) -> {
                try (var tensor = model.namedParameters().get(name).value()) {
                    assertArrayEquals(value.floats(), tensor.toFloatArray());
                }
            });
        }
    }
}

package org.dynamisengine.nn;

import org.dynamisengine.nn.nn.NormalizationKind;

import org.dynamisengine.nn.backend.Backend;
import org.dynamisengine.nn.backend.BackendProviders;
import org.dynamisengine.nn.backend.Operation;
import org.dynamisengine.nn.data.*;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.nn.Lora;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;
import org.dynamisengine.nn.training.Losses;
import org.dynamisengine.nn.training.Optimizers;
import org.dynamisengine.nn.training.Trainer;
import org.dynamisengine.nn.transformer.ActivationCheckpointing;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

class SelectedReadoutTest {
    @Test
    void layerAndAbsentFinalNormalizationRetainSelectedValuesAndGradients() throws Exception {
        for (var normalization : NormalizationKind.values()) for (boolean finalNorm : new boolean[]{false, true}) {
            try (var context = ExecutionContext.cpu(); var model = CausalLanguageModel.builder().name("selected-norm").vocabularySize(16)
                    .modelWidth(8).blockCount(2).contextLength(8).normalization(normalization).finalNormalization(finalNorm)
                    .attention(a -> a.queryHeads(2).keyValueHeads(1)).feedForward(f -> f.hiddenWidth(12).swiGlu()).seed(42).build(context);
                 var tokens = context.tensor(new int[]{1, 2, 3, 4, 5, 6}, Shape.of(2, 3)); var indices = context.tensor(new int[]{0, 3, 5}, Shape.of(3))) {
                Map<String, float[]> gradients = new LinkedHashMap<>(); float[] expected;
                try (var tape = context.gradientTape(); var dense = model.forward(tokens); var flat = Ops.reshape(dense, Shape.of(6, 16));
                     var selected = Ops.gather(flat, 0, indices); var sum = Ops.sum(selected)) {
                    expected = selected.toFloatArray(); tape.backward(sum);
                }
                model.namedParameters().forEach((name, parameter) -> { try (var value = parameter.value(); var gradient = value.gradient()) { gradients.put(name, gradient.toFloatArray()); } });
                model.namedParameters().values().forEach(p -> p.clearGradient());
                try (var tape = context.gradientTape(); var selected = model.forwardSelected(tokens, null, null, indices); var sum = Ops.sum(selected)) {
                    assertArrayEquals(expected, selected.toFloatArray(), 0); tape.backward(sum);
                }
                model.namedParameters().forEach((name, parameter) -> { try (var value = parameter.value(); var gradient = value.gradient()) { assertArrayEquals(gradients.get(name), gradient.toFloatArray(), 3e-5f, name); } });
            }
        }
    }

    @Test
    void failureAfterSelectedForwardRollsBackWindowCursorAndRandomState() throws Exception {
        try (var context = ExecutionContext.cpu(); var data = data(TokenPacking.NONE, true, false);
             var first = DataLoader.builder(context, data).batchSize(1).build(); var second = DataLoader.builder(context, data).batchSize(1).build();
             var model = definition(true, .1f).build(context); var expected = definition(true, .1f).build(context)) {
            var calls = new java.util.concurrent.atomic.AtomicInteger();
            try (var failing = Trainer.builder().model(model).fields("tokens", "selected_labels").accumulationSteps(3)
                    .forward("retry-selected:v1", batch -> {
                        var result = forward(model, batch, true);
                        if (calls.incrementAndGet() == 2) { result.close(); throw new IllegalArgumentException("After selected forward"); }
                        return result;
                    }).optimizer(Optimizers.sgd().learningRate(.01f).define()).build();
                 var reference = Trainer.builder().model(expected).fields("tokens", "selected_labels").accumulationSteps(3)
                         .forward("retry-selected:v1", batch -> forward(expected, batch, true)).optimizer(Optimizers.sgd().learningRate(.01f).define()).build()) {
                var before = StateDict.capture(model); var cursor = first.state(); long allocations = context.liveAllocations();
                assertThrows(IllegalArgumentException.class, () -> failing.fit(first, null, 1, 3));
                sameState(model, before); assertEquals(before.trainingState(), model.trainingState()); assertEquals(cursor, first.state()); assertEquals(0, failing.progress().steps());
                assertEquals(allocations, context.liveAllocations());
                failing.fit(first, null, 1, 3); reference.fit(second, null, 1, 3); sameState(model, StateDict.capture(expected));
            }
        }
    }

    @TempDir
    Path temporary;

    private static CausalLanguageModel.Definition definition(boolean tied, float dropout) {
        return CausalLanguageModel.builder().name("selected-readout").vocabularySize(16).modelWidth(8).blockCount(2).contextLength(16)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions()).feedForward(f -> f.hiddenWidth(12).swiGlu())
                .embeddingDropout(dropout).residualDropout(dropout).tieInputOutputEmbeddings(tied).seed(42).define();
    }

    private static SupervisedTokenDataset data(TokenPacking packing, boolean selected, boolean ignored) {
        var builder = SupervisedTokenDataset.builder().vocabularySize(16).sequenceLength(5).packing(packing).selectedTargets(selected);
        for (int[] tokens : List.of(new int[]{1, 2, 3, 4, 5, 6, 7, 8, 0}, new int[]{2, 3, 9, 0}, new int[]{1, 2, 10, 11, 0})) {
            boolean[] mask = new boolean[tokens.length];
            if (!ignored) Arrays.fill(mask, tokens.length - 2, tokens.length, true);
            builder.example(tokens, mask);
        }
        return builder.build();
    }

    private static Tensor forward(CausalLanguageModel model, Batch batch, boolean selected) {
        try (var t = batch.get("tokens"); var a = batch.get("allowed"); var p = batch.get("positions")) {
            if (!selected) return model.forward(t, a, p);
            try (var indexes = batch.get("selected_indices")) {
                return model.forwardSelected(t, a, p, indexes);
            }
        }
    }

    private static void sameState(CausalLanguageModel model, StateDict expected) {
        expected.tensors().forEach((name, snapshot) -> {
            try (var value = model.namedParameters().get(name).value()) {
                assertArrayEquals(snapshot.floats(), value.toFloatArray(), 0, name);
            }
        });
    }

    private static Trainer trainer(CausalLanguageModel model, boolean selected) {
        return Trainer.builder().model(model).fields("tokens", selected ? "selected_labels" : "labels").accumulationSteps(2)
                .forward(selected ? "selected:v1" : "dense:v1", batch -> forward(model, batch, selected))
                .optimizer(Optimizers.adamW().learningRate(.01f).epsilon(1e-4f).define()).clipGlobalNorm(1).build();
    }

    @Test
    void selectedFieldsPreserveDenseDataAndFlattenUsingActualDynamicWidth() throws Exception {
        try (var context = ExecutionContext.cpu()) {
            for (var packing : TokenPacking.values()) {
                try (var plain = data(packing, false, false); var compact = data(packing, true, false)) {
                    assertNotEquals(plain.checkpointIdentity(), compact.checkpointIdentity());
                    int[] ids = {(int) plain.size() - 1, 0};
                    int width = Math.max(plain.sequenceLength(ids[0]), plain.sequenceLength(ids[1]));
                    try (var a = plain.batch(context, ids, width); var b = compact.batch(context, ids, width);
                         var indices = b.get("selected_indices"); var selectedLabels = b.get("selected_labels"); var denseLabels = b.get("labels")) {
                        assertEquals(Set.of("tokens", "labels", "positions", "allowed"), a.names());
                        for (String name : a.names()) {
                            try (var x = a.get(name); var y = b.get(name)) {
                                assertEquals(x.shape(), y.shape());
                                if (x.dtype() == DType.BOOL) assertArrayEquals(x.toBooleanArray(), y.toBooleanArray());
                                else assertArrayEquals(x.toIntArray(), y.toIntArray());
                            }
                        }
                        int[] labels = denseLabels.toIntArray(), rows = indices.toIntArray(), targets = selectedLabels.toIntArray();
                        int expected = 0;
                        for (int i = 0; i < labels.length; i++)
                            if (labels[i] != -100) {
                                assertEquals(i, rows[expected]);
                                assertEquals(labels[i], targets[expected++]);
                            }
                        assertEquals(expected, rows.length);
                        assertEquals(Shape.of(expected), selectedLabels.shape());
                    }
                }
            }
            assertEquals(0, context.liveAllocations());
        }
    }

    @Test
    void diskCorpusSelectionHonorsOriginalMaskAndNondefaultIgnoreIndex() throws Exception {
        Path tokens = temporary.resolve("tokens.nnjt"), flags = temporary.resolve("flags.nnjt");
        TokenCorpus.write(tokens, List.of(new int[]{1, 2, 3, 4, 5, 0}));
        TokenCorpus.write(flags, List.of(new int[]{0, 0, 0, 1, 0, 1}));
        try (var context = ExecutionContext.cpu(); var corpus = TokenCorpus.open(tokens); var mask = TokenCorpus.open(flags);
             var data = PackedTokenDataset.builder(corpus).lossMask(mask).sequenceLength(3).vocabularySize(16).ignoreIndex(99).selectedTargets(true).build();
             var batch = data.batch(context, new int[]{0, 1}); var indices = batch.get("selected_indices"); var labels = batch.get("selected_labels")) {
            assertArrayEquals(new int[]{2, 4}, indices.toIntArray());
            assertArrayEquals(new int[]{4, 0}, labels.toIntArray());
        }
    }

    @Test
    void selectedLogitsLossAndAllGradientsMatchDenseWithTiedOrUntiedReadout() throws Exception {
        for (boolean tied : new boolean[]{false, true})
            for (int policy : new int[]{0, 2}) {
                try (var context = ExecutionContext.cpu(); var data = data(TokenPacking.PRESERVE_CONTEXT, true, false);
                     var model = definition(tied, 0).build(context); var batch = data.batch(context, new int[]{0, 1, 2})) {
                    model.training(false);
                    model.activationCheckpointing(new ActivationCheckpointing(policy));
                    var configuration = model.configuration();
                    var execution = model.trainingConfiguration();
                    float[] expected;
                    double loss;
                    Map<String, float[]> gradients = new LinkedHashMap<>();
                    try (var tape = context.gradientTape(); var logits = forward(model, batch, false); var labels = batch.get("labels");
                         var indexes = batch.get("selected_indices"); var flat = Ops.reshape(logits, Shape.of(labels.shape().elements(), 16)); var selected = Ops.gather(flat, 0, indexes);
                         var objective = Losses.crossEntropy(logits, labels)) {
                        expected = selected.toFloatArray();
                        loss = objective.item();
                        tape.backward(objective);
                    }
                    model.namedParameters().forEach((name, parameter) -> {
                        try (var value = parameter.value(); var gradient = value.gradient()) {
                            gradients.put(name, gradient.toFloatArray());
                        }
                    });
                    model.namedParameters().values().forEach(p -> p.clearGradient());
                    try (var tape = context.gradientTape(); var logits = forward(model, batch, true); var labels = batch.get("selected_labels"); var objective = Losses.crossEntropy(logits, labels)) {
                        assertEquals(Shape.of(labels.shape().elements(), 16), logits.shape());
                        assertArrayEquals(expected, logits.toFloatArray(), 0);
                        assertEquals(loss, objective.item(), 2e-6);
                        tape.backward(objective);
                    }
                    model.namedParameters().forEach((name, parameter) -> {
                        try (var value = parameter.value(); var gradient = value.gradient()) {
                            assertArrayEquals(gradients.get(name), gradient.toFloatArray(), 3e-5f, name);
                        }
                    });
                    if (!tied) {
                        try (var embedding = model.namedParameters().get("embedding.weight").value(); var grad = embedding.gradient()) {
                            double norm = 0;
                            float[] values = grad.toFloatArray();
                            for (int i = 16; i < 24; i++) norm += Math.abs(values[i]);
                            assertTrue(norm > 1e-8, "Unsupervised prompt token must still receive context gradients");
                        }
                    }
                    assertEquals(configuration, model.configuration());
                    assertEquals(execution, model.trainingConfiguration());
                }
            }
    }

    @Test
    void invalidSelectionsRejectBeforeAllocatingOutputsOrAdvancingRandomState() throws Exception {
        try (var context = ExecutionContext.cpu(); var other = ExecutionContext.cpu(); var model = definition(true, .1f).build(context);
             var tokens = context.tensor(new int[]{1, 2, 3, 4, 5, 6}, Shape.of(2, 3)); var foreign = other.tensor(new int[]{0}, Shape.of(1))) {
            var random = model.trainingState();
            var weights = StateDict.capture(model);
            for (int[] rows : List.of(new int[]{}, new int[]{-1}, new int[]{6}, new int[]{0, 0}, new int[]{2, 1}, new int[]{0, 1, 2, 3, 4, 5, 5})) {
                try (var indices = context.tensor(rows, Shape.of(rows.length))) {
                    long allocations = context.liveAllocations();
                    assertThrows(IllegalArgumentException.class, () -> model.forwardSelected(tokens, null, null, indices));
                    assertEquals(allocations, context.liveAllocations());
                    assertEquals(random, model.trainingState());
                    sameState(model, weights);
                }
            }
            try (var wrongType = context.tensor(new float[]{0}, Shape.of(1)); var wrongRank = context.tensor(new int[]{0}, Shape.of(1, 1))) {
                assertThrows(IllegalArgumentException.class, () -> model.forwardSelected(tokens, null, null, wrongType));
                assertThrows(IllegalArgumentException.class, () -> model.forwardSelected(tokens, null, null, wrongRank));
                assertThrows(IllegalArgumentException.class, () -> model.forwardSelected(tokens, null, null, foreign));
                assertEquals(random, model.trainingState());
            }
        }
    }

    @Test
    void unsupportedGatherOrBackwardCapabilityFailsBeforeRandomExecution() throws Exception {
        for (Operation unavailable : List.of(Operation.GATHER, Operation.SCATTER_ADD)) {
            var actual = BackendProviders.open("vectrix", "cpu");
            var enabled = new java.util.concurrent.atomic.AtomicBoolean();
            Backend restricted = (Backend) Proxy.newProxyInstance(Backend.class.getClassLoader(), new Class<?>[]{Backend.class}, (proxy, method, args) -> {
                if (enabled.get() && method.getName().equals("supports") && args.length == 2 && args[0] == unavailable) return false;
                try {
                    return method.invoke(actual, args);
                } catch (InvocationTargetException error) {
                    throw error.getCause();
                }
            });
            try (var context = ExecutionContext.create(restricted); var model = definition(true, .1f).build(context);
                 var tokens = context.tensor(new int[]{1, 2}, Shape.of(1, 2)); var indices = context.tensor(new int[]{1}, Shape.of(1)); var tape = context.gradientTape()) {
                enabled.set(true);
                var random = model.trainingState();
                long allocations = context.liveAllocations();
                assertThrows(UnsupportedOperationException.class, () -> model.forwardSelected(tokens, null, null, indices));
                assertEquals(random, model.trainingState());
                assertEquals(allocations, context.liveAllocations());
            }
        }
    }

    @Test
    void variableBatchMidEpochResumeWithDropoutAndLoraIsByteIdentical() throws Exception {
        for (boolean adapters : new boolean[]{false, true})
            for (int policy : new int[]{0, 2}) {
                Path partial = temporary.resolve("partial.nnj"), a = temporary.resolve("a.nnj"), b = temporary.resolve("b.nnj");
                try (var context = ExecutionContext.cpu(); var data = data(TokenPacking.NONE, true, false);
                     var first = DataLoader.builder(context, data).batchSize(2).tokenBudget(6).shuffle(true).seed(123).build();
                     var second = DataLoader.builder(context, data).batchSize(2).tokenBudget(6).shuffle(true).seed(123).build();
                     var model = definition(true, .1f).build(context); var copy = definition(true, .1f).build(context)) {
                    if (adapters) {
                        Lora.builder(model).targetSuffixes("attention.query", "attention.value").rank(2).alpha(4).dropout(.1f).apply().definition().applyTo(copy);
                    }
                    model.activationCheckpointing(new ActivationCheckpointing(policy));
                    copy.activationCheckpointing(new ActivationCheckpointing(policy));
                    try (var aTrainer = trainer(model, true); var bTrainer = trainer(copy, true)) {
                        aTrainer.fit(first, null, 2, 2);
                        assertTrue(first.state().cursor() > 0 && first.state().cursor() < first.state().size());
                        var cursor = first.state();
                        var random = model.trainingState();
                        aTrainer.evaluate(first);
                        assertEquals(cursor, first.state());
                        assertEquals(random, model.trainingState());
                        aTrainer.save(partial, first);
                        aTrainer.fit(first, 2);
                        aTrainer.save(a, first);
                        bTrainer.restore(partial, second);
                        bTrainer.fit(second, 2);
                        bTrainer.save(b, second);
                        assertEquals(-1, Files.mismatch(a, b));
                        assertEquals(aTrainer.progress(), bTrainer.progress());
                    }
                }
            }
    }

    @Test
    void denseSelectedCheckpointMismatchRejectsBeforeMutation() throws Exception {
        Path file = temporary.resolve("selected.nnj");
        try (var context = ExecutionContext.cpu(); var selected = data(TokenPacking.NONE, true, false); var dense = data(TokenPacking.NONE, false, false);
             var first = DataLoader.builder(context, selected).batchSize(1).build(); var second = DataLoader.builder(context, dense).batchSize(1).build();
             var source = definition(true, 0).build(context); var target = definition(true, 0).build(context);
             var a = trainer(source, true); var b = trainer(target, false)) {
            a.fit(first, null, 1, 2);
            a.save(file, first);
            var before = StateDict.capture(target);
            var cursor = second.state();
            assertThrows(IllegalArgumentException.class, () -> b.restore(file, second));
            sameState(target, before);
            assertEquals(cursor, second.state());
            assertEquals(0, b.progress().steps());
        }
    }

    @Test
    void emptySelectedTargetsSkipForwardRandomAndOptimizerUpdates() throws Exception {
        try (var context = ExecutionContext.cpu(); var data = data(TokenPacking.PRESERVE_CONTEXT, true, true);
             var model = definition(true, .2f).build(context); var loader = DataLoader.builder(context, data).batchSize(2).dynamicPadding(true).build();
             var trainer = trainer(model, true); var batch = data.batch(context, new int[]{0}); var labels = batch.get("selected_labels")) {
            assertEquals(Shape.of(0), labels.shape());
            var before = StateDict.capture(model);
            var result = trainer.fit(loader, 1);
            assertEquals(0, result.training().weight());
            assertEquals(0, result.progress().steps());
            assertEquals(1, result.progress().completedEpochs());
            sameState(model, before);
            assertEquals(before.trainingState(), model.trainingState());
        }
    }

    @Test
    void allSupervisedSelectionMatchesDenseFlattenedLogitsAndLoss() throws Exception {
        try (var context = ExecutionContext.cpu(); var model = definition(true, 0).build(context);
             var data = SupervisedTokenDataset.builder().vocabularySize(16).sequenceLength(3).selectedTargets(true)
                     .example(new int[]{1, 2, 3, 4}, new boolean[]{true, true, true, true}).example(new int[]{4, 5, 6, 7}, new boolean[]{true, true, true, true}).build();
             var batch = data.batch(context, new int[]{0, 1}); var labels = batch.get("labels"); var compactLabels = batch.get("selected_labels");
             var dense = forward(model, batch, false); var selected = forward(model, batch, true);
             var a = Losses.crossEntropy(dense, labels); var b = Losses.crossEntropy(selected, compactLabels)) {
            assertArrayEquals(dense.toFloatArray(), selected.toFloatArray(), 0);
            assertEquals(a.item(), b.item());
            assertEquals(6, compactLabels.shape().elements());
        }
    }
}

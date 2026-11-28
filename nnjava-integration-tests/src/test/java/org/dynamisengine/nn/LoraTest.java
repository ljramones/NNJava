package org.dynamisengine.nn;

import org.dynamisengine.nn.data.DataLoader;
import org.dynamisengine.nn.data.SupervisedTokenDataset;
import org.dynamisengine.nn.io.LoraAdapters;
import org.dynamisengine.nn.io.StateArchive;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.Lora;
import org.dynamisengine.nn.nn.Parameter;
import org.dynamisengine.nn.nn.Parameters;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.state.TensorSnapshot;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.training.AdamW;
import org.dynamisengine.nn.training.Optimizers;
import org.dynamisengine.nn.training.Trainer;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;

import static org.junit.jupiter.api.Assertions.*;

class LoraTest {
    @TempDir
    Path temporary;

    private static float[] floats(double[] values) {
        float[] result = new float[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = (float) values[i];
        }
        return result;
    }

    private static CausalLanguageModel.Definition definition() {
        return CausalLanguageModel.builder().name("lora-test").vocabularySize(10).modelWidth(8).blockCount(2).contextLength(8)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions()).feedForward(f -> f.hiddenWidth(12)).tieInputOutputEmbeddings(true).seed(42).define();
    }

    private static Lora adapt(CausalLanguageModel model) {
        return Lora.builder(model).targetSuffixes("attention.query", "attention.value").rank(2).alpha(4).dropout(.1f).seed(123).apply();
    }

    private static Trainer trainer(CausalLanguageModel model) {
        return Trainer.builder().model(model).fields("tokens", "labels").accumulationSteps(2)
                .forward("sft-packed:v1", batch -> {
                    try (var t = batch.get("tokens"); var m = batch.get("allowed"); var p = batch.get("positions")) {
                        return model.forward(t, m, p);
                    }
                })
                .optimizer(Optimizers.adamW().learningRate(.015f).epsilon(1e-4f).weightDecay(.01f).define()).clipGlobalNorm(1).build();
    }

    @Test
    void zeroUpInitializationPreservesTheBaseAndOnlyAdaptersReceiveGradients() {
        try (var context = ExecutionContext.cpu(); var model = new Linear(context, 3, 2, 42); var x = context.tensor(new float[]{1, 2, 3}, Shape.of(1, 3)); var expected = model.forward(x)) {
            var plan = Lora.builder(model).targets("$").rank(2).alpha(4).apply();
            assertEquals(2, plan.adapterParameters().size());
            try (var actual = model.forward(x)) {
                assertArrayEquals(expected.toFloatArray(), actual.toFloatArray());
            }
            try (var optimizer = new AdamW(model.namedParameters(), .01f)) {
                try (var tape = context.gradientTape(); var y = model.forward(x); var loss = Ops.sum(y)) {
                    tape.backward(loss);
                }
                for (var entry : plan.baseParameters().entrySet()) {
                    try (var value = entry.getValue().value()) {
                        assertFalse(value.hasGradient());
                        assertFalse(value.requiresGrad());
                    }
                }
                try (var down = plan.adapterParameters().get("lora.down").value(); var gradient = down.gradient()) {
                    for (float value : gradient.toFloatArray()) {
                        assertEquals(0, value, 0);
                    }
                }
                optimizer.step();
                optimizer.zeroGrad();
                try (var tape = context.gradientTape(); var y = model.forward(x); var loss = Ops.sum(y)) {
                    tape.backward(loss);
                }
                try (var down = plan.adapterParameters().get("lora.down").value(); var gradient = down.gradient()) {
                    float norm = 0;
                    for (float value : gradient.toFloatArray()) {
                        norm += Math.abs(value);
                    }
                    assertTrue(norm > 0);
                }
            }
        }
    }

    @Test
    void inputAndBothFactorGradientsMatchAnIndependentDoubleCalculation() {
        float[] a = {.1f, -.2f, .3f, .4f, .2f, -.1f}, b = {.2f, -.3f, .5f, .1f}, input = {1, -2, .5f, -.5f, 1, 2};
        try (var context = ExecutionContext.cpu(); var model = new Linear(context, 3, 2, 42, false); var x = context.tensor(input, Shape.of(2, 3), true)) {
            var plan = Lora.builder(model).targets("$").rank(2).alpha(4).apply();
            for (var entry : plan.adapterParameters().entrySet()) {
                try (var value = entry.getValue().value(); var supplied = context.tensor(entry.getKey().endsWith("down") ? a : b, value.shape())) {
                    context.assign(value, supplied);
                }
            }
            float[] weight;
            try (var value = model.namedParameters().get("weight").value()) {
                weight = value.toFloatArray();
            }
            try (var tape = context.gradientTape(); var y = model.forward(x); var loss = Ops.sum(y)) {
                tape.backward(loss);
            }
            double[] da = new double[6], db = new double[4], dx = new double[6];
            for (int row = 0; row < 2; row++)
                for (int out = 0; out < 2; out++)
                    for (int feature = 0; feature < 3; feature++) {
                        dx[row * 3 + feature] += weight[out * 3 + feature];
                        for (int rank = 0; rank < 2; rank++) {
                            dx[row * 3 + feature] += 2.0 * b[out * 2 + rank] * a[rank * 3 + feature];
                            da[rank * 3 + feature] += 2.0 * b[out * 2 + rank] * input[row * 3 + feature];
                            db[out * 2 + rank] += 2.0 * a[rank * 3 + feature] * input[row * 3 + feature];
                        }
                    }
            try (var av = plan.adapterParameters().get("lora.down").value(); var bv = plan.adapterParameters().get("lora.up").value(); var ag = av.gradient(); var bg = bv.gradient(); var xg = x.gradient()) {
                assertArrayEquals(floats(da), ag.toFloatArray(), 2e-6f);
                assertArrayEquals(floats(db), bg.toFloatArray(), 2e-6f);
                assertArrayEquals(floats(dx), xg.toFloatArray(), 2e-6f);
            }
        }
    }

    @Test
    void vectorAndBatchedInputsHaveTheSameAdapterProjectionAndMixedModesCannotMerge() {
        try (var context = ExecutionContext.cpu(); var model = new Linear(context, 3, 2, 42, false);
             var vector = context.tensor(new float[]{1, 2, 3}, Shape.of(3)); var batch = context.tensor(new float[]{1, 2, 3, 1, 2, 3}, Shape.of(1, 2, 3))) {
            var plan = Lora.builder(model).targets("$").rank(2).apply();
            try (var up = plan.adapterParameters().get("lora.up").value()) {
                context.fill(up, .1f);
            }
            try (var v = model.forward(vector); var b = model.forward(batch)) {
                assertEquals(Shape.of(2), v.shape());
                assertEquals(Shape.of(1, 2, 2), b.shape());
                float[] expected = v.toFloatArray(), actual = b.toFloatArray();
                assertArrayEquals(new float[]{expected[0], expected[1], expected[0], expected[1]}, actual);
            }
            model.training(false);
            model.children().get("lora").training(true);
            assertThrows(IllegalStateException.class, plan::merge);
            model.training(false);
            plan.merge();
            model.children().get("lora").training(true);
            assertThrows(IllegalStateException.class, () -> model.forward(vector));
            plan.unmerge();
        }
    }

    @Test
    void targetValidationPrecedesAllocationAndDefinitionsRoundTrip() {
        try (var context = ExecutionContext.cpu(); var model = definition().build(context)) {
            int allocations = context.liveAllocations();
            String trainability = Parameters.trainabilitySignature(model);
            assertThrows(IllegalArgumentException.class, () -> Lora.builder(model).targets("missing").apply());
            assertThrows(IllegalArgumentException.class, () -> Lora.builder(model).targetSuffixes("not-a-layer").apply());
            assertThrows(IllegalArgumentException.class, () -> Lora.builder(model).targets("output").rank(0).apply());
            assertEquals(allocations, context.liveAllocations());
            assertEquals(trainability, Parameters.trainabilitySignature(model));
            var plan = adapt(model);
            assertEquals(4, plan.definition().targets().size());
            assertEquals(plan.definition(), Lora.Definition.fromMetadata(plan.definition().metadata()));
            assertThrows(IllegalStateException.class, () -> adapt(model));
            assertTrue(plan.baseParameters().values().stream().noneMatch(Parameter::isTrainable));
        }
    }

    @Test
    void mergeParityUnmergeRestoresBaseBitsAndArchivesRequireUnmergedState() throws Exception {
        try (var context = ExecutionContext.cpu(); var model = new Linear(context, 3, 2, 42, false); var input = context.tensor(new float[]{1, 2, 3, 2, -1, .5f}, Shape.of(2, 3))) {
            var plan = Lora.builder(model).targets("$").rank(2).alpha(4).apply();
            try (var up = plan.adapterParameters().get("lora.up").value(); var supplied = context.full(up.shape(), .1f)) {
                context.assign(up, supplied);
            }
            model.training(false);
            float[] original;
            try (var value = model.namedParameters().get("weight").value()) {
                original = value.toFloatArray();
            }
            float[] expected;
            try (var logits = model.forward(input)) {
                expected = logits.toFloatArray();
            }
            plan.merge();
            plan.merge();
            assertTrue(plan.isMerged());
            try (var logits = model.forward(input)) {
                assertArrayEquals(expected, logits.toFloatArray(), 2e-6f);
            }
            assertThrows(IllegalStateException.class, () -> model.training(true));
            assertThrows(IllegalStateException.class, () -> StateArchive.saveWeights(temporary.resolve("bad.nnj"), model));
            assertThrows(IllegalStateException.class, () -> LoraAdapters.save(temporary.resolve("bad-adapter.nnj"), plan));
            plan.unmerge();
            plan.unmerge();
            assertFalse(plan.isMerged());
            try (var value = model.namedParameters().get("weight").value()) {
                assertArrayEquals(original, value.toFloatArray());
            }
            try (var logits = model.forward(input)) {
                assertArrayEquals(expected, logits.toFloatArray());
            }
        }
    }

    @Test
    void changedMergedWeightsCannotBeSilentlyUsedOrOverwritten() {
        try (var context = ExecutionContext.cpu(); var model = new Linear(context, 3, 2, 42, false); var input = context.full(Shape.of(1, 3), 1)) {
            var plan = Lora.builder(model).targets("$").rank(2).apply();
            model.training(false);
            plan.merge();
            try (var up = plan.adapterParameters().get("lora.up").value()) {
                context.fill(up, .1f);
            }
            assertThrows(IllegalStateException.class, () -> model.forward(input));
            plan.unmerge();
            plan.merge();
            try (var weight = model.namedParameters().get("weight").value()) {
                context.fill(weight, 7);
            }
            assertThrows(IllegalStateException.class, plan::unmerge);
            try (var weight = model.namedParameters().get("weight").value()) {
                assertArrayEquals(new float[]{7, 7, 7, 7, 7, 7}, weight.toFloatArray());
            }
        }
    }

    @Test
    void tiedReadoutCannotMergeAndAdapterAttachmentInvalidatesExistingSessions() {
        try (var context = ExecutionContext.cpu(); var model = definition().build(context); var tokens = context.tensor(new int[]{1, 2}, Shape.of(1, 2))) {
            model.training(false);
            try (var old = model.newSession(1)) {
                try (var prefix = Ops.slice(tokens, 1, 0, 1); var ignored = old.prefill(prefix)) {
                }
                var plan = Lora.builder(model).targets("output").rank(2).apply();
                assertThrows(IllegalStateException.class, () -> old.decode(tokens));
                assertThrows(IllegalStateException.class, old::reset);
                assertThrows(IllegalStateException.class, plan::merge);
                try (var full = model.forward(tokens); var session = model.newSession(1); var prefix = Ops.slice(tokens, 1, 0, 1); var suffix = Ops.slice(tokens, 1, 1, 2);
                     var ignored = session.prefill(prefix); var cached = session.decode(suffix); var expected = Ops.slice(full, 1, 1, 2)) {
                    assertArrayEquals(expected.toFloatArray(), cached.toFloatArray(), 2e-6f);
                }
            }
        }
    }

    @Test
    void adapterOnlyArchivesReloadWithoutBasePayloadAndRejectWrongBaseOrShapesBeforeMutation() throws Exception {
        Path file = temporary.resolve("adapter.nnj");
        try (var context = ExecutionContext.cpu(); var model = definition().build(context); var copy = definition().build(context); var wrong = definition().build(context);
             var tokens = context.tensor(new int[]{1, 2}, Shape.of(1, 2))) {
            var plan = adapt(model);
            model.training(false);
            copy.training(false);
            for (var entry : plan.adapterParameters().entrySet()) {
                if (entry.getKey().endsWith("up")) {
                    try (var value = entry.getValue().value()) {
                        context.fill(value, .1f);
                    }
                }
            }
            LoraAdapters.save(file, plan);
            var archive = StateArchive.read(file);
            assertEquals(plan.adapterParameters().keySet(), archive.model().tensors().keySet());
            assertNull(archive.auxiliary());
            var loaded = LoraAdapters.read(file);
            var restored = loaded.attachTo(copy);
            try (var a = model.forward(tokens); var b = copy.forward(tokens)) {
                assertArrayEquals(a.toFloatArray(), b.toFloatArray());
            }
            assertEquals(plan.definition(), restored.definition());
            try (var weight = wrong.namedParameters().get("embedding.weight").value()) {
                context.fill(weight, 0);
            }
            String flags = Parameters.trainabilitySignature(wrong);
            int count = context.liveAllocations();
            assertThrows(IllegalArgumentException.class, () -> loaded.attachTo(wrong));
            assertEquals(flags, Parameters.trainabilitySignature(wrong));
            assertEquals(count, context.liveAllocations());
            var tensors = new LinkedHashMap<>(loaded.tensors());
            tensors.put(tensors.keySet().iterator().next(), new TensorSnapshot(Shape.of(1), new float[]{1}));
            assertThrows(IllegalArgumentException.class, () -> new LoraAdapters.Loaded(loaded.definition(), tensors, loaded.baseFingerprint()).restore(restored));
            byte[] corrupt = Files.readAllBytes(file);
            corrupt[corrupt.length / 2] ^= 1;
            Files.write(file, corrupt);
            assertThrows(java.io.IOException.class, () -> LoraAdapters.read(file));
        }
    }

    @Test
    void loraFineTuningPreservesTheBaseAndCheckpointResumeIncludesAdapterDropout() throws Exception {
        Path partial = temporary.resolve("partial.nnj"), a = temporary.resolve("a.nnj"), b = temporary.resolve("b.nnj");
        try (var context = ExecutionContext.cpu(); var model = definition().build(context); var copy = definition().build(context);
             var data = SupervisedTokenDataset.builder().vocabularySize(10).sequenceLength(4)
                     .example(new int[]{1, 2}, new int[]{3, 4, 9}).example(new int[]{4, 5}, new int[]{6, 7, 9}).example(new int[]{2}, new int[]{3, 9}).build();
             var first = DataLoader.builder(context, data).batchSize(1).shuffle(true).seed(123).build(); var second = DataLoader.builder(context, data).batchSize(1).shuffle(true).seed(123).build()) {
            var base = StateDict.capture(model);
            var plan = adapt(model);
            adapt(copy);
            model.training(false);
            copy.training(false);
            try (var trainer = trainer(model); var restored = trainer(copy)) {
                double before = trainer.evaluate(first).loss();
                trainer.fit(first, null, 20, 2);
                trainer.save(partial, first);
                trainer.fit(first, 20);
                trainer.save(a, first);
                restored.restore(partial, second);
                restored.fit(second, 20);
                restored.save(b, second);
                assertEquals(-1, Files.mismatch(a, b));
                assertTrue(trainer.evaluate(first).loss() < before);
                base.tensors().forEach((name, value) -> {
                    try (var tensor = plan.baseParameters().get(name).value()) {
                        assertArrayEquals(value.floats(), tensor.toFloatArray(), name);
                        assertFalse(tensor.hasGradient());
                    }
                });
            }
        }
    }
}

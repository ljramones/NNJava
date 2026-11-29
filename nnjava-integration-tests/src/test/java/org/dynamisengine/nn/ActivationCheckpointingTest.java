package org.dynamisengine.nn;

import org.dynamisengine.nn.data.DataLoader;
import org.dynamisengine.nn.data.SupervisedTokenDataset;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.nn.*;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.training.Checkpoint;
import org.dynamisengine.nn.training.Losses;
import org.dynamisengine.nn.training.Optimizers;
import org.dynamisengine.nn.training.Trainer;
import org.dynamisengine.nn.transformer.ActivationCheckpointing;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

class ActivationCheckpointingTest {
    @TempDir
    Path temporary;

    private static CausalLanguageModel.Definition definition() {
        return CausalLanguageModel.builder().name("checkpointing-test").vocabularySize(12).modelWidth(8).blockCount(3).contextLength(8)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions().dropout(.1f)).feedForward(f -> f.hiddenWidth(12).swiGlu())
                .embeddingDropout(.1f).residualDropout(.1f).tieInputOutputEmbeddings(true).seed(42).define();
    }

    private static Lora adapt(CausalLanguageModel model) {
        return Lora.builder(model).targetSuffixes("attention.query", "attention.value").rank(2).alpha(4).dropout(.2f).seed(123).apply();
    }

    private static SupervisedTokenDataset data() {
        return SupervisedTokenDataset.builder().vocabularySize(12).sequenceLength(4)
                .example(new int[]{1, 2}, new int[]{3, 4, 11}).example(new int[]{4, 5}, new int[]{6, 7, 11}).example(new int[]{2}, new int[]{3, 11}).build();
    }

    private static Trainer trainer(CausalLanguageModel model) {
        return Trainer.builder().model(model).fields("tokens", "labels").accumulationSteps(2)
                .forward("checkpoint-packed:v1", batch -> {
                    try (var t = batch.get("tokens"); var m = batch.get("allowed"); var p = batch.get("positions")) {
                        return model.forward(t, m, p);
                    }
                })
                .optimizer(Optimizers.adamW().learningRate(.01f).epsilon(1e-4f).weightDecay(.01f).define()).clipGlobalNorm(1).build();
    }

    private static void gradients(org.dynamisengine.nn.nn.Module expected, org.dynamisengine.nn.nn.Module actual, float tolerance) {
        expected.namedParameters().forEach((name, parameter) -> {
            try (var a = parameter.value(); var b = actual.namedParameters().get(name).value()) {
                assertEquals(a.hasGradient(), b.hasGradient(), name);
                if (a.hasGradient()) {
                    try (var da = a.gradient(); var db = b.gradient()) {
                        assertArrayEquals(da.toFloatArray(), db.toFloatArray(), tolerance, name);
                    }
                }
            }
        });
    }

    @Test
    void moduleForwardFailuresRestoreRandomStateAndNoGradientCallsRunOnlyOnce() {
        try (var context = ExecutionContext.cpu(); var module = new Dropout(context, .2f, 42); var input = context.full(Shape.of(2, 3), 1, true)) {
            var before = module.trainingState();
            try (var tape = context.gradientTape()) {
                assertThrows(IllegalArgumentException.class, () -> Recomputation.apply(List.of(module), List.of(input), values -> {
                    try (var ignored = module.forward(values.getFirst())) {
                        throw new IllegalArgumentException("after dropout");
                    }
                }));
                assertEquals(before, module.trainingState());
                assertSame(tape, context.activeTape());
            }
            var calls = new AtomicInteger();
            try (var value = Recomputation.apply(List.of(module), List.of(input), values -> {
                calls.incrementAndGet();
                return module.forward(values.getFirst());
            })) {
            }
            assertEquals(1, calls.get());
        }
    }

    @Test
    void deferredRecomputationFailureDrainsAllBuffers() {
        var backend = new DeferredBackend();
        var context = ExecutionContext.create(backend);
        try {
            try (var x = context.full(Shape.of(2), 2, true)) {
                var calls = new AtomicInteger();
                try (var tape = context.gradientTape(); var result = tape.checkpoint(List.of(x), List.of(), values -> {
                    if (calls.incrementAndGet() == 2) {
                        backend.failNextKernel = true;
                    }
                    return Ops.square(values.getFirst());
                }); var loss = Ops.sum(result)) {
                    assertThrows(IllegalStateException.class, () -> tape.backward(loss));
                }
            }
        } finally {
            assertThrows(IllegalStateException.class, context::close);
        }
        assertTrue(backend.allocations.stream().allMatch(org.dynamisengine.nn.backend.Buffer::isClosed));
    }

    @Test
    void legacyTrainerMetadataOnlyMigratesToDefaultExecutionPolicies() throws Exception {
        var path = temporary.resolve("legacy-policy.nnj");
        try (var context = ExecutionContext.cpu(); var model = definition().build(context); var copy = definition().build(context); var data = data();
             var loader = DataLoader.builder(context, data).batchSize(1).build(); var fresh = DataLoader.builder(context, data).batchSize(1).build(); var trainer = trainer(model)) {
            trainer.fit(loader, 1);
            trainer.save(path, loader);
            var current = Checkpoint.read(path);
            var metadata = new LinkedHashMap<>(current.metadata());
            metadata.put("trainer.version", "3");
            metadata.remove("trainer.execution");
            Checkpoint.write(path, new Checkpoint.Loaded(current.model(), current.optimizer(), metadata));
            trainer.restore(path, loader);
            copy.activationCheckpointing(ActivationCheckpointing.everyBlock());
            var before = StateDict.capture(copy);
            try (var checkpointed = trainer(copy)) {
                assertThrows(IllegalArgumentException.class, () -> checkpointed.restore(path, fresh));
            }
            assertEquals(0, fresh.state().cursor());
            assertEquals(before.trainingState(), copy.trainingState());
            before.tensors().forEach((name, value) -> {
                try (var actual = copy.namedParameters().get(name).value()) {
                    assertArrayEquals(value.floats(), actual.toFloatArray());
                }
            });
        }
    }

    @Test
    void recomputedVjpMatchesIndependentAlgebraWithRepeatedBoundariesAndParameters() {
        try (var context = ExecutionContext.cpu()) {
            try (var x = context.tensor(new float[]{1, -2, .5f}, Shape.of(3), true); var weight = context.full(Shape.of(), 2, true)) {
                try (var tape = context.gradientTape(); var loss = Ops.sum(x)) {
                    tape.backward(loss);
                }
                var calls = new AtomicInteger();
                try (var tape = context.gradientTape(); var result = tape.checkpoint(List.of(x, x), List.of(weight, weight), values -> {
                    calls.incrementAndGet();
                    try (var product = Ops.multiply(values.getFirst(), weight); var sum = Ops.add(product, values.get(1))) {
                        return Ops.square(sum);
                    }
                }); var total = Ops.sum(result)) {
                    assertArrayEquals(new float[]{9, 36, 2.25f}, result.toFloatArray());
                    assertThrows(IllegalStateException.class, () -> context.fill(weight, 3));
                    tape.backward(total);
                }
                try (var dx = x.gradient(); var dw = weight.gradient()) {
                    assertArrayEquals(new float[]{19, -35, 10}, dx.toFloatArray());
                    assertEquals(31.5f, dw.item());
                }
                assertEquals(2, calls.get());
            }
            assertEquals(0, context.liveAllocations());
        }
    }

    @Test
    void stridedBoundariesAndBooleanInputsPreserveGradientsAndFrozenDependencies() {
        try (var context = ExecutionContext.cpu(); var x = context.tensor(new float[]{1, 2, 3, 4, 5, 6}, Shape.of(2, 3), true);
             var frozen = context.full(Shape.of(), 2); var mask = context.tensor(new boolean[]{true, false, false, true, true, false}, Shape.of(3, 2))) {
            try (var tape = context.gradientTape(); var view = Ops.transpose(x); var result = tape.checkpoint(List.of(view, mask), List.of(frozen), values -> {
                try (var square = Ops.square(values.getFirst()); var scaled = Ops.multiply(square, frozen); var zero = context.full(scaled.shape(), 0)) {
                    return Ops.where(values.get(1), scaled, zero);
                }
            }); var total = Ops.sum(result)) {
                tape.backward(total);
            }
            try (var gradient = x.gradient()) {
                assertArrayEquals(new float[]{4, 0, 12, 0, 20, 0}, gradient.toFloatArray());
            }
            assertFalse(frozen.hasGradient());
            context.fill(frozen, 3);
        }
    }

    @Test
    void identityAndConstantRegionsHaveTheExpectedGradients() {
        try (var context = ExecutionContext.cpu(); var x = context.full(Shape.of(2), 3, true)) {
            try (var tape = context.gradientTape(); var result = tape.checkpoint(List.of(x), List.of(), values -> values.getFirst().retain()); var loss = Ops.sum(result)) {
                tape.backward(loss);
            }
            try (var dx = x.gradient()) {
                assertArrayEquals(new float[]{1, 1}, dx.toFloatArray());
            }
            x.clearGradient();
            try (var tape = context.gradientTape(); var result = tape.checkpoint(List.of(x), List.of(), values -> context.full(Shape.of(2), 7)); var loss = Ops.sum(result)) {
                tape.backward(loss);
            }
            assertFalse(x.hasGradient());
        }
    }

    @Test
    void recomputationFailureNeverCommitsPartialContributionsAndReleasesSavedStorage() {
        try (var context = ExecutionContext.cpu()) {
            try (var x = context.full(Shape.of(2), 2, true); var weight = context.full(Shape.of(), 3, true)) {
                try (var tape = context.gradientTape(); var initial = Ops.scale(weight, 7)) {
                    tape.backward(initial);
                }
                var calls = new AtomicInteger();
                try (var tape = context.gradientTape(); var result = tape.checkpoint(List.of(x), List.of(weight), values -> {
                    if (calls.incrementAndGet() == 2) {
                        throw new IllegalArgumentException("recompute failed");
                    }
                    return Ops.multiply(values.getFirst(), weight);
                }); var sum = Ops.sum(result); var direct = Ops.square(weight); var loss = Ops.add(sum, direct)) {
                    assertThrows(IllegalArgumentException.class, () -> tape.backward(loss));
                }
                assertNull(context.activeTape());
                assertFalse(x.hasGradient());
                try (var gradient = weight.gradient()) {
                    assertEquals(7, gradient.item());
                }
                context.fill(weight, 4);
                context.fill(x, 5);
            }
            assertEquals(0, context.liveAllocations());
        }
    }

    @Test
    void undeclaredParametersAndForeignHistoryAreRejectedWithoutCommittingGradients() {
        try (var context = ExecutionContext.cpu(); var x = context.full(Shape.of(2), 2, true); var hidden = context.full(Shape.of(), 3, true)) {
            try (var tape = context.gradientTape(); var result = tape.checkpoint(List.of(x), List.of(), values -> Ops.multiply(values.getFirst(), hidden)); var loss = Ops.sum(result)) {
                assertThrows(IllegalStateException.class, () -> tape.backward(loss));
            }
            assertFalse(x.hasGradient());
            assertFalse(hidden.hasGradient());
            try (var tape = context.gradientTape(); var intermediate = Ops.square(x);
                 var result = tape.checkpoint(List.of(intermediate), List.of(), values -> Ops.square(intermediate)); var loss = Ops.sum(result)) {
                assertThrows(IllegalStateException.class, () -> tape.backward(loss));
            }
            assertFalse(x.hasGradient());
        }
    }

    @Test
    void failedInitialForwardRestoresOuterRecordingAndDoesNotPinDependencies() {
        try (var context = ExecutionContext.cpu(); var x = context.full(Shape.of(), 2, true); var tape = context.gradientTape()) {
            assertThrows(IllegalArgumentException.class, () -> tape.checkpoint(List.of(x), List.of(), values -> {
                throw new IllegalArgumentException("initial forward failed");
            }));
            assertSame(tape, context.activeTape());
            try (var loss = Ops.square(x)) {
                tape.backward(loss);
            }
            context.fill(x, 5);
            try (var dx = x.gradient()) {
                assertEquals(4, dx.item());
            }
        }
    }

    @Test
    void nestedRegionsAccumulateOnlyOnce() {
        try (var context = ExecutionContext.cpu(); var x = context.full(Shape.of(), 2, true); var tape = context.gradientTape();
             var result = tape.checkpoint(List.of(x), List.of(), values -> {
                 var active = context.activeTape();
                 if (active == null) {
                     return Ops.square(values.getFirst());
                 }
                 return active.checkpoint(values, List.of(), inner -> Ops.square(inner.getFirst()));
             })) {
            tape.backward(result);
            try (var dx = x.gradient()) {
                assertEquals(4, dx.item());
            }
        }
    }

    @Test
    void repeatedModuleRegionsReplayDropoutWithoutAdvancingItsLiveState() {
        try (var context = ExecutionContext.cpu(); var model = new Sequential(context, new Linear(context, 3, 3, 42), new Dropout(context, .25f, 123));
             var copy = new Sequential(context, new Linear(context, 3, 3, 42), new Dropout(context, .25f, 123)); var x = context.full(Shape.of(2, 3), 1, true);
             var y = context.full(Shape.of(2, 3), 1, true)) {
            StateDict.capture(model).applyTo(copy);
            try (var tape = context.gradientTape(); var a = model.forward(x); var b = model.forward(a); var loss = Ops.sum(b)) {
                tape.backward(loss);
            }
            var before = copy.trainingState();
            try (var tape = context.gradientTape(); var a = Recomputation.forward(copy, y); var b = Recomputation.forward(copy, a); var loss = Ops.sum(b)) {
                assertNotEquals(before, copy.trainingState());
                var after = copy.trainingState();
                tape.backward(loss);
                assertEquals(after, copy.trainingState());
            }
            assertEquals(model.trainingState(), copy.trainingState());
            try (var dx = x.gradient(); var dy = y.gradient()) {
                assertArrayEquals(dx.toFloatArray(), dy.toFloatArray());
            }
            gradients(model, copy, 2e-6f);
        }
    }

    private void transformerParity(boolean lora) throws Exception {
        for (int segment : List.of(1, 2, 9)) {
            try (var context = ExecutionContext.cpu(); var source = definition().build(context); var target = definition().build(context); var data = data(); var batch = data.batch(context, new int[]{0, 1});
                 var tokens = batch.get("tokens"); var mask = batch.get("allowed"); var positions = batch.get("positions"); var labels = batch.get("labels")) {
                if (lora) {
                    adapt(source);
                    adapt(target);
                }
                StateDict.capture(source).applyTo(target);
                target.activationCheckpointing(ActivationCheckpointing.segmentsOf(segment));
                float[] logits;
                try (var tape = context.gradientTape(); var output = source.forward(tokens, mask, positions); var loss = Losses.crossEntropy(output, labels)) {
                    logits = output.toFloatArray();
                    tape.backward(loss);
                }
                try (var tape = context.gradientTape(); var output = target.forward(tokens, mask, positions); var loss = Losses.crossEntropy(output, labels)) {
                    assertArrayEquals(logits, output.toFloatArray());
                    var after = target.trainingState();
                    tape.backward(loss);
                    assertEquals(after, target.trainingState());
                }
                assertEquals(source.trainingState(), target.trainingState());
                gradients(source, target, 0);
            }
        }
    }

    @Test
    void decoderSegmentsMatchOrdinaryGradientsWithPackedPositionsAndAllDropoutStreams() throws Exception {
        transformerParity(false);
    }

    @Test
    void loraWorksWhenFrozenEmbeddingBoundariesDoNotRequireGradients() throws Exception {
        transformerParity(true);
    }

    @Test
    void checkpointedLoraTrainingResumesByteForByteAndPolicyMismatchesDoNotMutate() throws Exception {
        var partial = temporary.resolve("partial.nnj");
        var a = temporary.resolve("a.nnj");
        var b = temporary.resolve("b.nnj");
        try (var context = ExecutionContext.cpu(); var model = definition().build(context); var copy = definition().build(context); var data = data();
             var first = DataLoader.builder(context, data).batchSize(1).shuffle(true).seed(123).build(); var second = DataLoader.builder(context, data).batchSize(1).shuffle(true).seed(123).build()) {
            adapt(model);
            adapt(copy);
            model.activationCheckpointing(ActivationCheckpointing.segmentsOf(2));
            copy.activationCheckpointing(ActivationCheckpointing.segmentsOf(2));
            try (var trainer = trainer(model); var restored = trainer(copy)) {
                trainer.fit(first, null, 4, 2);
                trainer.save(partial, first);
                trainer.fit(first, 4);
                trainer.save(a, first);
                restored.restore(partial, second);
                restored.fit(second, 4);
                restored.save(b, second);
                assertEquals(-1, Files.mismatch(a, b));
            }
            copy.activationCheckpointing(ActivationCheckpointing.everyBlock());
            var before = StateDict.capture(copy);
            var cursor = second.state();
            try (var wrong = trainer(copy)) {
                assertThrows(IllegalArgumentException.class, () -> wrong.restore(partial, second));
            }
            assertEquals(cursor, second.state());
            before.tensors().forEach((name, value) -> {
                try (var tensor = copy.namedParameters().get(name).value()) {
                    assertArrayEquals(value.floats(), tensor.toFloatArray());
                }
            });
            try (var bound = trainer(copy)) {
                copy.activationCheckpointing(ActivationCheckpointing.disabled());
                assertThrows(IllegalStateException.class, () -> bound.evaluate(second));
            }
        }
    }

    @Test
    void executionPolicyLeavesArchitectureAndInferenceWeightsCompatibleAndRejectsChangesDuringRecording() {
        try (var context = ExecutionContext.cpu(); var model = definition().build(context); var copy = definition().build(context); var tokens = context.tensor(new int[]{1, 2}, Shape.of(1, 2))) {
            var specification = model.definition().specification();
            var original = StateDict.capture(model);
            model.activationCheckpointing(ActivationCheckpointing.everyBlock());
            original.applyTo(model);
            assertEquals(specification, model.definition().specification());
            assertThrows(IllegalArgumentException.class, () -> ActivationCheckpointing.segmentsOf(0));
            try (var tape = context.gradientTape(); var output = model.forward(tokens)) {
                assertThrows(IllegalStateException.class, () -> model.activationCheckpointing(ActivationCheckpointing.disabled()));
            }
            model.training(false);
            copy.training(false);
            try (var a = model.forward(tokens); var b = copy.forward(tokens)) {
                assertArrayEquals(a.toFloatArray(), b.toFloatArray());
            }
        }
    }
}

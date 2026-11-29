package org.dynamisengine.nn.backend.gpu;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.nn.data.*;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.nn.*;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.training.*;
import org.dynamisengine.nn.transformer.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.*;
import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
class GpuSelectedReadoutHardwareTest {
    @TempDir Path temporary;
    private static GpuDevice device() throws Exception {
        var provider = (GpuProvider) Class.forName(System.getProperty("nn.gpu.backend").equals("METAL")
                ? "org.dynamisengine.gpu.metal.MetalProvider" : "org.dynamisengine.gpu.vulkan.VulkanProvider").getConstructor().newInstance();
        return provider.adapters().getFirst().open();
    }
    private static CausalLanguageModel.Definition definition() {
        return CausalLanguageModel.builder().name("gpu-selected").vocabularySize(16).modelWidth(8).blockCount(2).contextLength(16)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions()).feedForward(f -> f.hiddenWidth(12).swiGlu())
                .embeddingDropout(.1f).residualDropout(.1f).tieInputOutputEmbeddings(true).seed(42).define();
    }
    private static SupervisedTokenDataset data(boolean ignored) {
        var builder = SupervisedTokenDataset.builder().sequenceLength(5).vocabularySize(16).packing(TokenPacking.PRESERVE_CONTEXT).selectedTargets(true);
        for (int length : new int[]{8, 3, 4, 5, 2, 4}) {
            int[] tokens = new int[length + 1]; boolean[] mask = new boolean[length + 1];
            for (int i = 0; i < tokens.length; i++) tokens[i] = 1 + i % 14;
            if (!ignored) Arrays.fill(mask, tokens.length - 2, tokens.length, true);
            builder.example(tokens, mask);
        }
        return builder.build();
    }
    private static DataLoader loader(ExecutionContext context, Dataset data) {
        return DataLoader.builder(context, data).batchSize(2).tokenBudget(6).lengthBucketSize(3).shuffle(true).seed(123).build();
    }
    private static Trainer trainer(CausalLanguageModel model) {
        return Trainer.builder().model(model).fields("tokens", "selected_labels").accumulationSteps(2)
                .forward("gpu-selected:v1", batch -> {
                    try (var t = batch.get("tokens"); var a = batch.get("allowed"); var p = batch.get("positions"); var s = batch.get("selected_indices")) {
                        return model.forwardSelected(t, a, p, s);
                    }
                }).optimizer(Optimizers.adamW().learningRate(.01f).epsilon(1e-4f).weightDecay(.01f).define()).clipGlobalNorm(1).build();
    }
    private static void compare(float[] expected, float[] actual, GpuMode mode) {
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            if (mode == GpuMode.EXACT) assertEquals(Float.floatToIntBits(expected[i]), Float.floatToIntBits(actual[i]), "bits " + i);
            else assertEquals(expected[i], actual[i], 3e-4f * Math.max(1, Math.abs(expected[i])), "value " + i);
        }
    }

    @Test
    void selectedTrainingMatchesCpuGradientsWeightsMomentsAndEvaluation() throws Exception {
        for (var mode : GpuMode.values()) for (int policy : new int[]{0, 2}) for (boolean adapters : new boolean[]{false, true}) {
            var backend = new GpuBackend(device(), mode);
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend); var data = data(false)) {
                try (var source = definition().build(cpu); var target = definition().build(gpu, ParameterInitialization.ZEROS);
                     var first = loader(cpu, data); var second = loader(gpu, data)) {
                    if (adapters) Lora.builder(source).targetSuffixes("attention.query", "attention.value").targets("output").rank(2).alpha(4).dropout(.1f).apply()
                            .definition().applyTo(target, ParameterInitialization.ZEROS);
                    source.activationCheckpointing(new ActivationCheckpointing(policy)); target.activationCheckpointing(new ActivationCheckpointing(policy));
                    StateDict.capture(source).applyTo(target);
                    try (var a = trainer(source); var b = trainer(target)) {
                        for (int step = 0; step < 3; step++) {
                            var expected = a.fit(first, null, 3, 2); var actual = b.fit(second, null, 3, 2);
                            compare(new float[]{(float) expected.training().loss()}, new float[]{(float) actual.training().loss()}, mode);
                            assertEquals(first.state(), second.state()); assertEquals(source.trainingState(), target.trainingState());
                            source.namedParameters().forEach((name, parameter) -> {
                                try (var x = parameter.value(); var y = target.namedParameters().get(name).value()) {
                                    compare(x.toFloatArray(), y.toFloatArray(), mode);
                                    if (parameter.isTrainable()) try (var dx = x.gradient(); var dy = y.gradient()) { compare(dx.toFloatArray(), dy.toFloatArray(), mode); }
                                    else { assertFalse(x.hasGradient()); assertFalse(y.hasGradient()); }
                                }
                            });
                            Path x = temporary.resolve("cpu.nnj"), y = temporary.resolve("gpu.nnj"); a.save(x, first); b.save(y, second);
                            var left = Checkpoint.read(x).optimizer(); var right = Checkpoint.read(y).optimizer(); assertEquals(left.counters(), right.counters());
                            left.tensors().forEach((name, tensor) -> compare(tensor.floats(), right.tensors().get(name).floats(), mode));
                        }
                        var cursor = second.state(); var random = target.trainingState();
                        assertEquals(a.evaluate(first).loss(), b.evaluate(second).loss(), mode == GpuMode.EXACT ? 0 : 3e-4);
                        assertEquals(cursor, second.state()); assertEquals(random, target.trainingState());
                    }
                }
                gpu.synchronize(); assertEquals(0, gpu.liveAllocations()); assertEquals(0, backend.liveBufferHandles());
            }
        }
    }

    @Test
    void selectedMidEpochResumeWithDropoutAndRecomputationIsByteIdentical() throws Exception {
        for (var mode : GpuMode.values()) for (int policy : new int[]{0, 2}) {
            var backend = new GpuBackend(device(), mode);
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend); var data = data(false);
                 var initial = definition().build(cpu); var source = definition().build(gpu, ParameterInitialization.ZEROS);
                 var copy = definition().build(gpu, ParameterInitialization.ZEROS); var first = loader(gpu, data); var second = loader(gpu, data)) {
                StateDict.capture(initial).applyTo(source);
                source.activationCheckpointing(new ActivationCheckpointing(policy)); copy.activationCheckpointing(new ActivationCheckpointing(policy));
                try (var a = trainer(source); var b = trainer(copy)) {
                    Path partial = temporary.resolve("partial.nnj"), x = temporary.resolve("a.nnj"), y = temporary.resolve("b.nnj");
                    a.fit(first, null, 2, 2); assertTrue(first.state().cursor() > 0 && first.state().cursor() < first.state().size()); a.save(partial, first);
                    a.fit(first, 2); a.save(x, first); b.restore(partial, second); b.fit(second, 2); b.save(y, second);
                    assertEquals(-1, Files.mismatch(x, y));
                }
            }
        }
    }

    @Test
    void emptySelectedGpuBatchesSkipForwardAndKeepModelAndRandomState() throws Exception {
        for (var mode : GpuMode.values()) {
            var backend = new GpuBackend(device(), mode);
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend); var data = data(true);
                 var initial = definition().build(cpu); var model = definition().build(gpu, ParameterInitialization.ZEROS);
                 var loader = loader(gpu, data)) {
                var state = StateDict.capture(initial); state.applyTo(model);
                try (var trainer = trainer(model)) {
                    var result = trainer.fit(loader, 1); assertEquals(0, result.progress().steps()); assertEquals(0, result.training().weight());
                    assertEquals(state.trainingState(), model.trainingState());
                    state.tensors().forEach((name, value) -> { try (var actual = model.namedParameters().get(name).value()) { compare(value.floats(), actual.toFloatArray(), GpuMode.EXACT); assertFalse(actual.hasGradient()); } });
                }
            }
        }
    }
}

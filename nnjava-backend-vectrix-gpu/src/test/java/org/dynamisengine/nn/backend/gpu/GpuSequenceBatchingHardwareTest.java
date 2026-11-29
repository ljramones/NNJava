package org.dynamisengine.nn.backend.gpu;

import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.nn.data.*;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.training.*;
import org.dynamisengine.nn.transformer.ActivationCheckpointing;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.*;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
class GpuSequenceBatchingHardwareTest {
    @TempDir Path temporary;

    private static GpuDevice device() throws Exception {
        var provider = (GpuProvider) Class.forName(System.getProperty("nn.gpu.backend").equals("METAL")
                ? "org.dynamisengine.gpu.metal.MetalProvider" : "org.dynamisengine.gpu.vulkan.VulkanProvider").getConstructor().newInstance();
        assertFalse(provider.adapters().isEmpty()); return provider.adapters().getFirst().open();
    }

    private static CausalLanguageModel.Definition definition() {
        return CausalLanguageModel.builder().name("gpu-sequence-batching").vocabularySize(16).modelWidth(8).blockCount(2).contextLength(16)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions()).feedForward(f -> f.hiddenWidth(12).swiGlu())
                .embeddingDropout(.1f).residualDropout(.1f).tieInputOutputEmbeddings(true).seed(42).define();
    }

    private static SupervisedTokenDataset data(TokenPacking packing) {
        var builder = SupervisedTokenDataset.builder().sequenceLength(8).vocabularySize(16).packing(packing);
        int index = 0;
        for (int length : new int[]{2, 8, 3, 7, 4, 6, 5, 5, 3}) {
            int[] tokens = new int[length + 1]; boolean[] mask = new boolean[tokens.length];
            for (int i = 0; i < tokens.length; i++) tokens[i] = 1 + (index + i) % 14;
            tokens[tokens.length - 1] = 0; Arrays.fill(mask, Math.max(1, tokens.length - 2), mask.length, true);
            builder.example(tokens, mask); index++;
        }
        return builder.build();
    }

    private static DataLoader loader(ExecutionContext context, Dataset data) {
        return DataLoader.builder(context, data).batchSize(3).tokenBudget(16).lengthBucketSize(5).shuffle(true).seed(123).build();
    }

    private static Trainer trainer(CausalLanguageModel model) {
        return Trainer.builder().model(model).fields("tokens", "labels").accumulationSteps(2)
                .forward("variable-sequences:v1", batch -> {
                    try (var tokens = batch.get("tokens"); var allowed = batch.get("allowed"); var positions = batch.get("positions")) {
                        return model.forward(tokens, allowed, positions);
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
    void variableShapesMatchCpuWeightsGradientsMomentsAndEvaluationWithRecomputation() throws Exception {
        for (var mode : GpuMode.values()) for (int policy : new int[]{0, 2}) for (var packing : new TokenPacking[]{TokenPacking.NONE, TokenPacking.PRESERVE_CONTEXT}) {
            var backend = new GpuBackend(device(), mode);
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend); var data = data(packing)) {
                try (var source = definition().build(cpu); var target = definition().build(gpu, ParameterInitialization.ZEROS);
                     var first = loader(cpu, data); var second = loader(gpu, data)) {
                    if (policy > 0) { source.activationCheckpointing(ActivationCheckpointing.segmentsOf(policy)); target.activationCheckpointing(ActivationCheckpointing.segmentsOf(policy)); }
                    StateDict.capture(source).applyTo(target);
                    try (var a = trainer(source); var b = trainer(target)) {
                        for (int step = 0; step < 3; step++) {
                            var expected = a.fit(first, null, 2, 2); var actual = b.fit(second, null, 2, 2);
                            compare(new float[]{(float) expected.training().loss()}, new float[]{(float) actual.training().loss()}, mode);
                            assertEquals(expected.progress(), actual.progress()); assertEquals(first.state(), second.state());
                            assertEquals(source.trainingState(), target.trainingState());
                            source.namedParameters().forEach((name, parameter) -> {
                                try (var x = parameter.value(); var y = target.namedParameters().get(name).value(); var dx = x.gradient(); var dy = y.gradient()) {
                                    compare(x.toFloatArray(), y.toFloatArray(), mode); compare(dx.toFloatArray(), dy.toFloatArray(), mode);
                                }
                            });
                            Path cpuFile = temporary.resolve("cpu.nnj"), gpuFile = temporary.resolve("gpu.nnj");
                            a.save(cpuFile, first); b.save(gpuFile, second);
                            var before = Checkpoint.read(cpuFile).optimizer(); var after = Checkpoint.read(gpuFile).optimizer(); assertEquals(before.counters(), after.counters());
                            before.tensors().forEach((name, value) -> compare(value.floats(), after.tensors().get(name).floats(), mode));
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
    void midEpochVariablePlanResumesByteForByteOnBothModesAndPolicies() throws Exception {
        for (var mode : GpuMode.values()) for (int policy : new int[]{0, 2}) {
            var backend = new GpuBackend(device(), mode);
            Path partial = temporary.resolve(mode + "-" + policy + "-partial.nnj");
            Path a = temporary.resolve(mode + "-" + policy + "-a.nnj"), b = temporary.resolve(mode + "-" + policy + "-b.nnj");
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend); var data = data(TokenPacking.NONE)) {
                try (var initial = definition().build(cpu); var source = definition().build(gpu, ParameterInitialization.ZEROS);
                     var copy = definition().build(gpu, ParameterInitialization.ZEROS); var first = loader(gpu, data); var second = loader(gpu, data)) {
                    StateDict.capture(initial).applyTo(source);
                    if (policy > 0) { source.activationCheckpointing(ActivationCheckpointing.segmentsOf(policy)); copy.activationCheckpointing(ActivationCheckpointing.segmentsOf(policy)); }
                    try (var original = trainer(source); var restored = trainer(copy)) {
                        original.fit(first, null, 2, 2); assertTrue(first.state().cursor() > 0 && first.state().cursor() < first.state().size());
                        original.save(partial, first); original.fit(first, 2); original.save(a, first);
                        restored.restore(partial, second); restored.fit(second, 2); restored.save(b, second);
                        assertEquals(-1, Files.mismatch(a, b)); assertEquals(original.progress(), restored.progress()); assertEquals(first.state(), second.state());
                    }
                }
                gpu.synchronize(); assertEquals(0, gpu.liveAllocations()); assertEquals(0, backend.liveBufferHandles());
            }
        }
    }
}

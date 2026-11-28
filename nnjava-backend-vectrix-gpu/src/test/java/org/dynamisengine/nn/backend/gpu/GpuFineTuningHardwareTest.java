package org.dynamisengine.nn.backend.gpu;

import java.nio.file.Files;
import java.nio.file.Path;

import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.nn.data.*;
import org.dynamisengine.nn.io.*;
import org.dynamisengine.nn.nn.*;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.training.*;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
class GpuFineTuningHardwareTest {
    @TempDir
    Path temporary;

    private static GpuDevice device() throws Exception {
        var provider = (GpuProvider) Class.forName(System.getProperty("nn.gpu.backend").equals("METAL")
                ? "org.dynamisengine.gpu.metal.MetalProvider" : "org.dynamisengine.gpu.vulkan.VulkanProvider").getConstructor().newInstance();
        assertFalse(provider.adapters().isEmpty());
        return provider.adapters().getFirst().open();
    }

    private static CausalLanguageModel.Definition definition() {
        return CausalLanguageModel.builder().name("gpu-fine-tuning").vocabularySize(10).modelWidth(8).blockCount(1).contextLength(8)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions()).feedForward(f -> f.hiddenWidth(12).swiGlu())
                .tieInputOutputEmbeddings(false).seed(42).define();
    }

    private static SupervisedTokenDataset data() {
        return SupervisedTokenDataset.builder().sequenceLength(4).vocabularySize(10)
                .example(new int[]{1, 2}, new int[]{3, 4, 9}).example(new int[]{4, 5}, new int[]{6, 7, 9}).example(new int[]{2}, new int[]{3, 9}).build();
    }

    private static Lora adapt(CausalLanguageModel model, ParameterInitialization initialization) {
        return Lora.builder(model).targets("output").targetSuffixes("attention.query", "attention.value").rank(2).alpha(4).dropout(.1f)
                .seed(123).initialization(initialization).apply();
    }

    private static Trainer trainer(CausalLanguageModel model) {
        return Trainer.builder().model(model).fields("tokens", "labels").accumulationSteps(2)
                .forward("sft-packed:v1", batch -> {
                    try (var t = batch.get("tokens"); var m = batch.get("allowed"); var p = batch.get("positions")) {
                        return model.forward(t, m, p);
                    }
                })
                .optimizer(Optimizers.adamW().learningRate(.01f).epsilon(1e-4f).weightDecay(.01f).define()).clipGlobalNorm(1).build();
    }

    private static void compare(float[] expected, float[] actual, GpuMode mode) {
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            if (mode == GpuMode.EXACT) {
                assertEquals(Float.floatToIntBits(expected[i]), Float.floatToIntBits(actual[i]), "bits " + i);
            } else {
                assertEquals(expected[i], actual[i], 3e-4f * Math.max(1, Math.abs(expected[i])), "element " + i);
            }
        }
    }

    private static void empty(ExecutionContext context, GpuBackend backend) {
        context.synchronize();
        assertEquals(0, context.liveAllocations());
        assertEquals(0, backend.liveBufferHandles());
    }

    private void trainAgainstCpu(boolean lora) throws Exception {
        for (var mode : GpuMode.values()) {
            var backend = new GpuBackend(device(), mode);
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend); var data = data()) {
                try (var source = definition().build(cpu); var target = definition().build(gpu, ParameterInitialization.ZEROS);
                     var first = DataLoader.builder(cpu, data).batchSize(1).shuffle(true).seed(123).build(); var second = DataLoader.builder(gpu, data).batchSize(1).shuffle(true).seed(123).build()) {
                    source.training(false);
                    target.training(false);
                    var base = StateDict.capture(source);
                    if (lora) {
                        int before = gpu.liveAllocations();
                        assertThrows(UnsupportedOperationException.class, () -> adapt(target, ParameterInitialization.DEFAULT));
                        assertEquals(before, gpu.liveAllocations());
                        adapt(source, ParameterInitialization.DEFAULT);
                        adapt(target, ParameterInitialization.ZEROS);
                    } else {
                        Parameters.trainOnly(source, "output.weight");
                        Parameters.trainOnly(target, "output.weight");
                    }
                    StateDict.capture(source).applyTo(target);
                    try (var a = trainer(source); var b = trainer(target)) {
                        for (int step = 0; step < 3; step++) {
                            var expected = a.fit(first, null, 1, 2);
                            var actual = b.fit(second, null, 1, 2);
                            compare(new float[]{(float) expected.training().loss()}, new float[]{(float) actual.training().loss()}, mode);
                            assertEquals(expected.progress(), actual.progress());
                            assertEquals(source.trainingState(), target.trainingState());
                            source.namedParameters().forEach((name, parameter) -> {
                                try (var x = parameter.value(); var y = target.namedParameters().get(name).value()) {
                                    compare(x.toFloatArray(), y.toFloatArray(), mode);
                                    if (parameter.isTrainable()) {
                                        try (var dx = x.gradient(); var dy = y.gradient()) {
                                            compare(dx.toFloatArray(), dy.toFloatArray(), mode);
                                        }
                                    } else {
                                        assertFalse(x.hasGradient());
                                        assertFalse(y.hasGradient());
                                    }
                                }
                            });
                        }
                        var fileA = temporary.resolve(mode + "-" + lora + "-cpu.nnj");
                        var fileB = temporary.resolve(mode + "-" + lora + "-gpu.nnj");
                        a.save(fileA, first);
                        b.save(fileB, second);
                        var expected = Checkpoint.read(fileA).optimizer();
                        var actual = Checkpoint.read(fileB).optimizer();
                        assertEquals(expected.counters(), actual.counters());
                        expected.tensors().forEach((name, value) -> compare(value.floats(), actual.tensors().get(name).floats(), mode));
                        if (lora) {
                            assertTrue(actual.tensors().keySet().stream().allMatch(name -> name.contains(".lora.")));
                        }
                        base.tensors().forEach((name, value) -> {
                            if (!target.namedParameters().get(name).isTrainable()) {
                                try (var x = target.namedParameters().get(name).value()) {
                                    assertArrayEquals(value.floats(), x.toFloatArray());
                                }
                            }
                        });
                    }
                }
                empty(gpu, backend);
            }
        }
    }

    @Test
    void responseOnlySelectedParameterSftMatchesCpuAndPreservesTheFrozenBase() throws Exception {
        trainAgainstCpu(false);
    }

    @Test
    void loraFactorsGradientsMomentsAndDropoutMatchCpuWithoutBaseGradients() throws Exception {
        trainAgainstCpu(true);
    }

    @Test
    void adapterFilesLoadOnGpuAndMergeUnmergePreservesTheBase() throws Exception {
        for (var mode : GpuMode.values()) {
            var backend = new GpuBackend(device(), mode);
            Path file = temporary.resolve(mode + "-adapter.nnj");
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend); var data = data()) {
                try (var seed = definition().build(cpu); var model = definition().build(gpu, ParameterInitialization.ZEROS); var copy = definition().build(gpu, ParameterInitialization.ZEROS);
                     var loader = DataLoader.builder(gpu, data).batchSize(1).build(); var tokens = gpu.tensor(new int[]{1, 2, 3}, Shape.of(1, 3))) {
                    seed.training(false);
                    var base = StateDict.capture(seed);
                    var cpuPlan = adapt(seed, ParameterInitialization.DEFAULT);
                    var plan = adapt(model, ParameterInitialization.ZEROS);
                    StateDict.capture(seed).applyTo(model);
                    base.applyTo(copy);
                    try (var trainer = trainer(model)) {
                        trainer.fit(loader, 4);
                    }
                    LoraAdapters.save(file, plan);
                    LoraAdapters.read(file).attachTo(copy);
                    copy.training(false);
                    try (var expected = model.forward(tokens); var actual = copy.forward(tokens)) {
                        compare(expected.toFloatArray(), actual.toFloatArray(), mode);
                    }
                    try (var expected = model.forward(tokens)) {
                        plan.merge();
                        try (var merged = model.forward(tokens)) {
                            assertArrayEquals(expected.toFloatArray(), merged.toFloatArray(), 3e-5f);
                        }
                        plan.unmerge();
                        try (var restored = model.forward(tokens)) {
                            compare(expected.toFloatArray(), restored.toFloatArray(), mode);
                        }
                    }
                    base.tensors().forEach((name, value) -> {
                        try (var tensor = plan.baseParameters().get(name).value()) {
                            assertArrayEquals(value.floats(), tensor.toFloatArray());
                        }
                    });
                }
                empty(gpu, backend);
            }
        }
    }

    @Test
    void fullGpuFineTuningCheckpointsResumeAdaptersOptimizerAndMaskedMetricsExactly() throws Exception {
        for (var mode : GpuMode.values()) {
            var backend = new GpuBackend(device(), mode);
            Path partial = temporary.resolve(mode + "-partial.nnj"), a = temporary.resolve(mode + "-a.nnj"), b = temporary.resolve(mode + "-b.nnj");
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend); var data = data()) {
                try (var seed = definition().build(cpu); var model = definition().build(gpu, ParameterInitialization.ZEROS); var copy = definition().build(gpu, ParameterInitialization.ZEROS);
                     var first = DataLoader.builder(gpu, data).batchSize(1).shuffle(true).seed(123).build(); var second = DataLoader.builder(gpu, data).batchSize(1).shuffle(true).seed(123).build()) {
                    seed.training(false);
                    adapt(seed, ParameterInitialization.DEFAULT);
                    adapt(model, ParameterInitialization.ZEROS);
                    adapt(copy, ParameterInitialization.ZEROS);
                    StateDict.capture(seed).applyTo(model);
                    try (var trainer = trainer(model); var restored = trainer(copy)) {
                        trainer.fit(first, null, 4, 2);
                        trainer.save(partial, first);
                        trainer.fit(first, 4);
                        trainer.save(a, first);
                        restored.restore(partial, second);
                        restored.fit(second, 4);
                        restored.save(b, second);
                        assertEquals(-1, Files.mismatch(a, b));
                        assertEquals(trainer.evaluate(first), restored.evaluate(second));
                    }
                }
                empty(gpu, backend);
            }
        }
    }
}

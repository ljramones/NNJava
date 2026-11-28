package org.dynamisengine.nn.backend.gpu;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.concurrent.atomic.AtomicInteger;

import org.dynamisengine.gpu.api.compute.ComputeException;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.gpu.primitives.Optimizer;
import org.dynamisengine.nn.backend.Operation;
import org.dynamisengine.nn.backend.OptimizerCall;
import org.dynamisengine.nn.data.*;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.nn.Parameter;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;
import org.dynamisengine.nn.training.*;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
class GpuTrainingHardwareTest {
    @TempDir
    Path temporary;

    private static GpuDevice device() throws Exception {
        var provider = (GpuProvider) Class.forName(System.getProperty("nn.gpu.backend").equals("METAL")
                ? "org.dynamisengine.gpu.metal.MetalProvider" : "org.dynamisengine.gpu.vulkan.VulkanProvider").getConstructor().newInstance();
        assertFalse(provider.adapters().isEmpty());
        return provider.adapters().getFirst().open();
    }

    private static void compare(float[] expected, float[] actual, GpuMode mode) {
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            if (mode == GpuMode.EXACT) {
                assertEquals(Float.floatToIntBits(expected[i]), Float.floatToIntBits(actual[i]), "bits " + i);
            } else {
                assertEquals(expected[i], actual[i], 3e-4f * Math.max(1, Math.abs(expected[i])), "value " + i);
            }
        }
    }

    private static void empty(ExecutionContext context, GpuBackend backend) {
        context.synchronize();
        assertEquals(0, context.liveAllocations());
        assertEquals(0, backend.liveBufferHandles());
    }

    private static LossResult loss(ExecutionContext context, int width, Losses.Reduction reduction, boolean ignored) {
        float[] data = new float[10 * width];
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) (Math.sin(i * .17) * 3);
        }
        int[] ids = {0, 1, 2, 3, 4, 5, 6, 0, 1, 2};
        if (ignored) {
            Arrays.fill(ids, -100);
        } else {
            ids[3] = -100;
            ids[9] = -100;
        }
        try (var input = context.tensor(data, Shape.of(2, 5, width), true);
             var allTargets = context.tensor(ids, Shape.of(2, 5)); var tape = context.gradientTape();
             var logits = Ops.slice(input, 1, 1, 5, 2); var targets = Ops.slice(allTargets, 1, 1, 5, 2);
             var result = Losses.crossEntropy(logits, targets, reduction, -100)) {
            float[] values = result.toFloatArray();
            float[] upstream = new float[Math.toIntExact(result.shape().elements())];
            Arrays.fill(upstream, .7f);
            if (reduction == Losses.Reduction.NONE) {
                upstream[1] = Float.NaN;
                upstream[3] = -.4f;
            }
            try (var seed = context.tensor(upstream, result.shape())) {
                tape.backward(result, seed);
            }
            try (var gradient = input.gradient()) {
                return new LossResult(values, gradient.toFloatArray());
            }
        }
    }

    private static boolean kernelError(Throwable error) {
        if (error instanceof ComputeException compute && compute.code() == ComputeException.Code.KERNEL_ERROR) {
            return true;
        }
        return error.getCause() != null && kernelError(error.getCause()) || Arrays.stream(error.getSuppressed()).anyMatch(GpuTrainingHardwareTest::kernelError);
    }

    private static CausalLanguageModel.Definition definition() {
        return CausalLanguageModel.builder().name("gpu-training").vocabularySize(11).modelWidth(8).blockCount(2).contextLength(4)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions()).feedForward(f -> f.hiddenWidth(12).swiGlu())
                .embeddingDropout(.1f).tieInputOutputEmbeddings(true).seed(42).define();
    }

    private static Trainer trainer(CausalLanguageModel model) {
        return Trainer.builder().model(model).fields("tokens", "labels").accumulationSteps(2)
                .forward("packed-causal:v1", batch -> {
                    try (var tokens = batch.get("tokens"); var mask = batch.get("allowed"); var positions = batch.get("positions")) {
                        return model.forward(tokens, mask, positions);
                    }
                }).optimizer(Optimizers.adamW().learningRate(.005f).epsilon(1e-4f).weightDecay(.01f)
                        .schedule(LearningRateSchedule.warmupCosine(2, 20, .1f)).define()).clipGlobalNorm(.5).build();
    }

    private static TokenCorpus corpus() {
        return TokenCorpus.of(List.of(new int[]{1, 2, 3}, new int[]{4, 5, 6, 7, 8, 9, 10, 1, 2}, new int[]{2, 3, 4, 5, 6, 7, 8}));
    }

    @Test
    void lossesAndArbitraryUpstreamGradientsMatchCpuAcrossViewsReductionsAndIgnoredRows() throws Exception {
        for (var mode : GpuMode.values()) {
            var backend = new GpuBackend(device(), mode);
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend)) {
                for (int width : new int[]{7, 1025})
                    for (var reduction : Losses.Reduction.values())
                        for (boolean ignored : new boolean[]{false, true}) {
                            var expected = loss(cpu, width, reduction, ignored);
                            var actual = loss(gpu, width, reduction, ignored);
                            compare(expected.loss, actual.loss, mode);
                            compare(expected.gradient, actual.gradient, mode);
                            empty(gpu, backend);
                        }
                assertTrue(backend.accuracyContracts().containsKey(Operation.CROSS_ENTROPY_BACKWARD));
            }
        }
    }

    @Test
    void emptyLossesAreZeroAndUnsupportedWidthsFailBeforeDispatch() throws Exception {
        for (var mode : GpuMode.values()) {
            var backend = new GpuBackend(device(), mode);
            try (var gpu = ExecutionContext.create(backend)) {
                try (var logits = gpu.tensor(new float[0], Shape.of(0, 3), true); var targets = gpu.tensor(new int[0], Shape.of(0));
                     var tape = gpu.gradientTape(); var loss = Losses.crossEntropy(logits, targets)) {
                    assertEquals(0, loss.item());
                    tape.backward(loss);
                    try (var gradient = logits.gradient()) {
                        assertEquals(0, gradient.shape().elements());
                    }
                }
                empty(gpu, backend);
                try (var logits = gpu.tensor(new float[0], Shape.of(0, 262145)); var targets = gpu.tensor(new int[0], Shape.of(0))) {
                    gpu.synchronize();
                    int before = gpu.liveAllocations();
                    assertThrows(UnsupportedOperationException.class, () -> Losses.crossEntropy(logits, targets));
                    assertEquals(before, gpu.liveAllocations());
                }
                empty(gpu, backend);
            }
        }
    }

    @Test
    void invalidTargetsIncludingNonignoredMinusOneFailThroughCompletion() throws Exception {
        for (var mode : GpuMode.values())
            for (int invalid : new int[]{-1, -101, 3}) {
                var backend = new GpuBackend(device(), mode);
                var context = ExecutionContext.create(backend);
                try {
                    try (var input = context.tensor(new float[]{1, 2, 3}, Shape.of(1, 3)); var target = context.tensor(new int[]{invalid}, Shape.of(1))) {
                        context.synchronize();
                        var failure = assertThrows(RuntimeException.class, () -> {
                            try (var loss = Losses.crossEntropy(input, target)) {
                                context.synchronize();
                            }
                        });
                        assertTrue(kernelError(failure));
                    }
                } finally {
                    assertThrows(RuntimeException.class, context::close);
                    assertEquals(0, backend.liveBufferHandles());
                }
            }
    }

    @Test
    void offsetAndStridedOptimizerUpdatesMatchTheirIndependentUpstreamReferences() throws Exception {
        for (var mode : GpuMode.values())
            for (var kind : OptimizerCall.Kind.values())
                for (boolean nesterov : new boolean[]{false, true}) {
                    if (kind == OptimizerCall.Kind.ADAMW && nesterov) {
                        continue;
                    }
                    var backend = new GpuBackend(device(), mode);
                    try (var gpu = ExecutionContext.create(backend); var cpu = ExecutionContext.cpu()) {
                        try (var p = gpu.tensor(new float[]{99, 1, -2, .25f, 99}, Shape.of(5)); var m = gpu.tensor(new float[]{99, 0, 0, 0, 99}, Shape.of(5));
                             var v = gpu.tensor(new float[]{99, 0, 0, 0, 99}, Shape.of(5)); var g = gpu.tensor(new float[]{99, .1f, 99, -.3f, 99, 1.1f, 99}, Shape.of(7));
                             var pv = Ops.slice(p, 0, 1, 4); var mv = Ops.slice(m, 0, 1, 4); var vv = Ops.slice(v, 0, 1, 4); var gv = Ops.slice(g, 0, 1, 6, 2);
                             var cp = cpu.tensor(new float[]{1, -2, .25f}, Shape.of(3)); var cm = cpu.zeros(org.dynamisengine.nn.tensor.DType.FP32, Shape.of(3));
                             var cv = cpu.zeros(org.dynamisengine.nn.tensor.DType.FP32, Shape.of(3)); var cg = cpu.tensor(new float[]{.1f, -.3f, 1.1f}, Shape.of(3))) {
                            float[] expected = {1, -2, .25f}, first = new float[3], second = new float[3], gradients = {.1f, -.3f, 1.1f};
                            for (long step : new long[]{1, 2, 1048577}) {
                                var settings = new OptimizerCall.Settings(kind, .01f, .03f, .7f, .95f, 1e-6f, nesterov, step);
                                gpu.update(settings, pv, gv, kind == OptimizerCall.Kind.ADAMW ? List.of(mv, vv) : List.of(mv));
                                cpu.update(settings, cp, cg, kind == OptimizerCall.Kind.ADAMW ? List.of(cm, cv) : List.of(cm));
                                if (mode == GpuMode.EXACT) {
                                    compare(cp.toFloatArray(), pv.toFloatArray(), mode);
                                    compare(cm.toFloatArray(), mv.toFloatArray(), mode);
                                    if (kind == OptimizerCall.Kind.ADAMW) {
                                        compare(cv.toFloatArray(), vv.toFloatArray(), mode);
                                    }
                                } else {
                                    if (kind == OptimizerCall.Kind.ADAMW) {
                                        Optimizer.adamWReference(expected, gradients, first, second, 1, new Optimizer.AdamW(.01f, .7f, .95f, 1e-6f, .03f), step);
                                    } else {
                                        Optimizer.sgdReference(expected, gradients, first, 1, new Optimizer.Sgd(.01f, .7f, .03f, nesterov));
                                    }
                                    assertArrayEquals(expected, pv.toFloatArray());
                                    assertArrayEquals(first, mv.toFloatArray());
                                    if (kind == OptimizerCall.Kind.ADAMW) {
                                        assertArrayEquals(second, vv.toFloatArray());
                                    }
                                }
                                assertEquals(99, p.toFloatArray()[0]);
                                assertEquals(99, p.toFloatArray()[4]);
                                assertArrayEquals(gradients, gv.toFloatArray());
                            }
                            assertTrue(backend.optimizerAccuracyContracts().containsKey(kind));
                        }
                        empty(gpu, backend);
                    }
                }
    }

    @Test
    void publicOptimizersRejectNonfiniteGradientsBeforeAnyParameterOrStateUpdate() throws Exception {
        for (var mode : GpuMode.values())
            for (var kind : OptimizerCall.Kind.values()) {
                var backend = new GpuBackend(device(), mode);
                try (var context = ExecutionContext.create(backend)) {
                    try (var value = context.tensor(new float[]{1, 2, 3}, Shape.of(3), true); var parameter = new Parameter("weight", value)) {
                        OptimizerFactory factory = kind == OptimizerCall.Kind.ADAMW ? Optimizers.adamW().define() : Optimizers.sgd().define();
                        try (var optimizer = factory.build(Map.of("weight", parameter))) {
                            try (var tape = context.gradientTape(); var bad = Ops.scale(value, Float.NaN); var loss = Ops.sum(bad)) {
                                tape.backward(loss);
                            }
                            assertThrows(ArithmeticException.class, optimizer::step);
                            assertEquals(0, optimizer.steps());
                            assertArrayEquals(new float[]{1, 2, 3}, value.toFloatArray());
                            optimizer.state().tensors().values().forEach(slot -> assertArrayEquals(new float[3], slot.floats()));
                        }
                    }
                    empty(context, backend);
                }
            }
    }

    @Test
    void lossScratchAllocationFailuresAbortWithoutLeakingBufferHandles() throws Exception {
        for (var mode : GpuMode.values())
            for (int failure : new int[]{1, 4, 8}) {
                var nativeDevice = device();
                var count = new AtomicInteger();
                var failAt = new AtomicInteger(Integer.MAX_VALUE);
                var wrapped = (GpuDevice) Proxy.newProxyInstance(getClass().getClassLoader(), new Class<?>[]{GpuDevice.class}, (proxy, method, args) -> {
                    if (method.getName().equals("allocate") && args[0] instanceof org.dynamisengine.gpu.api.compute.BufferDescriptor descriptor
                            && descriptor.label().equals("nnjava") && count.incrementAndGet() == failAt.get()) {
                        throw new IllegalStateException("Injected loss scratch failure");
                    }
                    try {
                        return method.invoke(nativeDevice, args);
                    } catch (InvocationTargetException error) {
                        throw error.getCause();
                    }
                });
                var backend = new GpuBackend(wrapped, mode);
                var context = ExecutionContext.create(backend);
                try {
                    try (var input = context.tensor(new float[]{1, 2, 3, 4, 5, 6}, Shape.of(2, 3)); var target = context.tensor(new int[]{1, -100}, Shape.of(2))) {
                        // Skip the public result allocation; inject into the backend's recording scratch.
                        context.synchronize();
                        int before = backend.liveBufferHandles();
                        failAt.set(count.get() + failure + 1);
                        assertThrows(IllegalStateException.class, () -> Losses.crossEntropy(input, target));
                        assertEquals(before, backend.liveBufferHandles());
                    }
                } finally {
                    assertThrows(RuntimeException.class, context::close);
                    assertEquals(0, backend.liveBufferHandles());
                }
            }
    }

    @Test
    void completePackedTransformerTrainerStepsMatchCpuLossGradientsAndAllParameters() throws Exception {
        for (var mode : GpuMode.values()) {
            var backend = new GpuBackend(device(), mode);
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend); var corpus = corpus();
                 var data = PackedTokenDataset.builder(corpus).sequenceLength(4).vocabularySize(11).build()) {
                try (var original = definition().build(cpu); var model = definition().build(gpu, ParameterInitialization.ZEROS);
                     var a = DataLoader.builder(cpu, data).batchSize(1).shuffle(true).seed(123).build(); var b = DataLoader.builder(gpu, data).batchSize(1).shuffle(true).seed(123).build()) {
                    original.training(false);
                    StateDict.capture(original).applyTo(model);
                    try (var ca = trainer(original); var ga = trainer(model)) {
                        for (int step = 0; step < 3; step++) {
                            var expected = ca.fit(a, null, 1, 2);
                            var actual = ga.fit(b, null, 1, 2);
                            assertEquals(expected.progress(), actual.progress());
                            compare(new float[]{(float) expected.training().loss()}, new float[]{(float) actual.training().loss()}, mode);
                            original.namedParameters().forEach((name, parameter) -> {
                                try (var x = parameter.value(); var y = model.namedParameters().get(name).value(); var dx = x.gradient(); var dy = y.gradient()) {
                                    compare(dx.toFloatArray(), dy.toFloatArray(), mode);
                                    compare(x.toFloatArray(), y.toFloatArray(), mode);
                                }
                            });
                        }
                        assertEquals(3, ga.progress().steps());
                        compare(new float[]{(float) ca.evaluate(a).loss()}, new float[]{(float) ga.evaluate(b).loss()}, mode);
                        assertTrue(backend.optimizerTiers().containsKey(OptimizerCall.Kind.ADAMW));
                    }
                }
                empty(gpu, backend);
            }
        }
    }

    @Test
    void gpuTrainerResumeReproducesWeightsMomentsMetricsDropoutAndLoaderBytes() throws Exception {
        for (var mode : GpuMode.values()) {
            Path checkpoint = temporary.resolve(mode + "-partial.nnj"), a = temporary.resolve(mode + "-a.nnj"), b = temporary.resolve(mode + "-b.nnj");
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(new GpuBackend(device(), mode)); var corpus = corpus();
                 var data = PackedTokenDataset.builder(corpus).sequenceLength(4).vocabularySize(11).build();
                 var seed = definition().build(cpu); var model = definition().build(gpu, ParameterInitialization.ZEROS); var resumed = definition().build(gpu, ParameterInitialization.ZEROS);
                 var first = DataLoader.builder(gpu, data).batchSize(1).shuffle(true).seed(123).build(); var second = DataLoader.builder(gpu, data).batchSize(1).shuffle(true).seed(123).build();
                 var trainer = trainer(model); var restored = trainer(resumed)) {
                seed.training(false);
                StateDict.capture(seed).applyTo(model);
                StateDict.capture(seed).applyTo(resumed);
                trainer.fit(first, null, 2, 2);
                trainer.save(checkpoint, first);
                trainer.fit(first, 2);
                trainer.save(a, first);
                restored.restore(checkpoint, second);
                restored.fit(second, 2);
                restored.save(b, second);
                assertEquals(-1, Files.mismatch(a, b));
                assertEquals(trainer.progress(), restored.progress());
            }
        }
    }

    private record LossResult(float[] loss, float[] gradient) {
    }
}

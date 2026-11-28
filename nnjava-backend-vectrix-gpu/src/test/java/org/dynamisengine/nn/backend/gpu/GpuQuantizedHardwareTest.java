package org.dynamisengine.nn.backend.gpu;

import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.gpu.primitives.*;
import org.dynamisengine.nn.backend.QuantizedWeightState;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.generation.DeviceGenerationSession;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.dynamisengine.nn.transformer.InferenceOptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
class GpuQuantizedHardwareTest {
    private static GpuDevice device() throws Exception {
        var provider = (GpuProvider) Class.forName(System.getProperty("nn.gpu.backend").equals("METAL")
                ? "org.dynamisengine.gpu.metal.MetalProvider" : "org.dynamisengine.gpu.vulkan.VulkanProvider").getConstructor().newInstance();
        assertFalse(provider.adapters().isEmpty());
        return provider.adapters().getFirst().open();
    }

    private static Path fixture(String profile, String name) throws Exception {
        return Path.of(GpuQuantizedHardwareTest.class.getResource("/pretrained/gguf/" + profile + "/" + name).toURI());
    }

    private static float[] floats(List<?> list) {
        float[] values = new float[list.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = ((Number) list.get(i)).floatValue();
        }
        return values;
    }

    private static void empty(ExecutionContext context, GpuBackend backend) {
        context.synchronize();
        assertEquals(0, context.liveAllocations());
        assertEquals(0, backend.liveBufferHandles());
        assertEquals(0, backend.liveInferenceResources());
    }

    private static void closeEnough(float[] expected, float[] actual, boolean halfCache) {
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], halfCache ? .03 + .003 * Math.abs(expected[i]) : .003 + .0003 * Math.abs(expected[i]), "logit " + i);
        }
    }

    @Test
    void projectionsMatchPublishedSkinnyAndTiledReferencesAndEmbeddingIsExact() throws Exception {
        var matrix = new QuantizedMatrix(QuantizedMatrix.Format.Q4, 32, 7, 64);
        float[] values = new float[7 * 64];
        for (int i = 0; i < values.length; i++) {
            values[i] = (i % 29 - 14) * .125f;
        }
        byte[] packed = matrix.quantize(values), ggml = GgufBlocks.toGgml(matrix, packed);
        var spec = new QuantizedWeightState.Spec(QuantizedWeightState.Format.Q4_0, 7, 64);
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        try (var context = ExecutionContext.create(backend)) {
            try (var source = context.quantizedWeights(spec, MemorySegment.ofArray(ggml)); var weights = source.retain()) {
                source.close();
                assertEquals(matrix.bytes(), weights.residentBytes());
                for (int m : new int[]{1, 4, 17}) {
                    float[] storage = new float[(m + 1) * 128], activations = new float[m * 64];
                    for (int r = 0; r < m; r++)
                        for (int c = 0; c < 64; c++) {
                            activations[r * 64 + c] = (r * 67 + c % 11 - 7) * .0137f;
                            storage[(r + 1) * 128 + c + 3] = activations[r * 64 + c];
                        }
                    var shape = new GemmF16.Shape(m, 7, 64, 64, 64, 7, 1, 0, true, 1, 0, 0, 0);
                    var algorithm = m <= 16 ? QuantizedGemm.Algorithm.SKINNY : QuantizedGemm.Algorithm.TILED;
                    float[] expected = new float[m * 7];
                    QuantizedGemm.reference(algorithm, i -> Float.float16ToFloat(Float.floatToFloat16(activations[(int) i])), matrix,
                            packed, expected, shape, GemmF16.Epilogue.NONE, null, null, null);
                    try (var data = context.tensor(storage, Shape.of(m + 1, 128)); var rows = Ops.slice(data, 0, 1, m + 1);
                         var input = Ops.slice(rows, 1, 3, 67); var actual = weights.project(input)) {
                        assertArrayEquals(expected, actual.toFloatArray());
                        try (var tape = context.gradientTape()) {
                            assertThrows(IllegalStateException.class, () -> weights.project(input));
                        }
                    }
                }
                int[] ids = {6, 1, 6};
                float[] expected = new float[ids.length * 64];
                for (int r = 0; r < ids.length; r++)
                    for (int c = 0; c < 64; c++) {
                        expected[r * 64 + c] = matrix.value(packed, ids[r], c);
                    }
                try (var tokens = context.tensor(ids, Shape.of(1, 3)); var actual = weights.gather(tokens)) {
                    assertEquals(Shape.of(1, 3, 64), actual.shape());
                    assertArrayEquals(expected, actual.toFloatArray());
                }
                assertEquals(2, backend.quantizedAccuracyContracts().size());
                assertThrows(IllegalStateException.class, source::retain);
            }
            empty(context, backend);
        }
    }

    @Test
    void ggufModelsMatchIndependentTorchAcrossFullCachedPagedAndRecordedInference() throws Exception {
        for (String profile : List.of("q4", "mixed", "float")) {
            var reference = JsonDocuments.read(fixture(profile, "reference.json"));
            var rows = (List<?>) reference.get("logits");
            var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
            try (var context = ExecutionContext.create(backend)) {
                try (var model = GgufLlamaCheckpoint.open(fixture(profile, "model.gguf")).load(context, 64);
                     var tokens = context.tensor(new int[]{2, 5, 3, 7, 4, 11}, Shape.of(1, 6)); var full = model.forward(tokens)) {
                    float[] all = full.toFloatArray();
                    for (int row = 0; row < 6; row++) {
                        closeEnough(floats((List<?>) rows.get(row)), Arrays.copyOfRange(all, row * 48, (row + 1) * 48), false);
                    }
                    assertFalse(model.isTraining());
                    assertThrows(IllegalStateException.class, () -> model.training(true));
                    if (profile.equals("q4")) {
                        assertEquals(5, model.namedParameters().size());
                        assertEquals(15, backend.liveInferenceResources());
                        assertTrue(model.hasFrozenWeights());
                        assertThrows(UnsupportedOperationException.class, () -> org.dynamisengine.nn.io.StateDict.capture(model));
                    }
                    for (var options : List.of(InferenceOptions.defaults(), InferenceOptions.pagedFp16(), InferenceOptions.pagedFp16().withRecordedDecode())) {
                        try (var session = model.newSession(1, options); var prefix = Ops.slice(tokens, 1, 0, 3); var initial = session.prefill(prefix)) {
                            for (int row = 3; row < 6; row++) {
                                try (var token = Ops.slice(tokens, 1, row, row + 1); var decoded = session.decode(token)) {
                                    closeEnough(floats((List<?>) rows.get(row)), decoded.toFloatArray(), options.cachePrecision() == InferenceOptions.CachePrecision.FP16_PAGED);
                                }
                            }
                            session.reset();
                            try (var again = session.prefill(prefix)) {
                                assertArrayEquals(initial.toFloatArray(), again.toFloatArray());
                            }
                        }
                    }
                    try (var generation = DeviceGenerationSession.builder().model(model).sampling(s -> s.temperature(0)).maxNewTokens(5).build()) {
                        var generated = generation.generate(new int[]{2, 5, 3});
                        assertArrayEquals(((List<?>) reference.get("generated_ids")).stream().mapToInt(v -> ((Number) v).intValue()).toArray(), generated.tokenIds());
                    }
                }
                empty(context, backend);
            }
        }
    }

    @Test
    void publishedReferenceMatchesAtRealDecoderWidthsAndNonIntegralScales() throws Exception {
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        try (var context = ExecutionContext.create(backend)) {
            for (int width : new int[]{576, 1536}) {
                var matrix = new QuantizedMatrix(QuantizedMatrix.Format.Q4, 32, 19, width);
                float[] values = new float[19 * width];
                for (int i = 0; i < values.length; i++) {
                    values[i] = (float) (Math.sin(i * .43) * .12);
                }
                byte[] packed = matrix.quantize(values);
                try (var weights = context.quantizedWeights(new QuantizedWeightState.Spec(QuantizedWeightState.Format.Q4_0, 19, width),
                        MemorySegment.ofArray(GgufBlocks.toGgml(matrix, packed)))) {
                    for (int m : new int[]{1, 7, 17}) {
                        float[] data = new float[m * width];
                        for (int i = 0; i < data.length; i++) {
                            data[i] = (float) (Math.cos(i * .37) * .7);
                        }
                        var shape = new GemmF16.Shape(m, 19, width, width, width, 19, 1, 0, true, 1, 0, 0, 0);
                        float[] expected = new float[m * 19];
                        QuantizedGemm.reference(m <= 16 ? QuantizedGemm.Algorithm.SKINNY : QuantizedGemm.Algorithm.TILED,
                                i -> Float.float16ToFloat(Float.floatToFloat16(data[(int) i])), matrix, packed, expected, shape, GemmF16.Epilogue.NONE, null, null, null);
                        try (var input = context.tensor(data, Shape.of(m, width)); var output = weights.project(input)) {
                            assertArrayEquals(expected, output.toFloatArray());
                        }
                    }
                }
            }
            empty(context, backend);
        }
    }

    @Test
    void exactModeRejectsQuantizedGgufWithoutAllocatingWeightsAndBadBindingsDoNotAllocateModels() throws Exception {
        var backend = new GpuBackend(device(), GpuMode.EXACT);
        try (var context = ExecutionContext.create(backend)) {
            var checkpoint = GgufLlamaCheckpoint.open(fixture("q4", "model.gguf"));
            assertThrows(UnsupportedOperationException.class, () -> checkpoint.load(context, 8));
            empty(context, backend);
        }
        backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        try (var context = ExecutionContext.create(backend)) {
            var m = new QuantizedMatrix(QuantizedMatrix.Format.Q4, 32, 7, 32);
            try (var weights = context.quantizedWeights(new QuantizedWeightState.Spec(QuantizedWeightState.Format.Q4_0, 7, 32),
                    MemorySegment.ofArray(GgufBlocks.toGgml(m, m.quantize(new float[224]))))) {
                var definition = CausalLanguageModel.builder().vocabularySize(48).modelWidth(32).blockCount(2).define();
                assertThrows(IllegalArgumentException.class, () -> definition.buildInference(context, Map.of("embedding.weight", weights)));
                assertThrows(IllegalArgumentException.class, () -> definition.buildInference(context, Map.of("typo.weight", weights)));
                assertEquals(0, context.liveAllocations());
                assertEquals(1, backend.liveInferenceResources());
            }
            empty(context, backend);
        }
    }

    @Test
    void partialImportFailureReleasesEveryPreviouslyImportedMatrix() throws Exception {
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        var imports = new java.util.concurrent.atomic.AtomicInteger();
        var proxy = (org.dynamisengine.nn.backend.Backend) java.lang.reflect.Proxy.newProxyInstance(
                getClass().getClassLoader(), new Class<?>[]{org.dynamisengine.nn.backend.Backend.class}, (ignored, method, args) -> {
                    if (method.getName().equals("importQuantizedWeights") && imports.incrementAndGet() == 3) {
                        throw new IllegalStateException("injected import failure");
                    }
                    try {
                        return method.invoke(backend, args);
                    } catch (java.lang.reflect.InvocationTargetException error) {
                        throw error.getCause();
                    }
                });
        try (var context = ExecutionContext.create(proxy)) {
            var checkpoint = GgufLlamaCheckpoint.open(fixture("q4", "model.gguf"));
            assertEquals("injected import failure", assertThrows(IllegalStateException.class, () -> checkpoint.load(context, 8)).getMessage());
            assertEquals(3, imports.get());
            empty(context, backend);
        }
    }
}

package org.dynamisengine.nn.backend.gpu;

import java.util.HashSet;
import java.util.concurrent.atomic.AtomicInteger;
import java.lang.reflect.Proxy;
import java.lang.reflect.InvocationTargetException;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.nn.backend.PagedAttentionState;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
class GpuAttentionPrecisionHardwareTest {
    private static GpuDevice device() throws Exception {
        var provider = (GpuProvider) Class.forName(System.getProperty("nn.gpu.backend").equals("METAL")
                ? "org.dynamisengine.gpu.metal.MetalProvider" : "org.dynamisengine.gpu.vulkan.VulkanProvider").getConstructor().newInstance();
        return provider.adapters().getFirst().open();
    }

    @Test void pagedPrefillPreservesFp32ProbabilitiesAfterTheDeclaredHalfInputBoundary() throws Exception {
        for (int width : new int[]{64, 128}) {
            int tokens = 33, heads = 2;
            float[] query = values(heads * tokens * width, .731, 1.2);
            float[] key = values(tokens * width, .193, .7);
            float[] value = values(tokens * width, .113, .8);
            try (var context = ExecutionContext.create(new GpuBackend(device(), GpuMode.THROUGHPUT));
                 var cache = context.pagedAttention(new PagedAttentionState.Config(1, heads, 1, width, tokens, 32));
                 var q = context.tensor(query, Shape.of(1, heads, tokens, width));
                 var k = context.tensor(key, Shape.of(1, 1, tokens, width));
                 var v = context.tensor(value, Shape.of(1, 1, tokens, width))) {
                cache.prepare(tokens);
                try (var output = cache.layer(0).attend(q, k, v, null)) {
                    var actual = output.toFloatArray();
                    cache.commit(tokens);
                    double maximum = 0;
                    for (int head = 0; head < heads; head++) for (int row = 0; row < tokens; row++) {
                        double[] scores = new double[row + 1]; double largest = Double.NEGATIVE_INFINITY;
                        for (int j = 0; j <= row; j++) {
                            double dot = 0;
                            for (int d = 0; d < width; d++) dot += half(query[(head * tokens + row) * width + d]) * (double) half(key[j * width + d]);
                            scores[j] = dot * (float) (1 / Math.sqrt(width)); largest = Math.max(largest, scores[j]);
                        }
                        double denominator = 0;
                        for (int j = 0; j <= row; j++) { scores[j] = Math.exp(scores[j] - largest); denominator += scores[j]; }
                        for (int d = 0; d < width; d++) {
                            double expected = 0;
                            for (int j = 0; j <= row; j++) expected += scores[j] / denominator * half(value[j * width + d]);
                            maximum = Math.max(maximum, Math.abs(expected - actual[(head * tokens + row) * width + d]));
                        }
                    }
                    assertTrue(maximum < 2e-6, "FP32 probability accumulation, width=" + width + ", maximum error=" + maximum);
                }
            }
        }
    }

    @Test void attentionFeatureViewIsScopedAndCannotCloseTheOwnedDevice() throws Exception {
        var closed = new AtomicInteger();
        try (var original = device()) {
            GpuDevice monitored = (GpuDevice) Proxy.newProxyInstance(GpuDevice.class.getClassLoader(), new Class<?>[]{GpuDevice.class}, (p, method, args) -> {
                if (method.getName().equals("close")) { closed.incrementAndGet(); return null; }
                try { return method.invoke(original, args); } catch (InvocationTargetException failure) { throw failure.getCause(); }
            });
            var view = GpuAttentionDevice.fp32Probabilities(monitored);
            var expected = new HashSet<>(original.capabilities().shaderFeatures()); expected.remove(GpuCapabilities.SUBGROUP_MATRIX_F16);
            assertEquals(expected, view.capabilities().shaderFeatures());
            assertEquals(original.capabilities().maxGroupSharedBytes(), view.capabilities().maxGroupSharedBytes());
            assertEquals(original.capabilities().minSubgroupSize(), view.capabilities().minSubgroupSize());
            assertEquals(original.capabilities().maxSubgroupSize(), view.capabilities().maxSubgroupSize());
            assertEquals(original.capabilities().dataTypes(), view.capabilities().dataTypes());
            assertSame(original.adapter(), view.adapter());
            assertEquals(original.memoryStats(), view.memoryStats());
            if (view != monitored) { view.close(); assertEquals(0, closed.get()); }
            assertTrue(original.capabilities().shaderFeatures().containsAll(view.capabilities().shaderFeatures()));
        }
    }

    private static float half(float x) { return Float.float16ToFloat(Float.floatToFloat16(x)); }
    private static float[] values(int size, double frequency, double scale) {
        float[] result = new float[size];
        for (int i = 0; i < size; i++) result[i] = (float) (Math.sin(i * frequency) * scale + .2 * Math.cos(i * .023));
        return result;
    }
}

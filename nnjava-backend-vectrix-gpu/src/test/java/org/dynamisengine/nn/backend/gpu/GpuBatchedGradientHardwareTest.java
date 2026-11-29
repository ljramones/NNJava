package org.dynamisengine.nn.backend.gpu;

import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.nn.backend.Backend;
import org.dynamisengine.nn.nn.Parameter;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.training.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
class GpuBatchedGradientHardwareTest {
    private static GpuDevice device() throws Exception {
        var provider = (GpuProvider) Class.forName(System.getProperty("nn.gpu.backend").equals("METAL")
                ? "org.dynamisengine.gpu.metal.MetalProvider" : "org.dynamisengine.gpu.vulkan.VulkanProvider").getConstructor().newInstance();
        assertFalse(provider.adapters().isEmpty());
        return provider.adapters().getFirst().open();
    }

    private static Parameter parameter(ExecutionContext context, String name, float... gradient) {
        try (var leaf = context.full(Shape.of(gradient.length), 1, true);
             var coefficients = context.tensor(gradient, leaf.shape()); var tape = context.gradientTape();
             var product = Ops.multiply(leaf, coefficients); var loss = Ops.sum(product)) {
            tape.backward(loss);
            return new Parameter(name, leaf);
        }
    }

    private static void gradient(Parameter parameter, float... values) {
        try (var leaf = parameter.value(); var gradient = leaf.gradient(); var source = leaf.context().tensor(values, gradient.shape())) {
            leaf.context().assign(gradient, source);
        }
    }

    private static void sameState(OptimizerState expected, OptimizerState actual) {
        assertEquals(expected.configuration(), actual.configuration());
        assertEquals(expected.counters(), actual.counters());
        assertEquals(expected.tensors().keySet(), actual.tensors().keySet());
        expected.tensors().forEach((key, value) -> assertArrayEquals(value.floats(), actual.tensors().get(key).floats()));
    }

    @Test
    void compactReadbacksPreserveClippingAndReleaseNativeHandles() throws Exception {
        for (var mode : GpuMode.values()) {
            var backend = new GpuBackend(device(), mode);
            var downloads = new AtomicInteger();
            var wrapped = (Backend) Proxy.newProxyInstance(Backend.class.getClassLoader(), new Class<?>[]{Backend.class}, (proxy, method, args) -> {
                if (method.getName().equals("download")) downloads.incrementAndGet();
                try { return method.invoke(backend, args); }
                catch (InvocationTargetException error) { throw error.getCause(); }
            });
            try (var context = ExecutionContext.create(wrapped)) {
                try (var a = parameter(context, "a", 3, 4); var b = parameter(context, "b", 0, 12);
                     var leaf = a.value(); var alias = new Parameter("alias", leaf);
                     var optimizer = Optimizers.adamW().learningRate(.01f).define().build(Map.of("a", a, "b", b))) {
                    context.synchronize(); int before = backend.liveBufferHandles(); downloads.set(0);
                    assertEquals(13, Gradients.clipGlobalNorm(List.of(a, b, alias), 1));
                    optimizer.step();
                    assertEquals(3, downloads.get());
                    assertEquals(before, backend.liveBufferHandles());
                    try (var x = a.value(); var dx = x.gradient(); var y = b.value(); var dy = y.gradient()) {
                        assertArrayEquals(new float[]{3 * (1f / 13), 4 * (1f / 13)}, dx.toFloatArray());
                        assertArrayEquals(new float[]{0, 12 * (1f / 13)}, dy.toFloatArray());
                    }
                }
                context.synchronize(); assertEquals(0, context.liveAllocations()); assertEquals(0, backend.liveBufferHandles());
            }
        }
    }

    @Test
    void lateInvalidGradientAfterClippingCannotChangeWeightsMomentsOrCounters() throws Exception {
        for (var mode : GpuMode.values()) {
            for (var factory : List.of(Optimizers.adamW().learningRate(.01f).define(), Optimizers.sgd().learningRate(.01f).momentum(.9f).define())) {
                var backend = new GpuBackend(device(), mode);
                try (var context = ExecutionContext.create(backend)) {
                    try (var a = parameter(context, "a", 3, 4); var b = parameter(context, "b", 7, 8)) {
                        Map<String, Parameter> ordered = new LinkedHashMap<>(); ordered.put("a", a); ordered.put("b", b);
                        try (var optimizer = factory.build(ordered)) {
                            optimizer.step(); var before = optimizer.state();
                            float[] weightsA, weightsB;
                            try (var x = a.value(); var y = b.value()) { weightsA = x.toFloatArray(); weightsB = y.toFloatArray(); }
                            Gradients.clipGlobalNorm(List.of(a, b), 1);
                            gradient(b, 7, Float.NaN);
                            assertThrows(ArithmeticException.class, () -> Gradients.clipGlobalNorm(List.of(a, b), .01));
                            assertThrows(ArithmeticException.class, optimizer::step);
                            sameState(before, optimizer.state());
                            try (var x = a.value(); var y = b.value()) {
                                assertArrayEquals(weightsA, x.toFloatArray()); assertArrayEquals(weightsB, y.toFloatArray());
                            }
                            gradient(b, .1f, .2f); optimizer.step(); assertEquals(2, optimizer.steps());
                        }
                    }
                    context.synchronize(); assertEquals(0, context.liveAllocations()); assertEquals(0, backend.liveBufferHandles());
                }
            }
        }
    }

    @Test
    void oversizedFiniteNormRetainsDoublePrecisionOverflowRecovery() throws Exception {
        for (var mode : GpuMode.values()) {
            var backend = new GpuBackend(device(), mode);
            try (var context = ExecutionContext.create(backend)) {
                try (var a = parameter(context, "a", 3e38f, 3e38f); var b = parameter(context, "b", 3, 4)) {
                    double expected = Math.hypot(Math.hypot(0, 3e38f), 3e38f);
                    expected = Math.hypot(expected, 5);
                    float factor = (float) (1 / expected);
                    float[] providerScaled;
                    // Metal flushes this subnormal factor; preserve the existing provider scale policy.
                    try (var x = a.value(); var dx = x.gradient(); var scaled = Ops.scale(dx, factor)) {
                        providerScaled = scaled.toFloatArray();
                    }
                    assertEquals(expected, Gradients.clipGlobalNorm(List.of(a, b), 1));
                    try (var x = a.value(); var dx = x.gradient()) {
                        assertArrayEquals(providerScaled, dx.toFloatArray());
                    }
                }
                context.synchronize(); assertEquals(0, context.liveAllocations()); assertEquals(0, backend.liveBufferHandles());
            }
        }
    }
}

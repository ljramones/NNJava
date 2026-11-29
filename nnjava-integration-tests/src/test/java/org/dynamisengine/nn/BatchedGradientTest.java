package org.dynamisengine.nn;

import org.dynamisengine.nn.backend.Backend;
import org.dynamisengine.nn.backend.Buffer;
import org.dynamisengine.nn.nn.Parameter;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.training.Gradients;
import org.dynamisengine.nn.training.OptimizerState;
import org.dynamisengine.nn.training.Optimizers;
import org.junit.jupiter.api.Test;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class BatchedGradientTest {
    private static Parameter parameter(ExecutionContext context, String name, float... gradient) {
        try (var leaf = context.full(Shape.of(gradient.length), 1, true);
             var coefficients = context.tensor(gradient, leaf.shape());
             var tape = context.gradientTape(); var product = Ops.multiply(leaf, coefficients); var loss = Ops.sum(product)) {
            tape.backward(loss);
            return new Parameter(name, leaf);
        }
    }

    private static Map<String, Parameter> parameters(Parameter... values) {
        Map<String, Parameter> result = new LinkedHashMap<>();
        for (var value : values) result.put(value.name(), value);
        return result;
    }

    private static float[] gradient(Parameter parameter) {
        try (var value = parameter.value(); var gradient = value.gradient()) {
            return gradient.toFloatArray();
        }
    }

    private static void replaceGradient(Parameter parameter, float... values) {
        try (var value = parameter.value(); var gradient = value.gradient(); var source = value.context().tensor(values, gradient.shape())) {
            value.context().assign(gradient, source);
        }
    }

    private static void sameState(OptimizerState before, OptimizerState after) {
        assertEquals(before.kind(), after.kind());
        assertEquals(before.configuration(), after.configuration());
        assertEquals(before.counters(), after.counters());
        assertEquals(before.tensors().keySet(), after.tensors().keySet());
        before.tensors().forEach((key, tensor) -> assertArrayEquals(tensor.floats(), after.tensors().get(key).floats(), key));
    }

    @Test
    void clippingAndOptimizerUseThreeReadbacksFor120UniqueGradients() {
        var probe = new Probe();
        try (var context = ExecutionContext.create(probe.backend())) {
            var parameters = new LinkedHashMap<String, Parameter>();
            try {
                for (int i = 0; i < 120; i++) parameters.put("p" + i, parameter(context, "p" + i, i + .25f, -i - .5f));
                try (var optimizer = Optimizers.adamW().learningRate(.01f).define().build(parameters)) {
                    context.synchronize();
                    int before = context.liveAllocations();
                    probe.downloads = 0;
                    double norm = Gradients.clipGlobalNorm(parameters.values(), 1);
                    assertTrue(norm > 1);
                    assertEquals(2, probe.downloads);
                    optimizer.step();
                    assertEquals(3, probe.downloads);
                    assertEquals(1, optimizer.steps());
                    assertEquals(before, context.liveAllocations());
                }
            } finally {
                parameters.values().forEach(Parameter::close);
            }
            context.synchronize();
            assertEquals(0, context.liveAllocations());
        }
    }

    @Test
    void orderedNormAndClippingBitsMatchScalarOracleWithAliasesFrozenAndMissingLeaves() {
        try (var context = ExecutionContext.create(new DeferredBackend());
             var a = parameter(context, "a", 3, -4, Float.MIN_VALUE);
             var b = parameter(context, "b", .125f, -123.25f);
             var empty = parameter(context, "empty");
             var frozen = parameter(context, "frozen", 99);
             var missing = parameter(context, "missing", 77);
             var leaf = a.value(); var alias = new Parameter("alias", leaf)) {
            frozen.trainable(false);
            missing.clearGradient();
            double expected = 0;
            for (var parameter : List.of(a, b, empty)) {
                try (var value = parameter.value(); var gradient = value.gradient(); var norm = Ops.norm(gradient)) {
                    expected = Math.hypot(expected, norm.item());
                }
            }
            float[] originalA = gradient(a), originalB = gradient(b);
            assertEquals(Double.doubleToLongBits(expected), Double.doubleToLongBits(
                    Gradients.clipGlobalNorm(List.of(a, frozen, b, alias, missing, empty), 1)));
            float factor = (float) (1 / expected);
            for (int i = 0; i < originalA.length; i++) originalA[i] *= factor;
            for (int i = 0; i < originalB.length; i++) originalB[i] *= factor;
            assertArrayEquals(originalA, gradient(a));
            assertArrayEquals(originalB, gradient(b));
            assertEquals(0, gradient(empty).length);
            assertFalse(frozen.isTrainable());
        }
    }

    @Test
    void groupingDifferentContextsDoesNotChangeHypotOrder() {
        var first = new Probe();
        var second = new Probe();
        try (var a = ExecutionContext.create(first.backend()); var b = ExecutionContext.create(second.backend());
             var x = parameter(a, "x", 1e8f); var y = parameter(b, "y", 1, 7); var z = parameter(a, "z", 2, 11)) {
            double expected = 0;
            for (var p : List.of(x, y, z)) {
                try (var leaf = p.value(); var gradient = leaf.gradient(); var norm = Ops.norm(gradient)) {
                    expected = Math.hypot(expected, norm.item());
                }
            }
            first.downloads = second.downloads = 0;
            assertEquals(Double.doubleToLongBits(expected), Double.doubleToLongBits(Gradients.clipGlobalNorm(List.of(x, y, z), 1e20)));
            assertEquals(2, first.downloads);
            assertEquals(2, second.downloads);
            assertArrayEquals(new float[]{1e8f}, gradient(x));
        }
    }

    @Test
    void finiteOverflowRecoveryStillClipsUsingDoubleHypot() {
        var probe = new Probe();
        try (var context = ExecutionContext.create(probe.backend()); var huge = parameter(context, "huge", 3e38f, 3e38f);
             var small = parameter(context, "small", 3, 4)) {
            context.synchronize();
            probe.downloads = 0;
            double expected = Math.hypot(Math.hypot(0, 3e38f), 3e38f);
            expected = Math.hypot(expected, 5);
            assertEquals(expected, Gradients.clipGlobalNorm(List.of(huge, small), 1));
            assertEquals(3, probe.downloads, "one exceptional full-gradient read after the two compact reads");
            float factor = (float) (1 / expected);
            assertArrayEquals(new float[]{3e38f * factor, 3e38f * factor}, gradient(huge));
            assertArrayEquals(new float[]{3 * factor, 4 * factor}, gradient(small));
        }
    }

    @Test
    void lateNonfiniteGradientCannotPartiallyClipAndOptimizerRevalidatesAfterClipping() {
        for (float invalid : new float[]{Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY}) {
            for (var factory : List.of(Optimizers.adamW().learningRate(.01f).define(), Optimizers.sgd().learningRate(.01f).momentum(.9f).define())) {
                try (var context = ExecutionContext.create(new DeferredBackend());
                     var a = parameter(context, "a", 3, 4); var b = parameter(context, "b", 7, 8);
                     var optimizer = factory.build(parameters(a, b))) {
                    optimizer.step();
                    var before = optimizer.state();
                    float[] valueA, valueB;
                    try (var x = a.value(); var y = b.value()) {
                        valueA = x.toFloatArray();
                        valueB = y.toFloatArray();
                    }
                    Gradients.clipGlobalNorm(List.of(a, b), 1);
                    float[] gradientA = gradient(a);
                    replaceGradient(b, 7, invalid);
                    assertThrows(ArithmeticException.class, () -> Gradients.clipGlobalNorm(List.of(a, b), .01));
                    assertArrayEquals(gradientA, gradient(a));
                    assertThrows(ArithmeticException.class, optimizer::step);
                    sameState(before, optimizer.state());
                    try (var x = a.value(); var y = b.value()) {
                        assertArrayEquals(valueA, x.toFloatArray());
                        assertArrayEquals(valueB, y.toFloatArray());
                    }
                    replaceGradient(b, .1f, .2f);
                    optimizer.step();
                    assertEquals(2, optimizer.steps(), "a rejected validation must not be cached");
                }
            }
        }
    }

    @Test
    void invalidGradientInLastBatchCannotPartiallyUpdateEarlierBatches() {
        for (var factory : List.of(Optimizers.adamW().learningRate(.01f).define(), Optimizers.sgd().learningRate(.01f).momentum(.9f).define())) {
            var probe = new Probe();
            try (var context = ExecutionContext.create(probe.backend())) {
                Map<String, Parameter> parameters = new LinkedHashMap<>();
                try {
                    for (int i = 0; i < 257; i++) parameters.put("p" + i, parameter(context, "p" + i, 1));
                    try (var optimizer = factory.build(parameters)) {
                        optimizer.step();
                        var before = optimizer.state();
                        Map<String, float[]> weights = new LinkedHashMap<>();
                        parameters.forEach((name, p) -> {
                            try (var value = p.value()) {
                                weights.put(name, value.toFloatArray());
                            }
                        });
                        replaceGradient(parameters.get("p256"), Float.NaN);
                        context.synchronize();
                        probe.downloads = 0;
                        assertThrows(ArithmeticException.class, optimizer::step);
                        assertEquals(2, probe.downloads);
                        sameState(before, optimizer.state());
                        parameters.forEach((name, p) -> {
                            try (var value = p.value()) {
                                assertArrayEquals(weights.get(name), value.toFloatArray());
                            }
                        });
                    }
                } finally {
                    parameters.values().forEach(Parameter::close);
                }
                context.synchronize();
                assertEquals(0, context.liveAllocations());
            }
        }
    }

    @Test
    void emptyCollectionsAndMissingGradientsNeedNoReadbacks() {
        var probe = new Probe();
        try (var context = ExecutionContext.create(probe.backend()); var p = parameter(context, "p", 1);
             var optimizer = Optimizers.adamW().define().build(Map.of("p", p))) {
            p.clearGradient();
            context.synchronize();
            probe.downloads = 0;
            Gradients.requireFinite(List.of());
            assertEquals(0, Gradients.clipGlobalNorm(List.of(), 1));
            assertEquals(0, Gradients.clipGlobalNorm(List.of(p), 1));
            optimizer.step();
            assertEquals(0, probe.downloads);
            assertEquals(1, optimizer.steps());
        }
    }

    @Test
    void borrowedCollectionsAreChunkedWithoutClosingInputs() {
        var probe = new Probe();
        try (var context = ExecutionContext.create(probe.backend()); var value = context.tensor(new float[]{1, 2}, Shape.of(2))) {
            context.synchronize();
            int before = context.liveAllocations();
            probe.downloads = 0;
            Gradients.requireFinite(Collections.nCopies(257, value));
            assertEquals(2, probe.downloads);
            assertEquals(before, context.liveAllocations());
            assertArrayEquals(new float[]{1, 2}, value.toFloatArray());
        }
    }

    @Test
    void finiteMaskBatchesAlsoBoundQueuedInputElements() {
        var probe = new Probe();
        try (var context = ExecutionContext.create(probe.backend()); var value = context.full(Shape.of(1_100_000), 1)) {
            context.synchronize();
            probe.downloads = 0;
            Gradients.requireFinite(List.of(value, value));
            assertEquals(2, probe.downloads);
            assertEquals(1, context.liveAllocations());
        }
    }

    @Test
    void allocationFailuresReleasePartialFlagsAndNormsWithoutChangingGradients() {
        for (int failure = 1; failure <= 8; failure++) {
            var probe = new Probe();
            try (var context = ExecutionContext.create(probe.backend()); var a = parameter(context, "a", 3, 4); var b = parameter(context, "b", 7, 8)) {
                context.synchronize();
                int before = context.liveAllocations();
                probe.failAllocation = probe.allocations + failure;
                assertThrows(IllegalStateException.class, () -> Gradients.clipGlobalNorm(List.of(a, b), 1));
                probe.failAllocation = -1;
                context.synchronize();
                assertEquals(before, context.liveAllocations(), "failure " + failure);
                assertArrayEquals(new float[]{3, 4}, gradient(a));
                assertArrayEquals(new float[]{7, 8}, gradient(b));
            }
        }
    }

    @Test
    void asynchronousReductionFailureDrainsRetainedInputsAndResults() {
        var backend = new DeferredBackend();
        var context = ExecutionContext.create(backend);
        try (var a = parameter(context, "a", 3, 4); var b = parameter(context, "b", 7, 8)) {
            context.synchronize();
            backend.failNextKernel = true;
            assertThrows(IllegalStateException.class, () -> Gradients.clipGlobalNorm(List.of(a, b), 1));
        }
        assertEquals(0, context.liveAllocations());
        assertTrue(backend.allocations.stream().allMatch(Buffer::isClosed));
        assertThrows(IllegalStateException.class, context::close);
        context.close();
    }

    private static final class Probe {
        final DeferredBackend delegate = new DeferredBackend();
        int downloads;
        int allocations;
        int failAllocation = -1;

        Backend backend() {
            return (Backend) Proxy.newProxyInstance(Backend.class.getClassLoader(), new Class<?>[]{Backend.class}, (proxy, method, args) -> {
                if (method.getName().equals("download")) downloads++;
                if (method.getName().equals("allocate") && ++allocations == failAllocation) {
                    throw new IllegalStateException("Injected reduction allocation failure");
                }
                try {
                    return method.invoke(delegate, args);
                } catch (InvocationTargetException error) {
                    throw error.getCause();
                }
            });
        }
    }
}

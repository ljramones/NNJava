package org.dynamisengine.nn.backend.gpu;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicInteger;

import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Storage reindexing must preserve bits without expanding one scalar into thousands of blits.
 */
@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
class GpuLayoutCopyHardwareTest {
    private static GpuDevice device() throws Exception {
        var provider = (GpuProvider) Class.forName(System.getProperty("nn.gpu.backend").equals("METAL")
                ? "org.dynamisengine.gpu.metal.MetalProvider" : "org.dynamisengine.gpu.vulkan.VulkanProvider").getConstructor().newInstance();
        assertFalse(provider.adapters().isEmpty());
        return provider.adapters().getFirst().open();
    }

    private static Counts copy(GpuDevice device, GpuBackend backend, Tensor source, Tensor output) {
        source.context().synchronize();
        TensorAccess.beforeWrite(output);
        var copies = new AtomicInteger();
        var dispatches = new AtomicInteger();
        try (var encoder = device.encoder()) {
            var counted = (GpuCommandEncoder) Proxy.newProxyInstance(GpuCommandEncoder.class.getClassLoader(), new Class<?>[]{GpuCommandEncoder.class}, (proxy, method, args) -> {
                if (method.getName().equals("copy")) {
                    copies.incrementAndGet();
                }
                if (method.getName().equals("dispatch")) {
                    dispatches.incrementAndGet();
                }
                try {
                    return method.invoke(encoder, args);
                } catch (InvocationTargetException error) {
                    throw error.getCause();
                }
            });
            backend.copy(counted, TensorAccess.kernel(source), TensorAccess.kernel(output));
            new GpuCompletion(device.queue().submit(encoder), () -> {
            }).await();
        }
        return new Counts(copies.get(), dispatches.get());
    }

    private static void empty(ExecutionContext context, GpuBackend backend) {
        context.synchronize();
        assertEquals(0, context.liveAllocations());
        assertEquals(0, backend.liveBufferHandles());
    }

    @Test
    void scalarAttentionBroadcastUsesOneExactDispatchInBothModes() throws Exception {
        for (var mode : GpuMode.values()) {
            var device = device();
            var backend = new GpuBackend(device, mode);
            try (var context = ExecutionContext.create(backend)) {
                Shape shape = Shape.of(1, 3, 64, 64);
                try (var scalar = context.full(Shape.of(), Float.NEGATIVE_INFINITY); var broadcast = Ops.broadcastTo(scalar, shape);
                     var output = context.empty(DType.FP32, shape)) {
                    var counts = copy(device, backend, broadcast, output);
                    assertEquals(1, counts.dispatches());
                    assertEquals(0, counts.copies());
                    float[] expected = new float[(int) shape.elements()];
                    Arrays.fill(expected, Float.NEGATIVE_INFINITY);
                    assertArrayEquals(expected, output.toFloatArray());
                }
                empty(context, backend);
            }
        }
    }

    @Test
    void offsetPermutationsPreserveFloatPayloadsIntBitsAndBooleanValues() throws Exception {
        int[] patterns = {0, 0x80000000, 1, 0x80000001, 0x7fc01234, 0xffc04567, 0x7f800000, 0xff800000, 0x3f800000, 0x01000001};
        Shape shape = Shape.of(2, 3, 4, 6);
        int n = (int) shape.elements();
        float[] floats = new float[n];
        int[] integers = new int[n];
        boolean[] booleans = new boolean[n];
        for (int i = 0; i < n; i++) {
            floats[i] = Float.intBitsToFloat(patterns[i % patterns.length]);
            integers[i] = patterns[i % patterns.length];
            booleans[i] = i % 3 == 0;
        }
        for (var mode : GpuMode.values()) {
            var device = device();
            var backend = new GpuBackend(device, mode);
            try (var context = ExecutionContext.create(backend)) {
                for (var dtype : new DType[]{DType.FP32, DType.INT32, DType.BOOL}) {
                    try (var storage = switch (dtype) {
                        case FP32 -> context.tensor(floats, shape);
                        case INT32 -> context.tensor(integers, shape);
                        case BOOL -> context.tensor(booleans, shape);
                        default -> throw new AssertionError();
                    }; var offset = Ops.slice(storage, 3, 1, 5); var input = Ops.permute(offset, 0, 2, 1, 3);
                         var output = context.empty(dtype, input.shape())) {
                        var counts = copy(device, backend, input, output);
                        assertEquals(1, counts.dispatches());
                        assertEquals(0, counts.copies());
                        if (dtype == DType.FP32) {
                            float[] values = output.toFloatArray();
                            for (int i = 0; i < values.length; i++) {
                                assertEquals(Float.floatToRawIntBits(floats[(int) input.layout().index(i)]), Float.floatToRawIntBits(values[i]));
                            }
                        } else if (dtype == DType.INT32) {
                            int[] values = output.toIntArray();
                            for (int i = 0; i < values.length; i++) {
                                assertEquals(integers[(int) input.layout().index(i)], values[i]);
                            }
                        } else {
                            boolean[] values = output.toBooleanArray();
                            for (int i = 0; i < values.length; i++) {
                                assertEquals(booleans[(int) input.layout().index(i)], values[i]);
                            }
                        }
                    }
                }
                empty(context, backend);
            }
        }
    }

    @Test
    void higherRankViewsRetainTheExistingCopyFallback() throws Exception {
        for (var mode : GpuMode.values()) {
            var device = device();
            var backend = new GpuBackend(device, mode);
            try (var context = ExecutionContext.create(backend)) {
                int[] data = new int[32];
                Arrays.setAll(data, i -> i * 16777217);
                try (var source = context.tensor(data, Shape.of(2, 2, 2, 2, 2)); var permuted = Ops.permute(source, 4, 3, 2, 1, 0);
                     var output = context.empty(DType.INT32, permuted.shape())) {
                    var counts = copy(device, backend, permuted, output);
                    assertEquals(0, counts.dispatches());
                    assertTrue(counts.copies() > 0);
                    int[] result = output.toIntArray();
                    for (int i = 0; i < result.length; i++) {
                        assertEquals(data[(int) permuted.layout().index(i)], result[i]);
                    }
                }
                empty(context, backend);
            }
        }
    }

    private record Counts(int copies, int dispatches) {
    }
}

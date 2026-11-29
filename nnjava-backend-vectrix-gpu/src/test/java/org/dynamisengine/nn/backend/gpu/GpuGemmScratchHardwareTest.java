package org.dynamisengine.nn.backend.gpu;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
class GpuGemmScratchHardwareTest {
    private static GpuDevice device() throws Exception {
        var provider = (GpuProvider) Class.forName(System.getProperty("nn.gpu.backend").equals("METAL")
                ? "org.dynamisengine.gpu.metal.MetalProvider" : "org.dynamisengine.gpu.vulkan.VulkanProvider").getConstructor().newInstance();
        assertFalse(provider.adapters().isEmpty());
        return provider.adapters().getFirst().open();
    }

    private static final class Probe {
        int allocations, submissions, failAllocation = -1, timeoutCount;
        boolean failSubmission, delayNext;

        GpuDevice wrap(GpuDevice actual) {
            return (GpuDevice) Proxy.newProxyInstance(GpuDevice.class.getClassLoader(), new Class<?>[]{GpuDevice.class}, (proxy, method, args) -> {
                if (method.getName().equals("allocate") && ((BufferDescriptor) args[0]).label().equals("nnjava") && ++allocations == failAllocation) {
                    throw new IllegalStateException("Injected matrix workspace allocation failure");
                }
                Object result;
                try { result = method.invoke(actual, args); }
                catch (InvocationTargetException error) { throw error.getCause(); }
                if (method.getName().equals("queue")) {
                    return queue((GpuQueue) result);
                }
                return result;
            });
        }

        private GpuQueue queue(GpuQueue actual) {
            return (GpuQueue) Proxy.newProxyInstance(GpuQueue.class.getClassLoader(), new Class<?>[]{GpuQueue.class}, (proxy, method, args) -> {
                boolean submit = method.getName().equals("submit");
                if (submit && failSubmission) throw new IllegalStateException("Injected matrix submission failure");
                Object result;
                try { result = method.invoke(actual, args); }
                catch (InvocationTargetException error) { throw error.getCause(); }
                if (submit) {
                    submissions++;
                    if (delayNext) { delayNext = false; return delayed((GpuSubmission) result); }
                }
                return result;
            });
        }

        private GpuSubmission delayed(GpuSubmission actual) {
            boolean[] awaited = {false};
            return (GpuSubmission) Proxy.newProxyInstance(GpuSubmission.class.getClassLoader(), new Class<?>[]{GpuSubmission.class}, (proxy, method, args) -> {
                if (method.getName().equals("status") && !awaited[0]) return GpuSubmission.Status.PENDING;
                if (method.getName().equals("await") && !awaited[0]) { awaited[0] = true; timeoutCount++; return false; }
                try { return method.invoke(actual, args); }
                catch (InvocationTargetException error) { throw error.getCause(); }
            });
        }
    }

    private static float[] values(int length, int seed) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = ((i * 17 + seed) % 97 - 48) * .015625f;
        return values;
    }

    private static void compare(Tensor expected, Tensor actual, GpuMode mode) {
        assertEquals(expected.shape(), actual.shape());
        float[] a = expected.toFloatArray(), b = actual.toFloatArray();
        for (int i = 0; i < a.length; i++) {
            if (mode == GpuMode.EXACT) assertEquals(Float.floatToIntBits(a[i]), Float.floatToIntBits(b[i]), "bits " + i);
            else assertEquals(a[i], b[i], 3e-4f * Math.max(1, Math.abs(a[i])), "value " + i);
        }
    }

    private static void empty(ExecutionContext context, GpuBackend backend) {
        context.synchronize(); assertEquals(0, context.liveAllocations()); assertEquals(0, backend.liveBufferHandles());
    }

    @Test
    void distinctHeadsUseOnlyThreeWorkspaceBuffersAndLaterCallsSeeNewInputs() throws Exception {
        for (var mode : GpuMode.values()) {
            var probe = new Probe(); var backend = new GpuBackend(probe.wrap(device()), mode);
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend)) {
                try (var ca = cpu.tensor(values(9 * 3 * 5, 1), Shape.of(9, 3, 5)); var cb = cpu.tensor(values(9 * 5 * 4, 2), Shape.of(9, 5, 4));
                     var a = gpu.tensor(ca.toFloatArray(), ca.shape()); var b = gpu.tensor(cb.toFloatArray(), cb.shape())) {
                    for (int iteration = 0; iteration < 2; iteration++) {
                        if (iteration == 1) {
                            try (var cnext = Ops.scale(ca, -2); var next = gpu.tensor(cnext.toFloatArray(), ca.shape())) {
                                cpu.assign(ca, cnext); gpu.assign(a, next);
                            }
                        }
                        gpu.synchronize(); int before = backend.liveBufferHandles(); probe.allocations = 0;
                        try (var expected = Ops.matmul(ca, cb); var result = Ops.matmul(a, b)) {
                            assertEquals(mode == GpuMode.THROUGHPUT ? 4 : 1, probe.allocations, "one output plus at most three private buffers");
                            compare(expected, result, mode);
                            assertEquals(before + 1, backend.liveBufferHandles());
                        }
                    }
                }
                empty(gpu, backend);
            }
        }
    }

    @Test
    void tiledDecoderHeadShapesPreserveEveryDistinctSlice() throws Exception {
        for (var mode : GpuMode.values()) {
            var backend = new GpuBackend(device(), mode);
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend)) {
                for (int rows : new int[]{17, 32}) {
                    try (var ca = cpu.tensor(values(9 * rows * 64, 11), Shape.of(9, rows, 64));
                         var cb = cpu.tensor(values(9 * 64 * rows, 29), Shape.of(9, 64, rows));
                         var a = gpu.tensor(ca.toFloatArray(), ca.shape()); var b = gpu.tensor(cb.toFloatArray(), cb.shape());
                         var expected = Ops.matmul(ca, cb); var actual = Ops.matmul(a, b)) { compare(expected, actual, mode); }
                }
                empty(gpu, backend);
            }
        }
    }

    @Test
    void broadcastTransposeAndNonzeroInputOffsetsMatchCpu() throws Exception {
        for (var mode : GpuMode.values()) {
            var backend = new GpuBackend(device(), mode);
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend)) {
                try (var ca = cpu.tensor(values(2 * 5 * 3, 5), Shape.of(2, 1, 5, 3)); var cb = cpu.tensor(values(10 * 4 * 5, 9), Shape.of(1, 10, 4, 5));
                     var a = gpu.tensor(ca.toFloatArray(), ca.shape()); var b = gpu.tensor(cb.toFloatArray(), cb.shape());
                     var cl = Ops.permute(ca, 0, 1, 3, 2); var gl = Ops.permute(a, 0, 1, 3, 2);
                     var cs = Ops.slice(cb, 1, 1, 10); var gs = Ops.slice(b, 1, 1, 10);
                     var cr = Ops.permute(cs, 0, 1, 3, 2); var gr = Ops.permute(gs, 0, 1, 3, 2);
                     var expected = Ops.matmul(cl, cr); var actual = Ops.matmul(gl, gr)) {
                    assertEquals(Shape.of(2, 9, 3, 4), actual.shape()); compare(expected, actual, mode);
                }
                empty(gpu, backend);
            }
        }
    }

    @Test
    void packingIrregularRowsAndColumnsRemainsIndependentOfWorkspaceRoles() throws Exception {
        for (var mode : GpuMode.values()) {
            var backend = new GpuBackend(device(), mode);
            try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend)) {
                try (var ca = cpu.tensor(values(6 * 9 * 10, 3), Shape.of(6, 9, 10)); var cb = cpu.tensor(values(9 * 5 * 4, 7), Shape.of(9, 5, 4));
                     var a = gpu.tensor(ca.toFloatArray(), ca.shape()); var b = gpu.tensor(cb.toFloatArray(), cb.shape());
                     var cx = Ops.slice(ca, 0, 0, 6, 2); var gx = Ops.slice(a, 0, 0, 6, 2);
                     var cy = Ops.slice(cx, 2, 0, 10, 2); var gy = Ops.slice(gx, 2, 0, 10, 2);
                     var cl = Ops.permute(cy, 1, 0, 2); var gl = Ops.permute(gy, 1, 0, 2);
                     var expected = Ops.matmul(cl, cb); var actual = Ops.matmul(gl, b)) { compare(expected, actual, mode); }
                empty(gpu, backend);
            }
        }
    }

    @Test
    void emptyBatchesAndZeroInnerDimensionsDoNotAllocateWorkspace() throws Exception {
        for (var mode : GpuMode.values()) {
            var probe = new Probe(); var backend = new GpuBackend(probe.wrap(device()), mode);
            try (var context = ExecutionContext.create(backend)) {
                for (var shapes : new Shape[][]{{Shape.of(0, 3, 5), Shape.of(0, 5, 4)}, {Shape.of(9, 3, 0), Shape.of(9, 0, 4)}}) {
                    try (var a = context.full(shapes[0], 1); var b = context.full(shapes[1], 1)) {
                        context.synchronize(); probe.allocations = 0;
                        try (var result = Ops.matmul(a, b)) {
                            assertEquals(1, probe.allocations); assertArrayEquals(new float[(int) result.shape().elements()], result.toFloatArray());
                        }
                    }
                }
                empty(context, backend);
            }
        }
    }

    @Test
    void allocationAndSubmissionFailuresAbortRecordingAndReleasePrivateBuffers() throws Exception {
        for (int failure = 1; failure <= 4; failure++) {
            var probe = new Probe(); var backend = new GpuBackend(probe.wrap(device()), GpuMode.THROUGHPUT);
            var context = ExecutionContext.create(backend);
            try {
                try (var a = context.tensor(values(9 * 3 * 5, 1), Shape.of(9, 3, 5)); var b = context.tensor(values(9 * 5 * 4, 2), Shape.of(9, 5, 4))) {
                    context.synchronize(); int before = backend.liveBufferHandles(), submissions = probe.submissions;
                    if (failure <= 3) probe.failAllocation = probe.allocations + 1 + failure;
                    else probe.failSubmission = true;
                    assertThrows(IllegalStateException.class, () -> Ops.matmul(a, b));
                    assertEquals(before, backend.liveBufferHandles()); assertEquals(before, context.liveAllocations());
                    assertEquals(submissions, probe.submissions, "no matrix work was accepted");
                }
                assertEquals(0, context.liveAllocations()); assertEquals(0, backend.liveBufferHandles());
            } finally {
                assertThrows(IllegalStateException.class, context::close); context.close();
            }
        }
    }

    @Test
    void pendingCompletionRetainsOperandsAfterCallerHandlesClose() throws Exception {
        var probe = new Probe(); var backend = new GpuBackend(probe.wrap(device()), GpuMode.THROUGHPUT);
        try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend)) {
            try (var ca = cpu.tensor(values(9 * 3 * 5, 1), Shape.of(9, 3, 5)); var cb = cpu.tensor(values(9 * 5 * 4, 2), Shape.of(9, 5, 4));
                 var expected = Ops.matmul(ca, cb)) {
                Tensor a = gpu.tensor(ca.toFloatArray(), ca.shape()), b = gpu.tensor(cb.toFloatArray(), cb.shape());
                gpu.synchronize(); probe.delayNext = true;
                try (var result = Ops.matmul(a, b)) {
                    a.close(); b.close();
                    assertEquals(3, gpu.liveAllocations(), "submission still owns both operands");
                    compare(expected, result, GpuMode.THROUGHPUT);
                    assertEquals(1, probe.timeoutCount); assertEquals(1, gpu.liveAllocations());
                } finally { a.close(); b.close(); }
            }
            empty(gpu, backend);
        }
    }

    @Test
    void capturedWorkspaceCanReplayAfterInputMutationAndAbortWithoutLeaks() throws Exception {
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        try (var cpu = ExecutionContext.cpu(); var gpu = ExecutionContext.create(backend)) {
            try (var ca = cpu.tensor(values(9 * 3 * 5, 1), Shape.of(9, 3, 5)); var cb = cpu.tensor(values(9 * 5 * 4, 2), Shape.of(9, 5, 4));
                 var a = gpu.tensor(ca.toFloatArray(), ca.shape()); var b = gpu.tensor(cb.toFloatArray(), cb.shape())) {
                try (var recorded = gpu.record(() -> Ops.matmul(a, b))) {
                    for (int iteration = 0; iteration < 2; iteration++) {
                        if (iteration == 1) {
                            try (var cnext = Ops.scale(cb, -2); var next = gpu.tensor(cnext.toFloatArray(), cb.shape())) {
                                cpu.assign(cb, cnext); gpu.assign(b, next);
                            }
                        }
                        recorded.run(iteration);
                        try (var expected = Ops.matmul(ca, cb); var actual = recorded.output()) { compare(expected, actual, GpuMode.THROUGHPUT); }
                    }
                }
                gpu.synchronize(); int before = backend.liveBufferHandles();
                try (var capture = backend.beginCommandCapture(); var ignored = Ops.matmul(a, b)) {
                    // An unfinished capture aborts; its command-owned workspace must be released.
                }
                assertEquals(before, backend.liveBufferHandles());
            }
            empty(gpu, backend);
        }
    }
}

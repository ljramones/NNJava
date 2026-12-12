package org.dynamisengine.nn.bench;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.util.IdentityHashMap;
import java.util.Map;
import java.util.TreeMap;
import org.dynamisengine.gpu.api.compute.GpuAdapter;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.gpu.api.compute.GpuQueue;

/**
 * A GPU device that counts the labels of the dispatches encoded through it, on any DynamisGPU backend: every labelled
 * dispatch ({@code qgemm.skinny}, {@code attention.flash}, {@code attention.decode.v2}, ...), so a run shows which
 * kernels each step selected. Encoders and queues are proxied; objects handed back to the real device are unwrapped.
 * Untimed diagnostics, like {@link BenchmarkDiagnostics} (which is Metal-only and counts attention labels only).
 */
final class DispatchLabelTrace {
    final GpuAdapter adapter;
    final GpuDevice device;
    private final GpuDevice raw;
    private final IdentityHashMap<Object, Object> targets = new IdentityHashMap<>();
    private final Map<String, Long> counts = new TreeMap<>();

    /** Opens the first adapter of {@code backend} (METAL or VULKAN), as NNJava's provider keys select it. */
    DispatchLabelTrace(String backend) {
        adapter = GpuProvider.installed().stream().filter(p -> p.backend().name().equals(backend)).flatMap(p -> p.adapters().stream())
                .findFirst().orElseThrow(() -> new IllegalStateException("no " + backend + " adapter installed"));
        raw = adapter.open();
        device = (GpuDevice) wrap(raw, GpuDevice.class);
    }

    /** NNJava's device key for this adapter (GpuProviders.key). */
    String key() {
        return adapter.backend().name() + ":" + adapter.id();
    }

    /** The label counts since the last snapshot, and resets them. */
    synchronized Map<String, Long> snapshot() {
        var out = new TreeMap<>(counts);
        counts.clear();
        return out;
    }

    private Object wrap(Object target, Class<?> type) {
        Object proxy = Proxy.newProxyInstance(type.getClassLoader(), new Class<?>[] {type}, (self, method, arguments) -> {
            if (type == GpuCommandEncoder.class && method.getName().equals("dispatch") && arguments != null && arguments.length == 5
                    && arguments[4] instanceof String label) {
                synchronized (this) {
                    counts.merge(label, 1L, Long::sum);
                }
            }
            Object result = invoke(target, method, unwrap(arguments));
            if (result == target) return self;
            if (result instanceof GpuCommandEncoder encoder && !(Proxy.isProxyClass(result.getClass()))) return wrap(encoder, GpuCommandEncoder.class);
            if (result instanceof GpuQueue queue && !(Proxy.isProxyClass(result.getClass()))) return wrap(queue, GpuQueue.class);
            if (method.getName().equals("close") && type == GpuCommandEncoder.class) {
                synchronized (targets) {
                    targets.remove(self);
                }
            }
            return result;
        });
        synchronized (targets) {
            targets.put(proxy, target);
        }
        return proxy;
    }

    private Object[] unwrap(Object[] arguments) {
        if (arguments == null) return null;
        Object[] out = arguments.clone();
        synchronized (targets) {
            for (int i = 0; i < out.length; i++) out[i] = targets.getOrDefault(out[i], out[i]);
        }
        return out;
    }

    private static Object invoke(Object target, Method method, Object[] arguments) throws Throwable {
        try {
            return method.invoke(target, arguments);
        } catch (InvocationTargetException error) {
            throw error.getCause();
        }
    }
}

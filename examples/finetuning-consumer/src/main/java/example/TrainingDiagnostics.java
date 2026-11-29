package example;

import java.lang.reflect.*;
import java.util.*;

import org.dynamisengine.nn.backend.*;

/**
 * Installed only in untimed workers; samples payload/native memory at public backend boundaries.
 */
final class TrainingDiagnostics {
    private final List<Buffer> buffers = new ArrayList<>();
    private final Map<String, Long> counts = new TreeMap<>(), nativePeak = new TreeMap<>();
    private final Map<Object, Object> encoders = new IdentityHashMap<>();
    private Object rawDevice;
    private Class<?> deviceType;
    private String boundary = "outside";
    private boolean active;
    private long baseline, peak;

    Backend open(String provider, String device) throws Exception {
        Backend actual;
        if (provider.equals("vectrix")) {
            actual = BackendProviders.open(provider, device);
        } else {
            deviceType = Class.forName("org.dynamisengine.gpu.api.compute.GpuDevice");
            Object factory = Class.forName("org.dynamisengine.gpu.metal.MetalProvider").getConstructor().newInstance();
            var adapters = (List<?>) Class.forName("org.dynamisengine.gpu.api.compute.GpuProvider").getMethod("adapters").invoke(factory);
            rawDevice = Class.forName("org.dynamisengine.gpu.api.compute.GpuAdapter").getMethod("open").invoke(adapters.getFirst());
            Class<?> mode = Class.forName("org.dynamisengine.nn.backend.gpu.GpuMode");
            Object selection = mode.getField(provider.equals("vectrix-gpu-exact") ? "EXACT" : "THROUGHPUT").get(null);
            try {
                actual = (Backend) Class.forName("org.dynamisengine.nn.backend.gpu.GpuBackend").getConstructor(deviceType, mode).newInstance(nativeProxy(deviceType, rawDevice), selection);
            } catch (Exception error) {
                deviceType.getMethod("close").invoke(rawDevice);
                throw error;
            }
        }
        return (Backend) Proxy.newProxyInstance(Backend.class.getClassLoader(), new Class<?>[]{Backend.class}, (proxy, method, args) -> {
            Object result;
            String previous = boundary;
            boundary = method.getName().equals("execute") ? ((KernelCall) args[0]).operation().name() : method.getName();
            try {
                result = method.invoke(actual, args);
            } catch (InvocationTargetException error) {
                throw error.getCause();
            } finally {
                boundary = previous;
            }
            if (method.getName().equals("allocate")) {
                buffers.add((Buffer) result);
            }
            if (active) {
                switch (method.getName()) {
                    case "allocate" -> {
                        add("tensor_allocations", 1);
                        var b = (Buffer) result;
                        add("tensor_allocated_bytes", b.elements() * b.dtype().bytes());
                    }
                    case "execute" -> add("operation_" + ((KernelCall) args[0]).operation(), 1);
                    case "update" -> add("optimizer_updates", 1);
                    case "upload" -> {
                        var b = (Buffer) args[0];
                        add("upload_calls", 1);
                        add("upload_bytes", b.elements() * b.dtype().bytes());
                    }
                    case "download" -> {
                        var t = (KernelTensor) args[0];
                        add("download_calls", 1);
                        add("download_bytes", t.layout().shape().elements() * t.buffer().dtype().bytes());
                    }
                    default -> {
                    }
                }
                sample();
            }
            return result;
        });
    }

    private Object nativeProxy(Class<?> type, Object actual) {
        return Proxy.newProxyInstance(type.getClassLoader(), new Class<?>[]{type}, (proxy, method, args) -> {
            Object[] forwarded = args;
            if (type.getSimpleName().equals("GpuQueue") && method.getName().equals("submit") && args != null && encoders.containsKey(args[0])) {
                forwarded = args.clone();
                forwarded[0] = encoders.get(args[0]);
            }
            Object result;
            try {
                result = method.invoke(actual, forwarded);
            } catch (InvocationTargetException error) {
                throw error.getCause();
            }
            String kind = type.getSimpleName();
            if (active) {
                String metric = "device_" + kind + "_" + method.getName();
                add(metric, 1);
                add(metric + "_from_" + boundary, 1);
                if (kind.equals("GpuDevice") && method.getName().equals("allocate")) {
                    add("device_requested_allocation_bytes", ((Number) args[0].getClass().getMethod("bytes").invoke(args[0])).longValue());
                }
            }
            if (kind.equals("GpuDevice") && method.getName().equals("encoder")) {
                Object wrapped = nativeProxy(Class.forName("org.dynamisengine.gpu.api.compute.GpuCommandEncoder"), result);
                encoders.put(wrapped, result);
                return wrapped;
            }
            if (kind.equals("GpuDevice") && method.getName().equals("queue")) {
                return nativeProxy(Class.forName("org.dynamisengine.gpu.api.compute.GpuQueue"), result);
            }
            if (kind.equals("GpuCommandEncoder") && method.getName().equals("close")) {
                encoders.remove(proxy);
            }
            return result == actual ? proxy : result;
        });
    }

    private void add(String name, long value) {
        counts.merge(name, value, Long::sum);
    }

    private void sample() throws Exception {
        buffers.removeIf(Buffer::isClosed);
        long bytes = buffers.stream().mapToLong(b -> b.elements() * b.dtype().bytes()).sum();
        peak = Math.max(peak, bytes);
        if (rawDevice != null) {
            Object stats = deviceType.getMethod("memoryStats").invoke(rawDevice);
            for (String name : List.of("usedBytes", "reservedBytes", "deviceUsageBytes", "allocations", "blockAllocations")) {
                long value = ((Number) stats.getClass().getMethod(name).invoke(stats)).longValue();
                nativePeak.merge(name, value, Math::max);
            }
        }
    }

    void start() throws Exception {
        peak = 0;
        counts.clear();
        nativePeak.clear();
        sample();
        baseline = peak;
        active = true;
    }

    Map<String, Object> stop() throws Exception {
        sample();
        active = false;
        return Reports.map("baseline_tensor_bytes", baseline, "observed_peak_tensor_bytes", peak, "counts", new TreeMap<>(counts), "observed_native_high_water", new TreeMap<>(nativePeak),
                "scope", "Separate untimed pass; logical tensor payload excludes Java objects, provider padding and backend scratch. Device counters are calls through supplied API interfaces, not physical driver allocations or runtime-internal calls. Native memory sampled at backend API boundaries, not a guaranteed driver-wide peak.");
    }
}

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
    private Object rawDevice;
    private Class<?> deviceType;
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
                actual = (Backend) Class.forName("org.dynamisengine.nn.backend.gpu.GpuBackend").getConstructor(deviceType, mode).newInstance(rawDevice, selection);
            } catch (Exception error) {
                deviceType.getMethod("close").invoke(rawDevice);
                throw error;
            }
        }
        return (Backend) Proxy.newProxyInstance(Backend.class.getClassLoader(), new Class<?>[]{Backend.class}, (proxy, method, args) -> {
            Object result;
            try {
                result = method.invoke(actual, args);
            } catch (InvocationTargetException error) {
                throw error.getCause();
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
                "scope", "Separate untimed pass; logical tensor payload excludes Java objects, provider padding and backend scratch. Native memory sampled at backend API boundaries, not a guaranteed driver-wide peak.");
    }
}

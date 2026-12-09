package org.dynamisengine.nn.bench;

import java.lang.reflect.*;
import java.util.*;

import org.dynamisengine.nn.backend.*;

/**
 * Untimed allocation/transfer diagnostics. Timed workers never install these proxies.
 */
final class BenchmarkDiagnostics {
    private final List<Buffer> live = new ArrayList<>();
    private final Map<String, Long> counters = new TreeMap<>();
    private NativeTrace nativeTrace;
    private boolean active;
    private long peakLiveBytes, peakHeapBytes, baselineLiveBytes;

    static Object invoke(Object target, Method method, Object[] arguments) throws Throwable {
        try {
            return method.invoke(target, arguments);
        } catch (InvocationTargetException error) {
            throw error.getCause();
        }
    }

    Backend open(String provider, String device) throws Exception {
        Backend backend;
        if (provider.equals("vectrix")) {
            backend = BackendProviders.open(provider, device);
        } else {
            nativeTrace = new NativeTrace();
            Class<?> gpuDevice = Class.forName("org.dynamisengine.gpu.api.compute.GpuDevice");
            Class<?> mode = Class.forName("org.dynamisengine.nn.backend.gpu.GpuMode");
            Object selection = mode.getField(provider.equals("vectrix-gpu-exact") ? "EXACT" : "THROUGHPUT").get(null);
            backend = (Backend) Class.forName("org.dynamisengine.nn.backend.gpu.GpuBackend").getConstructor(gpuDevice, mode)
                    .newInstance(nativeTrace.device, selection);
        }
        Backend actual = backend;
        return (Backend) Proxy.newProxyInstance(Backend.class.getClassLoader(), new Class<?>[]{Backend.class}, (proxy, method, arguments) -> {
            Object result = invoke(actual, method, arguments);
            if (method.getName().equals("allocate")) {
                live.add((Buffer) result);
            }
            if (active) {
                switch (method.getName()) {
                    case "allocate" -> {
                        add("logical_allocation_requests", 1);
                        add("logical_allocated_bytes", ((Buffer) result).elements() * ((Buffer) result).dtype().bytes());
                    }
                    case "execute" -> add("operation_" + ((KernelCall) arguments[0]).operation(), 1);
                    case "update" -> add("optimizer_update_" + ((OptimizerCall) arguments[0]).settings().kind(), 1);
                    case "upload" -> {
                        var buffer = (Buffer) arguments[0];
                        add("logical_upload_bytes_" + buffer.dtype(), buffer.elements() * buffer.dtype().bytes());
                        if (buffer.elements() == 1) { add("logical_scalar_upload_bytes_" + buffer.dtype(), buffer.dtype().bytes()); }
                    }
                    case "download" -> {
                        var tensor = (KernelTensor) arguments[0];
                        add("logical_download_bytes_" + tensor.buffer().dtype(), tensor.layout().shape().elements() * tensor.buffer().dtype().bytes());
                    }
                    default -> {
                    }
                }
                sample();
            }
            return result;
        });
    }

    void start() {
        counters.clear();
        peakLiveBytes = peakHeapBytes = 0;
        active = true;
        if (nativeTrace != null) {
            nativeTrace.start();
        }
        sample();
        baselineLiveBytes = peakLiveBytes;
    }

    Map<String, Object> stop() {
        sample();
        active = false;
        return BenchmarkReports.map("logical", new TreeMap<>(counters), "baseline_logical_live_bytes", baselineLiveBytes, "observed_peak_logical_live_bytes", peakLiveBytes,
                "observed_peak_heap_used_bytes", peakHeapBytes, "native", nativeTrace == null ? null : nativeTrace.stop(),
                "measurement_policy", "Separate untimed pass; logical buffers exclude backend scratch. Native high-water marks are owner-thread observations, not guaranteed driver-wide peaks. Encoded transfers exclude mapped writes and implicit parameter/staging copies.");
    }

    private void add(String key, long n) {
        counters.merge(key, n, Long::sum);
    }

    private void sample() {
        live.removeIf(Buffer::isClosed);
        peakLiveBytes = Math.max(peakLiveBytes, live.stream().mapToLong(b -> b.elements() * b.dtype().bytes()).sum());
        peakHeapBytes = Math.max(peakHeapBytes, Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory());
    }

    /**
     * Reflection keeps the default CPU benchmark artifact free of GPU compile dependencies.
     */
    private static final class NativeTrace {
        private static final String API = "org.dynamisengine.gpu.api.compute.";
        private final Class<?> deviceType, encoderType, queueType, recordingType, bufferType;
        private final Object rawDevice, device;
        private final IdentityHashMap<Object, Object> delegates = new IdentityHashMap<>();
        private final IdentityHashMap<Object, Map<String, Long>> commands = new IdentityHashMap<>();
        private final Map<String, Long> totals = new TreeMap<>();
        private final Map<String, Long> highWater = new TreeMap<>();
        private Map<String, Long> baseline = Map.of();
        private boolean active;

        NativeTrace() throws Exception {
            deviceType = Class.forName(API + "GpuDevice");
            encoderType = Class.forName(API + "GpuCommandEncoder");
            queueType = Class.forName(API + "GpuQueue");
            recordingType = Class.forName(API + "GpuRecording");
            bufferType = Class.forName(API + "GpuBuffer");
            Class<?> providerType = Class.forName(API + "GpuProvider");
            var providers = (List<?>) providerType.getMethod("installed").invoke(null);
            List<?> adapters = List.of();
            for (Object provider : providers) {
                if ("METAL".equals(providerType.getMethod("backend").invoke(provider).toString())) {
                    adapters = (List<?>) providerType.getMethod("adapters").invoke(provider);
                    break;
                }
            }
            if (adapters.isEmpty()) {
                throw new IllegalStateException("Metal device unavailable");
            }
            rawDevice = Class.forName(API + "GpuAdapter").getMethod("open").invoke(adapters.getFirst());
            device = Proxy.newProxyInstance(deviceType.getClassLoader(), new Class<?>[]{deviceType}, (proxy, method, arguments) -> {
                if (method.getName().equals("close")) { active = false; }
                Object result = invoke(rawDevice, method, arguments);
                if (active && method.getName().equals("allocate")) {
                    add(totals, "buffer_allocation_requests", 1);
                    add(totals, "buffer_allocation_bytes", bytes(result));
                }
                if (active) {
                    sample();
                }
                if (method.getName().equals("encoder")) {
                    return active ? wrapEncoder(result) : result;
                }
                if (method.getName().equals("queue")) {
                    return active ? wrapQueue(result) : result;
                }
                return result;
            });
        }

        private static void add(Map<String, Long> map, String key, long value) {
            map.merge(key, value, Long::sum);
        }

        void start() throws RuntimeException {
            totals.clear();
            highWater.clear();
            baseline = memory();
            active = true;
            sample();
        }

        Map<String, Object> stop() {
            sample();
            active = false;
            return BenchmarkReports.map("executed", new TreeMap<>(totals), "start_memory", baseline, "observed_high_water", new TreeMap<>(highWater), "final_memory", memory());
        }

        private Object wrapEncoder(Object target) {
            var encoded = new TreeMap<String, Long>();
            Object proxy = Proxy.newProxyInstance(encoderType.getClassLoader(), new Class<?>[]{encoderType}, (self, method, arguments) -> {
                Object result = invoke(target, method, arguments);
                switch (method.getName()) {
                    case "upload" -> {
                        add(encoded, "upload_requests", 1);
                        add(encoded, "upload_bytes", ((byte[]) arguments[1]).length);
                    }
                    case "download" -> {
                        add(encoded, "download_requests", 1);
                        add(encoded, "download_bytes", bytes(arguments[0]));
                    }
                    case "checkErrors" -> {
                        add(encoded, "error_readback_requests", 1);
                        add(encoded, "error_readback_bytes", 16);
                    }
                    case "copy" -> {
                        add(encoded, "device_copy_requests", 1);
                        add(encoded, "device_copy_bytes", bytes(arguments[0]));
                    }
                    case "fill", "resetErrors" -> add(encoded, "fill_requests", 1);
                    case "dispatch", "dispatchIndirect" -> {
                        add(encoded, "dispatches", 1);
                        // Attention labels identify the selected kernel (for example its FP16-probability matrix path).
                        if (arguments.length > 4 && arguments[4] instanceof String label && label.startsWith("attention.")) {
                            add(encoded, "dispatch_label:" + label, 1);
                        }
                    }
                    case "record" -> {
                        if (active) {
                            add(totals, "recording_builds", 1);
                            sample();
                        }
                        return wrapRecording(result, Map.copyOf(encoded));
                    }
                    case "close" -> {
                        delegates.remove(self);
                        commands.remove(self);
                    }
                    default -> {
                    }
                }
                if (active && method.getName().equals("close")) {
                    sample();
                }
                return result == target ? self : result;
            });
            delegates.put(proxy, target);
            commands.put(proxy, encoded);
            return proxy;
        }

        private Object wrapRecording(Object target, Map<String, Long> encoded) {
            Object proxy = Proxy.newProxyInstance(recordingType.getClassLoader(), new Class<?>[]{recordingType}, (self, method, arguments) -> {
                Object result = invoke(target, method, arguments);
                if (method.getName().equals("close")) {
                    delegates.remove(self);
                    commands.remove(self);
                }
                if (active && method.getName().equals("close")) {
                    sample();
                }
                return result == target ? self : result;
            });
            delegates.put(proxy, target);
            commands.put(proxy, encoded);
            return proxy;
        }

        private Object wrapQueue(Object target) {
            return Proxy.newProxyInstance(queueType.getClassLoader(), new Class<?>[]{queueType}, (self, method, arguments) -> {
                var encoded = arguments != null && arguments.length > 0 ? commands.get(arguments[0]) : null;
                Object[] unwrapped = arguments == null ? null : arguments.clone();
                if (unwrapped != null) for (int i = 0; i < unwrapped.length; i++) {
                    unwrapped[i] = delegates.getOrDefault(unwrapped[i], unwrapped[i]);
                }
                Object result = invoke(target, method, unwrapped);
                if (active && method.getName().equals("submit")) {
                    add(totals, "submissions", 1);
                    if (encoded != null) {
                        encoded.forEach((key, value) -> add(totals, key, value));
                    }
                    if (recordingType.isInstance(arguments[0])) {
                        add(totals, "recording_runs", 1);
                    }
                    sample();
                }
                return result;
            });
        }

        private long bytes(Object buffer) throws Throwable {
            return (long) bufferType.getMethod("bytes").invoke(buffer);
        }

        private Map<String, Long> memory() {
            try {
                Object stats = deviceType.getMethod("memoryStats").invoke(rawDevice);
                var result = new TreeMap<String, Long>();
                for (String field : List.of("reservedBytes", "usedBytes", "allocations", "blockAllocations", "budgetBytes", "deviceUsageBytes")) {
                    result.put(field, ((Number) stats.getClass().getMethod(field).invoke(stats)).longValue());
                }
                return result;
            } catch (ReflectiveOperationException error) {
                throw new IllegalStateException("Cannot read native memory diagnostics", error);
            }
        }

        private void sample() {
            memory().forEach((key, value) -> highWater.merge(key, value, Math::max));
        }
    }
}

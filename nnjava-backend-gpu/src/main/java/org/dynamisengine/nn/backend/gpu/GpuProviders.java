package org.dynamisengine.nn.backend.gpu;

import java.util.List;

import org.dynamisengine.gpu.api.compute.GpuAdapter;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.nn.backend.Backend;
import org.dynamisengine.nn.runtime.Device;

final class GpuProviders {
    private GpuProviders() {
    }

    static List<GpuAdapter> adapters(String platform) {
        return GpuProvider.installed().stream().filter(p -> platform == null || p.backend().name().equals(platform))
                .flatMap(p -> p.adapters().stream()).toList();
    }

    static String key(GpuAdapter adapter) {
        return adapter.backend().name() + ":" + adapter.id();
    }

    static List<Device> devices(String provider) {
        return adapters(null).stream().map(a -> new Device(provider, key(a))).toList();
    }

    static Backend create(String key, GpuMode mode) {
        String platform = key.contains(":") ? key.substring(0, key.indexOf(':')) : key;
        var matches = adapters(platform).stream().filter(a -> key(a).equals(key)).toList();
        if (matches.size() != 1) {
            throw new IllegalArgumentException("GPU device is unavailable or ambiguous: " + key
                    + ". Supply a native runtime module, or construct GpuBackend with an explicit GpuDevice.");
        }
        return new GpuBackend(matches.getFirst().open(), mode);
    }
}

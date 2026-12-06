/*
 * The MIT License
 *
 * Copyright (c) 2026 Vectrix
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */
package org.dynamisengine.nn.gpu.primitives;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Properties;

/** The compiled kernels' ABI, as recorded by DynamisGPU's ShaderBuild (scripts/build-kernels.sh) from Slang's reflection. */
final class Manifest {

    static final Properties P = load();

    private Manifest() {
    }

    /** The test kernels' manifest alone (testkernels/testkernels.properties). */
    static final Properties TEST = read("testkernels/testkernels.properties");

    static final Properties ABI = read("fixed-kernel-abi.properties");
    private static final Map<String, org.dynamisengine.gpu.api.compute.KernelLibrary> LIBRARIES = Map.of(
            "ML", org.dynamisengine.gpu.api.compute.KernelLibrary.load(GemmF16.class, "kernels"),
            "GENERAL", org.dynamisengine.gpu.api.compute.KernelLibrary.load(org.dynamisengine.gpu.kernels.Reduce.class, "kernels"),
            "GEOMETRY", org.dynamisengine.gpu.api.compute.KernelLibrary.load(org.dynamisengine.gpu.vectrix.GpuCullingKernels.class, "kernels"));

    static org.dynamisengine.gpu.api.compute.KernelLibrary library(String kernel) {
        return LIBRARIES.get(ABI.getProperty(kernel + ".owner"));
    }

    private static Properties load() {
        Properties p = read("kernels/kernels.properties");
        Properties probes = read("testkernels/testkernels.properties");
        probes.forEach((k,v) -> { if (k.toString().startsWith("math_probe.") || k.toString().startsWith("f64_probe.")) p.put(k,v); });
        return p;
    }

    private static Properties read(String resource) {
        Properties p = new Properties();
        try (InputStream in = Manifest.class.getResourceAsStream(resource)) {
            p.load(in);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return p;
    }

    private static final java.util.Map<String, Properties> ARTIFACTS = new java.util.HashMap<>();

    static Properties artifactManifest(String name) {
        String owner = ABI.getProperty(name + ".owner");
        if (owner.equals("ML")) return P;
        if (owner.equals("PROBES")) return TEST;
        return ARTIFACTS.computeIfAbsent(owner, ignored -> {
            Class<?> anchor = owner.equals("GENERAL") ? org.dynamisengine.gpu.kernels.Reduce.class
                    : org.dynamisengine.gpu.vectrix.GpuCullingKernels.class;
            // Test the resource in the installed artifact even when JPMS limits reflective access.
            String path = anchor.getPackageName().replace('.', '/') + "/kernels/kernels.properties";
            try {
                var location = java.nio.file.Path.of(anchor.getProtectionDomain().getCodeSource().getLocation().toURI());
                var url = java.nio.file.Files.isDirectory(location) ? location.resolve(path).toUri().toURL()
                        : java.net.URI.create("jar:" + location.toUri() + "!/" + path).toURL();
                try (var in = url.openStream()) { Properties result = new Properties(); result.load(in); return result; }
            } catch (IOException | java.net.URISyntaxException e) { throw new IllegalStateException(e); }
        });
    }

    static String get(String key) {
        String v = P.getProperty(key);
        if (v == null) {
            throw new IllegalStateException("kernels.properties has no " + key);
        }
        return v;
    }

    /** Field name to byte offset of kernel {@code name}'s parameter block, in declaration order. */
    static Map<String, Integer> params(String name) {
        if (library(name) != null) return library(name).parameterOffsets(name);
        Map<String, Integer> m = new LinkedHashMap<>();
        for (String f : get(name + ".params").split(",")) {
            String[] parts = f.split(":");
            m.put(parts[0], Integer.parseInt(parts[1]));
        }
        return m;
    }

    /** Field name to scalar type ("uint32", "float32") of kernel {@code name}'s parameter block. */
    static Map<String, String> paramTypes(String name) {
        if (library(name) != null) return library(name).parameterTypes(name);
        Map<String, String> m = new LinkedHashMap<>();
        for (String f : get(name + ".params").split(",")) {
            String[] parts = f.split(":");
            m.put(parts[0], parts[2]);
        }
        return m;
    }

}

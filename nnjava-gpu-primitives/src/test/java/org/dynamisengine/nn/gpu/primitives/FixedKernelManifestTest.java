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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.Set;
import java.util.stream.Stream;

import org.dynamisengine.gpu.api.compute.Backend;
import org.junit.jupiter.api.Test;

/**
 * The compiled kernels match their sources and the Java wrappers: the parameter blocks the wrappers write have the
 * fields, order and offsets Slang compiled, and no .slang file changed without rerunning scripts/build-kernels.sh.
 */
class FixedKernelManifestTest {

    private static final Path SLANG = Path.of("src/main/slang");

    private static List<String> kernels() {
        return Manifest.ABI.stringPropertyNames().stream().filter(k -> k.endsWith(".owner"))
                .map(k -> k.substring(0, k.length() - 6)).sorted().toList();
    }

    @Test
    void parameterBlocksMatchTheWrappers() {
        for (String kernel : kernels()) {
            var offsets = Manifest.params(kernel);
            var types = Manifest.paramTypes(kernel);
            String fields = offsets.entrySet().stream().map(e -> e.getKey() + ":" + e.getValue() + ":" + types.get(e.getKey()))
                    .collect(java.util.stream.Collectors.joining(","));
            assertEquals(Manifest.ABI.getProperty(kernel + ".params"), fields, kernel);
        }
    }

    @Test
    void bindingsAndGroupSizesMatchTheWrappers() {
        for (String kernel : kernels()) {
            var lib = Manifest.library(kernel);
            if (lib == null) {
                assertEquals(Manifest.ABI.getProperty(kernel + ".buffers"), Manifest.get(kernel + ".buffers"));
                assertEquals(Manifest.ABI.getProperty(kernel + ".local"), Manifest.get(kernel + ".local"));
                continue;
            }
            var expected = Manifest.ABI.getProperty(kernel + ".buffers").split(",");
            var bindings = lib.buffers(kernel);
            assertEquals(expected.length, bindings.size(), kernel);
            for (int i = 0; i < expected.length; i++) assertEquals(expected[i], bindings.get(i) + ":" + i, kernel);
            var size = lib.localSize(kernel);
            assertEquals(Manifest.ABI.getProperty(kernel + ".local"), size.x()+","+size.y()+","+size.z(), kernel);
        }
    }
    @Test
    void compiledKernelsAreUpToDate() throws IOException {
        assertEquals(Manifest.get("source.sha256"), sourceHash(SLANG),
                "src/main/slang changed since the kernels were compiled: run python3 tools/build_gpu_shaders.py");
        assertEquals(Manifest.TEST.getProperty("source.sha256"), sourceHash(SLANG, Path.of("src/test/slang")),
                "src/main/slang or src/test/slang changed since the test kernels were compiled: run "
                        + "python3 tools/build_gpu_shaders.py");
    }

    private static String sourceHash(Path... dirs) throws IOException {
        MessageDigest h = sha256();
        List<Path> files = new ArrayList<>();
        for (Path dir : dirs) {
            try (Stream<Path> s = Files.list(dir)) {
                files.addAll(s.filter(p -> p.toString().endsWith(".slang")).toList());
            }
        }
        files.sort(null);
        for (Path f : files) {
            h.update(f.getFileName().toString().getBytes(StandardCharsets.UTF_8));
            h.update((byte) 0);
            h.update(Files.readAllBytes(f));
            h.update((byte) 0);
        }
        return HexFormat.of().formatHex(h.digest());
    }

    private static byte[] bytes(String name, org.dynamisengine.gpu.api.compute.Backend backend) throws IOException {
        var lib = Manifest.library(name);
        if (lib != null) return lib.bundle(name).executable(backend).bytes();
        String suffix = backend == Backend.METAL ? ".metal" : ".spv";
        try (var in = Manifest.class.getResourceAsStream("testkernels/" + name + suffix)) { return in.readAllBytes(); }
    }

    @Test
    void resourcesAreTheCompiledOutputs() throws IOException {
        for (String name : kernels()) {
            for (var backend : List.of(Backend.VULKAN, Backend.METAL)) {
                String suffix = backend == Backend.METAL ? ".metal.sha256" : ".spirv.sha256";
                var data = bytes(name, backend);
                assertEquals(Manifest.artifactManifest(name).getProperty(name + suffix), hex(data), name + suffix);
                if (backend == Backend.METAL && strict().contains(name)) {
                    assertTrue(new String(data, StandardCharsets.UTF_8).startsWith("#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n"), name);
                }
            }
        }
    }

    private static Set<String> strict() {
        return Set.of(Manifest.ABI.getProperty("strict").split(" "));
    }

    @Test
    void allVulkanEntryPointsRequestFloat32Preservation() throws IOException {
        for (String name : strict()) {
            assertPreservation(name, bytes(name, Backend.VULKAN));
        }
        int checked = 0;
        try (var modules = Files.list(Path.of(".."))) {
            for (Path module : modules.filter(p -> Files.isRegularFile(p.resolve("pom.xml"))).toList()) {
                Path src = module.resolve("src");
                if (!Files.isDirectory(src)) continue;
                try (var files = Files.walk(src)) {
                    for (Path shader : files.filter(p -> p.toString().endsWith(".spv")).toList()) {
                        assertPreservation(shader.toString(), Files.readAllBytes(shader));
                        checked++;
                    }
                }
            }
        }
        assertTrue(checked > 0, "no shipped SPIR-V modules found");
    }

    private static void assertPreservation(String name, byte[] module) {
        org.junit.jupiter.api.Assertions.assertDoesNotThrow(
                () -> org.dynamisengine.gpu.shaders.Spirv.requireFloat32Preservation(module), name);
    }

    private static String hex(byte[] b) {
        return HexFormat.of().formatHex(sha256().digest(b));
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new AssertionError(e);
        }
    }
}

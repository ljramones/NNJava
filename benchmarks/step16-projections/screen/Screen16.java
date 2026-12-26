package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.Files;
import java.nio.file.Path;

public final class Screen16 {
    public static void main(String[] args) throws Exception {
        if (args.length != 4 || System.getenv("DYNAMISGPU_BENCHMARK_LOCK_FD") == null)
            throw new IllegalArgumentException("Expected GGUF SNAPSHOTS NEW_DIRECTORY FORK under the shared GPU lock");
        Path out = Path.of(args[2]);
        Files.createDirectory(out);
        try (var model = LlamaModel.open(Path.of(args[0]), 4224, LlamaModel.PrefillPrecision.PACKED)) {
            var member = LlamaModel.class.getDeclaredField("graph");
            member.setAccessible(true);
            ((MetalGraph) member.get(model)).runScreen16(Path.of(args[1]), out, Integer.parseInt(args[3]));
        }
    }
}

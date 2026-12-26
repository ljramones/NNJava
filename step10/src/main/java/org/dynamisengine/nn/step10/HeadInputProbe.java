package org.dynamisengine.nn.step10;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.dynamisengine.gpu.metal.MetalProvider;

/** Issue an ordinary sparse-output packed prefill, then read its surviving vocabulary input. */
public final class HeadInputProbe {
    public static void main(String[] args) throws Exception {
        String fd = System.getenv("DYNAMISGPU_BENCHMARK_LOCK_FD");
        if (fd == null || !fd.matches("[0-9]+") || !Files.exists(Path.of("/dev/fd", fd)))
            throw new IllegalStateException("GPU lock required");
        Path reference = Path.of(args[1]), out = Files.createDirectory(Path.of(args[2]));
        var adapter = new MetalProvider().adapters().stream().filter(a -> a.name().contains("M4 Max")).findFirst().orElseThrow();
        try (var file = Gguf.open(Path.of(args[0])); var device = adapter.open(); var model = new LlamaMetal(device, file, 576)) {
            Path rows = Files.createDirectory(out.resolve("weights"));
            for (int id : new int[]{374, 33511, 220, 578}) {
                var packed = file.rows(file.tensor("output.weight"), id, 1);
                float[] weights = packed.matrix().dequantize(packed.bytes());
                if (weights.length != LlamaMetal.D) throw new IllegalStateException("Head row width");
                var bytes = ByteBuffer.allocate(weights.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
                for (float value : weights) bytes.putFloat(value);
                Files.write(rows.resolve(id + ".f32"), bytes.array());
            }
            for (String doc : List.of("legal", "technical")) {
                int pos = doc.equals("legal") ? 388 : 102;
                List<String> tokens = Files.readAllLines(reference.resolve(doc).resolve("tokens.csv"));
                int[] ids = new int[512];
                for (int i = 0; i < ids.length; i++) {
                    String[] parts = tokens.get(i + 1).split(",");
                    if (Integer.parseInt(parts[0]) != i) throw new IllegalStateException("Invalid token order");
                    ids[i] = Integer.parseInt(parts[1]);
                }
                Path dest = Files.createDirectory(out.resolve(doc));
                for (String mode : List.of("ordinary", "observed")) {
                    try (var seq = model.sequence()) {
                        var result = model.append(seq, ids, 0, ids.length, new int[]{pos}, false);
                        if (seq.tokens() != ids.length) throw new IllegalStateException("Incomplete prefix");
                        Files.write(dest.resolve(mode + ".f32"), result.logits()[0]);
                        if (mode.equals("observed")) Files.write(dest.resolve("result_norm.f16"), model.lastHeadInput());
                    }
                }
            }
        }
    }
}

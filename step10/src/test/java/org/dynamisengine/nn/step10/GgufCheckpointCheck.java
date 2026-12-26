package org.dynamisengine.nn.step10;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HexFormat;
import org.dynamisengine.gpu.primitives.GgufBlocks;

/** Opt-in, CPU-only import checks against the Step 6 checkpoint, including references above 4 GiB. */
public final class GgufCheckpointCheck {
    public static void main(String[] args) throws Exception {
        if (args.length != 1) throw new IllegalArgumentException("Provide the Step 6 Llama 3.1 8B Instruct Q4_K_M file");
        Path path = Path.of(args[0]);
        try (var model = Gguf.open(path); var channel = FileChannel.open(path)) {
            check(model.tensorCount() == 292 && model.integer("llama.block_count") == 32, "inventory");
            check(model.text("general.architecture").equals("llama") && model.integer("llama.attention.head_count_kv") == 8, "model");
            var head = model.tensor("output.weight");
            check(head.rows() == 128256 && head.cols() == 4096 && head.typeId() == 14, "Q6_K head dimensions");
            check(head.offset() == 4441580672L && head.byteSize() == 430940160L, "Q6_K head bytes");
            check(model.decimal("llama.rope.freq_base") == 500000.0, "rotary base");
            check(hash(model.floats("rope_freqs.weight")).equals("8b516af9cb5db26ed32831eb6f493dd620843d1cd69ca7bbad760c76061cd565"), "rotary factors");

            // SHA-256 of 4096 little-endian FP32 values independently decoded from each original file row
            // by llama.cpp's dequantize_row_q4_K / dequantize_row_q6_K, before applying any model math.
            int[] tokens = {0, 128000, 128255};
            String[] embedding = {"01ba009e2aab45980780f650dc99f0cebda4b5c946e1b327a4549311810ea951",
                    "8e17724f5b7b4a0570dff03805118d070f1b8093427537b5703f0b61b6fa3bd1",
                    "4fe7b59af6de3b665b67788cc2f99892ab827efae3a467342b3bb4e3bc8e5bfe"};
            String[] vocabulary = {"55075691bdbe65b3fb239eb7a30b530a19da80c3c9aeeee24bcbc8678dd4dfb6",
                    "72338f18bfa9f31eba6b98275e111bc71878e130afa639f06626ed15b047b644",
                    "f416496392988c068eedd95a73414ac1cf6f5ec25b535389367dcc9199d03287"};
            for (int i = 0; i < tokens.length; i++) {
                check(hash(model.embedding(tokens[i])).equals(embedding[i]), "GGML embedding row " + tokens[i]);
                var packed = model.rows(head, tokens[i], 1);
                check(hash(packed.matrix().dequantize(packed.bytes())).equals(vocabulary[i]), "GGML output row " + tokens[i]);
            }
            var tensor = model.tensor("blk.0.attn_q.weight");
            var packed = model.matrix(tensor.name());
            byte[] back = GgufBlocks.toGgml(packed.matrix(), packed.bytes());
            ByteBuffer original = ByteBuffer.allocate(Math.toIntExact(tensor.byteSize()));
            channel.position(tensor.offset());
            while (original.hasRemaining()) {
                if (channel.read(original) < 0) throw new AssertionError("Truncated projection");
            }
            check(Arrays.equals(back, original.array()), "Q4_K projection round trip");
            System.out.printf("GGUF PASS: %d tensors, %d layer count, %d independently decoded rows, %d exact projection bytes.%n",
                    model.tensorCount(), model.integer("llama.block_count"), tokens.length * 2, back.length);
        }
    }

    private static String hash(float[] values) throws Exception {
        var storage = ByteBuffer.allocate(values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        storage.asFloatBuffer().put(values);
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(storage.array()));
    }

    private static void check(boolean condition, String field) {
        if (!condition) throw new AssertionError("Mismatch in " + field);
    }
}

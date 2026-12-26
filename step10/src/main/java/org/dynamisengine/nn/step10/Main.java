package org.dynamisengine.nn.step10;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.HexFormat;
import java.security.MessageDigest;
import org.dynamisengine.gpu.metal.MetalProvider;
import org.dynamisengine.gpu.primitives.PagedKvCache;

/** One resident NNJava Metal session, driven serially by the same controller as llama.cpp. */
public final class Main {
    private static final int CHUNK = 512, PREFIX = 4096, STEPS = 128, COUNT = PREFIX + STEPS;
    private static final int[] CAPTURE = {0, 63, 64, 511, 4095, 4096, 4159, 4160, 4223};
    private static final int[] PROFILE = {4096, 4159, 4160, 4223};

    private final LlamaMetal model;
    private final int[] ids;
    private final Path output;
    private final float[] host = new float[LlamaMetal.VOCAB];

    private Main(LlamaMetal model, int[] ids, Path output) {
        this.model = model;
        this.ids = ids;
        this.output = output;
    }

    public static void main(String[] args) throws Exception {
        serve(args, null);
    }

    static void serve(String[] args, LlamaMetal.FusedFfn fusion) throws Exception {
        if (args.length != 4 || !args[0].equals("serve")) {
            throw new IllegalArgumentException("usage: Main serve CHECKPOINT TOKENS.csv OUTPUT");
        }
        String fd = System.getenv("DYNAMISGPU_BENCHMARK_LOCK_FD");
        if (fd == null || !fd.matches("[0-9]+") || !Files.exists(Path.of("/dev/fd", fd))) {
            throw new IllegalStateException("Step 10 requires the inherited benchmark lock");
        }
        int[] ids = readIds(Path.of(args[2]));
        Path output = Files.createDirectories(Path.of(args[3]));
        var adapter = new MetalProvider().adapters().stream().filter(a -> a.name().contains("M4 Max")).findFirst().orElseThrow();
        System.err.println("NNJava Step 10 device " + adapter.name());
        try (var file = Gguf.open(Path.of(args[1])); var device = adapter.open();
             var model = new LlamaMetal(device, file, COUNT);
             var input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.US_ASCII))) {
            var server = new Main(model, ids, output);
            System.out.println("ready");
            System.out.flush();
            for (String command; (command = input.readLine()) != null;) {
                if (command.equals("quit")) break;
                switch (command) {
                    case "capture" -> server.capture();
                    case "direct" -> System.out.println("result direct " + model.prefillReconstruction(true));
                    case "exact" -> {
                        model.prefillReconstruction(false);
                        System.out.println("result exact");
                    }
                    case "first" -> server.first();
                    case "warm", "bench" -> server.bench(command);
                    case "profile" -> server.profile();
                    case "roles" -> server.roles();
                    case "stock", "shared" -> {
                        model.selectDecode(command.equals("shared"));
                        System.out.println("result " + command);
                    }
                    case "fused" -> {
                        model.selectFusion(fusion);
                        System.out.println("result fused");
                    }
                    case "ffn" -> server.ffn(null);
                    case "ffn-pair" -> server.ffn(java.util.Objects.requireNonNull(fusion));
                    case "micro-pair" -> {
                        var timing = model.microPair();
                        System.out.println("result micro-pair " + timing.wallNs() + " " + timing.gpuNs());
                    }
                    case "micro-up", "micro-gate" -> {
                        var timing = model.micro(command.equals("micro-up"));
                        System.out.println("result " + command + " " + timing.wallNs() + " " + timing.gpuNs());
                    }
                    default -> throw new IllegalArgumentException("Unknown command: " + command);
                }
                System.out.flush();
            }
        }
    }

    private static int[] readIds(Path path) throws Exception {
        var rows = Files.readAllLines(path, StandardCharsets.US_ASCII);
        if (rows.size() != COUNT + 1 || !rows.getFirst().equals("position,input_token")) {
            throw new IllegalArgumentException("Invalid token inventory");
        }
        int[] result = new int[COUNT];
        for (int pos = 0; pos < COUNT; pos++) {
            String[] fields = rows.get(pos + 1).split(",", -1);
            if (fields.length != 2 || Integer.parseInt(fields[0]) != pos) throw new IllegalArgumentException("Token row " + pos);
            result[pos] = Integer.parseInt(fields[1]);
            if (result[pos] < 0 || result[pos] >= LlamaMetal.VOCAB) throw new IllegalArgumentException("Token ID at " + pos);
        }
        if (result[0] != 128000) throw new IllegalArgumentException("Expected initial BOS");
        return result;
    }

    private void capture() throws Exception {
        List<String> consumed = new ArrayList<>(COUNT + 1);
        consumed.add("position,input_token");
        List<String> inventory = new ArrayList<>();
        inventory.add("position,input_token,vocab,top1_id,top1_logit,file");
        boolean auditEveryDecode = Boolean.getBoolean("nnjava.step11.roleTracing");
        var digests = new ArrayList<String>();
        digests.add("position,vocab,sha256");
        var sha = MessageDigest.getInstance("SHA-256");
        try (var seq = model.sequence()) {
            for (int start = 0; start < COUNT;) {
                int count = start < PREFIX ? CHUNK : 1;
                int stop = start + count;
                int first = start;
                int[] wanted = Arrays.stream(CAPTURE).filter(p -> first <= p && p < stop).toArray();
                // Match llama.cpp's policy of projecting the last row of every batch as well.
                int[] outputs = wanted;
                if (wanted.length == 0 || wanted[wanted.length - 1] != stop - 1) {
                    outputs = Arrays.copyOf(wanted, wanted.length + 1);
                    outputs[wanted.length] = stop - 1;
                }
                var result = model.append(seq, ids, start, count, outputs, false);
                checkPosition(seq, stop);
                if (auditEveryDecode && start >= PREFIX) {
                    byte[] bytes = result.logits()[0];
                    if (bytes.length != host.length * Float.BYTES) throw new IllegalStateException("Missing vocabulary");
                    digests.add(start + "," + host.length + "," + HexFormat.of().formatHex(sha.digest(bytes)));
                }
                for (int j = 0; j < wanted.length; j++) {
                    int pos = wanted[j];
                    byte[] raw = result.logits()[j];
                    consume(raw);
                    String name = "logits-" + pos + ".f32";
                    Files.write(output.resolve(name), raw);
                    int best = 0;
                    for (int i = 0; i < host.length; i++) {
                        if (!Float.isFinite(host[i])) throw new IllegalStateException("Nonfinite output at " + pos + " vocabulary row " + i);
                        if (host[i] > host[best]) best = i;
                    }
                    inventory.add(pos + "," + ids[pos] + "," + host.length + "," + best + "," + host[best] + "," + name);
                }
                for (int p = start; p < stop; p++) consumed.add(p + "," + ids[p]);
                start = stop;
            }
        }
        if (auditEveryDecode) Files.write(output.resolve("decode-output-sha256.csv"), digests, StandardCharsets.US_ASCII);
        Files.write(output.resolve("logits.csv"), inventory, StandardCharsets.US_ASCII);
        Files.write(output.resolve("tokens.csv"), consumed, StandardCharsets.US_ASCII);
        System.out.println("result capture");
    }

    private void consume(byte[] raw) {
        if (raw.length != Float.BYTES * host.length) throw new IllegalStateException("Incomplete vocabulary output");
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(host);
        if (!Float.isFinite(host[0])) throw new IllegalStateException("Nonfinite host logit");
    }

    private void prefill(PagedKvCache.Sequence seq) {
        for (int p = 0; p < PREFIX; p += CHUNK) {
            model.append(seq, ids, p, CHUNK, new int[]{p + CHUNK - 1}, false);
        }
        checkPosition(seq, PREFIX);
    }

    private static void checkPosition(PagedKvCache.Sequence seq, int tokens) {
        if (seq.tokens() != tokens) throw new IllegalStateException("KV cache should contain " + tokens + " tokens");
    }

    private void first() {
        // Resident weights and a fresh empty sequence. Time the ordinary call through host logit consumption.
        try (var seq = model.sequence()) {
            long start = System.nanoTime();
            var result = model.append(seq, ids, 0, 1, new int[]{0}, false);
            consume(result.logits()[0]);
            long wall = System.nanoTime() - start;
            checkPosition(seq, 1);
            System.out.println("result first " + wall);
        }
    }

    private void bench(String command) {
        long promptNs;
        try (var seq = model.sequence()) {
            long start = System.nanoTime();
            var result = model.append(seq, ids, 0, CHUNK, new int[]{CHUNK - 1}, false);
            consume(result.logits()[0]);
            promptNs = System.nanoTime() - start;
            checkPosition(seq, CHUNK);
        }
        long[] steps = new long[STEPS];
        long decodeNs;
        try (var seq = model.sequence()) {
            prefill(seq);
            long all = System.nanoTime();
            for (int i = 0; i < STEPS; i++) {
                int pos = PREFIX + i;
                long start = System.nanoTime();
                var result = model.append(seq, ids, pos, 1, new int[]{pos}, false);
                consume(result.logits()[0]);
                steps[i] = System.nanoTime() - start;
            }
            decodeNs = System.nanoTime() - all;
            checkPosition(seq, COUNT);
        }
        var response = new StringBuilder("result ").append(command).append(' ').append(promptNs).append(' ').append(decodeNs);
        for (long step : steps) response.append(' ').append(step);
        System.out.println(response);
    }

    private void ffn(LlamaMetal.FusedFfn fusion) throws Exception {
        model.selectDecode(false);
        try (var seq = model.sequence()) {
            prefill(seq);
            model.captureFfn(seq,ids,PREFIX);
            checkPosition(seq,PREFIX + 1);
        }
        var rows = new ArrayList<String>();
        rows.add("arm,layer,role,num_fp16,input_sha256,expected_sha256,observed_sha256");
        if (fusion == null) {
            for (String arm : List.of("stock","shared")) {
                model.selectDecode(arm.equals("shared"));
                rows.addAll(model.verifyMicro(arm,true));
                rows.addAll(model.verifyMicro(arm,false));
            }
        } else {
            rows.addAll(model.verifyPair("stock"));
            model.selectFusion(fusion);
            rows.addAll(model.verifyPair("fused"));
        }
        model.selectDecode(false);
        Files.write(output.resolve("micro-checks.csv"), rows, StandardCharsets.US_ASCII);
        System.out.println(fusion == null ? "result ffn" : "result ffn-pair");
    }

    /** Step 11 traces matched, advancing calls with the scope clocks enabled on alternating positions. */
    private void roles() throws Exception {
        var spans = new ArrayList<String>();
        var stages = new ArrayList<String>();
        spans.add("pass,position,input_token,profiled,wall_ns,gpu_ns");
        stages.add("pass,position,stage,calls,dispatch_sum_ns");
        for (int pass = 0; pass < 2; pass++) {
            try (var seq = model.sequence()) {
                prefill(seq);
                for (int pos = PREFIX; pos < COUNT; pos++) {
                    int index = Arrays.binarySearch(PROFILE, pos);
                    boolean traced = index >= 0 && ((index + pass) % 2 == 1);
                    long start = System.nanoTime();
                    var r = model.append(seq, ids, pos, 1, new int[]{pos}, traced);
                    consume(r.logits()[0]);
                    long wall = System.nanoTime() - start;
                    if (index < 0) continue;
                    spans.add(pass + "," + pos + "," + ids[pos] + "," + traced + "," + wall + "," + r.gpuNs());
                    if (traced) {
                        for (var entry : r.stages().entrySet()) {
                            String label = entry.getKey();
                            stages.add(pass + "," + pos + "," + label + "," + r.dispatchCounts().get(label) + "," + entry.getValue());
                        }
                    }
                }
                checkPosition(seq, COUNT);
            }
        }
        Files.write(output.resolve("role-spans.csv"), spans, StandardCharsets.US_ASCII);
        Files.write(output.resolve("role-stages.csv"), stages, StandardCharsets.US_ASCII);
        System.out.println("result roles");
    }

    private void profile() throws Exception {
        List<String> spans = new ArrayList<>();
        List<String> stages = new ArrayList<>();
        spans.add("pass,position,input_token,profiled,wall_ns,gpu_ns");
        stages.add("position,stage,dispatch_sum_ns");
        var prefillSpans = new ArrayList<String>();
        var prefillStages = new ArrayList<String>();
        prefillSpans.add("pass,position,input_token,profiled,wall_ns,gpu_ns");
        prefillStages.add("position,stage,dispatch_sum_ns");
        for (int pass = 0; pass < 2; pass++) {
            try (var seq = model.sequence()) {
                boolean traced = pass == 1;
                long start = System.nanoTime();
                var result = model.append(seq, ids, 0, CHUNK, new int[]{CHUNK-1}, traced);
                consume(result.logits()[0]);
                long elapsed = System.nanoTime() - start;
                prefillSpans.add(pass + "," + (CHUNK-1) + "," + ids[CHUNK-1] + "," + traced + "," + elapsed + "," + result.gpuNs());
                for (var entry : result.stages().entrySet())
                    prefillStages.add((CHUNK-1) + "," + entry.getKey() + "," + entry.getValue());
            }
        }
        Files.write(output.resolve("prefill-spans.csv"), prefillSpans, StandardCharsets.US_ASCII);
        Files.write(output.resolve("prefill-stages.csv"), prefillStages, StandardCharsets.US_ASCII);
        // Identical tokens and checked fresh command graphs for both passes. Stage clocks are enabled only in pass 1.
        for (int pass = 0; pass < 2; pass++) {
            try (var seq = model.sequence()) {
                prefill(seq);
                for (int i = 0; i < STEPS; i++) {
                    int pos = PREFIX + i;
                    boolean selected = Arrays.binarySearch(PROFILE, pos) >= 0;
                    boolean traced = pass == 1 && selected;
                    long start = System.nanoTime();
                    var result = model.append(seq, ids, pos, 1, new int[]{pos}, traced);
                    consume(result.logits()[0]);
                    long elapsed = System.nanoTime() - start;
                    if (selected) {
                        spans.add(pass + "," + pos + "," + ids[pos] + "," + traced + "," + elapsed + "," + result.gpuNs());
                        if (traced) {
                            if (result.stages().isEmpty()) throw new IllegalStateException("No Metal dispatch timestamps");
                            for (var entry : result.stages().entrySet()) stages.add(pos + "," + entry.getKey() + "," + entry.getValue());
                        }
                    }
                }
                checkPosition(seq, COUNT);
            }
        }
        Files.write(output.resolve("profile-spans.csv"), spans, StandardCharsets.US_ASCII);
        Files.write(output.resolve("profile-stages.csv"), stages, StandardCharsets.US_ASCII);
        System.out.println("result profile");
    }
}

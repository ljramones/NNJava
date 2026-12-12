package org.dynamisengine.nn.bench;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.dynamisengine.nn.formats.JsonDocuments;

/**
 * One GPU trajectory of the exact tier, as {@link ExactTierGpuLogits} writes it: {@code NAME.json} (the backend, the
 * prompt, the tokens of an optional append pass, the ids fed to each decode, and per pass its dispatch labels, C2.4
 * plan and flash key ranges) and {@code NAME.f32} (FP32 logit rows, little-endian: the prefill's last row, every row of
 * the append pass, then each decode's).
 */
record ExactTierTrajectory(String name, Map<String, Object> metadata, int[] prompt, int[] append, int[] fed, float[][] rows) {
    String backend() {
        return (String) metadata.get("backend");
    }

    /** The rows of each pass: the prompt, the append pass if any, then one per decode. */
    int[] passes() {
        int[] out = new int[1 + (append.length > 0 ? 1 : 0) + fed.length];
        out[0] = prompt.length;
        if (append.length > 0) out[1] = append.length;
        java.util.Arrays.fill(out, append.length > 0 ? 2 : 1, out.length, 1);
        return out;
    }

    /** Per pass (0 the prefill): the dispatch label counts. */
    @SuppressWarnings("unchecked")
    List<Map<String, Object>> labels() {
        return (List<Map<String, Object>>) metadata.get("labels");
    }

    static ExactTierTrajectory read(Path json) throws IOException {
        var metadata = JsonDocuments.read(json);
        int[] prompt = BenchmarkReference.ints(metadata.get("prompt")), fed = BenchmarkReference.ints(metadata.get("fed"));
        int[] append = metadata.containsKey("append") ? BenchmarkReference.ints(metadata.get("append")) : new int[0];
        int rows = 1 + append.length + fed.length, vocabulary = Math.toIntExact(JsonDocuments.integer(metadata.get("vocabulary"), "vocabulary"));
        String name = json.getFileName().toString().replaceFirst("\\.json$", "");
        return new ExactTierTrajectory(name, metadata, prompt, append, fed, ExactTierCpuTwin.readRows(json.resolveSibling(name + ".f32"), rows, vocabulary));
    }

    /** Every trajectory in {@code directory}, by name. */
    static List<ExactTierTrajectory> readAll(Path directory) throws IOException {
        var out = new ArrayList<ExactTierTrajectory>();
        try (var files = Files.list(directory)) {
            for (Path json : files.filter(p -> p.getFileName().toString().endsWith(".json")).sorted().toList()) out.add(read(json));
        }
        return out;
    }

    void write(Path directory) throws IOException {
        Files.createDirectories(directory);
        BenchmarkReports.write(directory.resolve(name + ".json"), metadata);
        ExactTierCpuTwin.writeRows(directory.resolve(name + ".f32"), rows);
    }

    /**
     * The fixture's prompt policy ("repeat tokenized text and truncate to each exact token length") at {@code length}
     * tokens: the 512-token prompt's period, repeated. Lengths up to 512 are its prefixes.
     */
    static int[] prompt(int[] fixture, int length) {
        int period = 1;
        while (period < fixture.length) {
            boolean repeats = true;
            for (int i = period; i < fixture.length && repeats; i++) repeats = fixture[i] == fixture[i - period];
            if (repeats) break;
            period++;
        }
        if (period > fixture.length / 2) throw new IllegalArgumentException("the fixture prompt does not repeat");
        int[] out = new int[length];
        for (int i = 0; i < length; i++) out[i] = fixture[i % period];
        return out;
    }
}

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
 * prompt, the ids fed to each decode, per-step dispatch labels and the C2.4 plan) and {@code NAME.f32} (one FP32 logit
 * row per step, little-endian: the prefill's last row, then each decode's).
 */
record ExactTierTrajectory(String name, Map<String, Object> metadata, int[] prompt, int[] fed, float[][] rows) {
    String backend() {
        return (String) metadata.get("backend");
    }

    /** Per step (0 the prefill): the dispatch label counts. */
    @SuppressWarnings("unchecked")
    List<Map<String, Object>> labels() {
        return (List<Map<String, Object>>) metadata.get("labels");
    }

    static ExactTierTrajectory read(Path json) throws IOException {
        var metadata = JsonDocuments.read(json);
        int[] prompt = BenchmarkReference.ints(metadata.get("prompt")), fed = BenchmarkReference.ints(metadata.get("fed"));
        int rows = fed.length + 1, vocabulary = Math.toIntExact(JsonDocuments.integer(metadata.get("vocabulary"), "vocabulary"));
        String name = json.getFileName().toString().replaceFirst("\\.json$", "");
        return new ExactTierTrajectory(name, metadata, prompt, fed, ExactTierCpuTwin.readRows(json.resolveSibling(name + ".f32"), rows, vocabulary));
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

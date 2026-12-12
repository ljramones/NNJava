package org.dynamisengine.nn.bench;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.dynamisengine.nn.formats.Gguf;

/**
 * The exact tier's gate (Larry 2026-12-12, option (c)): for every GPU trajectory ({@link ExactTierGpuLogits}), the GPU
 * took the routes the CPU twin computes (from its dispatch labels) and every logit row equals the twin's
 * ({@link ExactTierCpuTwin}) byte for byte, the decodes fed the twin's greedy ids. {@link ExactTierCpuTwinTest} and the
 * tier verifier ({@code tools/verify_q4_fp16_long.py}, through {@link #main}) both decide with {@link #check}.
 * <p>
 * The documented gap, SiLU of x in [-88.722, -87.337] (subnormal; devices that flush give 0), is reported with the
 * count of such inputs; it is not excused.
 */
final class ExactTierGate {
    private ExactTierGate() {
    }

    /** One trajectory's verdict. */
    record Verdict(String name, String backend, String policy, int rows, long identical, ExactTierCpuTwin.RowDiff firstDifference,
                   List<String> routeFailures, String routes, List<String> greedyFailures, float lowestSiluInput, long siluGapInputs,
                   double twinSeconds, Map<String, Object> trajectory) {
        boolean passed() {
            return identical == rows && routeFailures.isEmpty() && greedyFailures.isEmpty();
        }

        String failure() {
            var out = new ArrayList<String>();
            if (firstDifference != null) {
                out.add("first differing row " + firstDifference + (siluGapInputs > 0 ? " (SiLU inputs in the documented subnormal gap: " + siluGapInputs + ")" : ""));
            }
            out.addAll(routeFailures);
            out.addAll(greedyFailures);
            return String.join("; ", out);
        }

        Map<String, Object> report() {
            var map = new LinkedHashMap<String, Object>();
            map.put("name", name);
            map.put("backend", backend);
            map.put("policy", policy);
            map.put("passed", passed());
            map.put("rows", rows);
            map.put("identical_rows", identical);
            map.put("first_difference", firstDifference == null ? null : BenchmarkReports.map("row", firstDifference.step(),
                    "differing_logits", firstDifference.differing(), "max_abs", firstDifference.maxAbs(), "first_logit", firstDifference.first()));
            map.put("route_failures", routeFailures);
            map.put("greedy_failures", greedyFailures);
            map.put("routes", routes);
            map.put("lowest_silu_input", (double) lowestSiluInput);
            map.put("silu_gap_inputs", siluGapInputs);
            map.put("twin_seconds", twinSeconds);
            for (String key : List.of("device", "c24_kernels", "prompt_tokens", "append_tokens", "decodes", "gguf_sha256", "dynamisgpu_reproducible",
                    "recordings", "replay_runs", "gpu_ids_equal_reference_ids")) {
                map.put(key, trajectory.get(key));
            }
            return map;
        }
    }

    private static long count(Map<String, Object> labels, String label) {
        return labels.get(label) instanceof Number n ? n.longValue() : 0;
    }

    /** The model's geometry, from its GGUF: blocks, query heads, KV heads. */
    record Model(int layers, int heads, int kvHeads) {
        static Model of(Path gguf) throws java.io.IOException {
            try (var file = Gguf.open(gguf)) {
                var m = file.metadata();
                return new Model(((Number) m.get("llama.block_count")).intValue(), ((Number) m.get("llama.attention.head_count")).intValue(),
                        ((Number) m.get("llama.attention.head_count_kv")).intValue());
            }
        }
    }

    /**
     * The routes the twin computes, against the GPU's labels, per pass: at most 16 rows run C2.4 attention (the plan's
     * stream dispatches, then the merge) and C2.1 SKINNY projections; more rows run AttentionF16's portable flash, with
     * the combine when it takes several key ranges (as the twin's {@link ExactTierCpuTwin#flashSplit}), and TILED
     * projections. Seven projections per layer and the head; never a SIMD-group matrix kernel.
     */
    @SuppressWarnings("unchecked")
    static List<String> routes(ExactTierTrajectory gpu, int layers, StringBuilder summary) {
        var failures = new ArrayList<String>();
        var plans = (List<List<String>>) gpu.metadata().get("c24_plan");
        var ranges = (List<Object>) gpu.metadata().get("flash_ranges");
        int[] passes = gpu.passes();
        if (gpu.labels().size() != passes.length || plans.size() != passes.length) {
            return List.of(gpu.name() + ": " + gpu.labels().size() + " label sets for " + passes.length + " passes");
        }
        String previous = null;
        int keys = 0;
        for (int pass = 0; pass < passes.length; pass++) {
            int rows = passes[pass];
            keys += rows;
            var labels = gpu.labels().get(pass);
            var expected = new LinkedHashMap<String, Long>();
            String route;
            if (rows <= ExactTierCpuTwin.SKINNY_MAX_M) {
                expected.put("attention.decode.v2", (long) layers * plans.get(pass).size());
                expected.put("attention.combine.v2", (long) layers);
                expected.put("qgemm.skinny", 7L * layers + 1);
                expected.put("qgemm.tiled", 0L);
                expected.put("attention.flash", 0L);
                expected.put("attention.combine", 0L);
                route = "C2.4+SKINNY " + plans.get(pass).stream().map(d -> d.replaceFirst("^keys=\\d+ ", "")).toList();
            } else {
                int split = ranges == null ? 1 : ((Number) ranges.get(pass)).intValue();
                expected.put("attention.flash", (long) layers);
                expected.put("attention.combine", split > 1 ? (long) layers : 0L);
                expected.put("qgemm.tiled", 7L * layers + 1);
                expected.put("qgemm.skinny", 0L);
                expected.put("attention.decode.v2", 0L);
                expected.put("attention.combine.v2", 0L);
                route = "flash(" + split + (split == 1 ? " range" : " ranges") + ")+TILED";
            }
            for (var entry : expected.entrySet()) {
                if (count(labels, entry.getKey()) != entry.getValue()) {
                    failures.add(gpu.name() + " pass " + pass + ": " + entry.getKey() + " " + count(labels, entry.getKey()) + ", expected " + entry.getValue());
                }
            }
            if (labels.keySet().stream().anyMatch(key -> key.endsWith(".simdgroup"))) failures.add(gpu.name() + " pass " + pass + ": SIMD-group matrix kernel " + labels);
            String line = route + (rows > 1 && pass > 0 ? " (" + rows + "-row append)" : "");
            if (!line.equals(previous)) summary.append("  pass ").append(pass).append(" (").append(rows).append(rows == 1 ? " row, " : " rows, ").append(keys).append(" keys): ").append(line).append('\n');
            previous = line;
        }
        return failures;
    }

    /** The verdict on one GPU trajectory. */
    static Verdict check(Path gguf, ExactTierTrajectory gpu, Model model) throws java.io.IOException {
        var summary = new StringBuilder();
        var routeFailures = new ArrayList<>(routes(gpu, model.layers(), summary));
        var result = ExactTierCpuTwin.run(gguf, gpu, ExactTierCpuTwin.Variant.EXACT);
        // twin flash ranges against the library's, for each flash pass
        @SuppressWarnings("unchecked") var ranges = (List<Object>) gpu.metadata().get("flash_ranges");
        var greedy = new ArrayList<String>();
        int[] passes = gpu.passes();
        int keys = 0;
        for (int pass = 0; pass < passes.length; pass++) {
            keys += passes[pass];
            if (passes[pass] > ExactTierCpuTwin.SKINNY_MAX_M && ranges != null) {
                int twin = ExactTierCpuTwin.flashSplit(model.heads(), model.kvHeads(), passes[pass], keys)[0];
                int library = ((Number) ranges.get(pass)).intValue();
                if (twin != library) routeFailures.add(gpu.name() + " pass " + pass + ": the twin takes " + twin + " flash ranges, AttentionF16 " + library);
            }
        }
        // the decode k is fed the argmax of the row before it
        int first = gpu.append().length;
        for (int k = 0; k < gpu.fed().length; k++) {
            int twinArgmax = result.rows().get(first + k).twinArgmax();
            if (twinArgmax != gpu.fed()[k]) greedy.add(gpu.name() + " decode " + k + ": GPU fed " + gpu.fed()[k] + ", the twin's greedy id is " + twinArgmax);
        }
        return new Verdict(gpu.name(), gpu.backend(), String.valueOf(gpu.metadata().get("policy")), result.rows().size(), result.identical(),
                result.firstDifference(), routeFailures, summary.toString(), greedy, result.lowestSiluInput(), result.siluGapInputs(), result.seconds(),
                gpu.metadata());
    }

    /**
     * The verdict on every trajectory in {@code dumps}, written to {@code result} (atomically, once every trajectory is
     * checked) with {@code passed} true only when there is at least one trajectory and every one passes. Returns passed.
     */
    static boolean decide(Path gguf, Path result, List<Path> dumps) throws java.io.IOException {
        var model = Model.of(gguf);
        var verdicts = new ArrayList<Verdict>();
        for (Path directory : dumps) {
            for (var gpu : ExactTierTrajectory.readAll(directory)) {
                var verdict = check(gguf, gpu, model);
                verdicts.add(verdict);
                System.out.printf(java.util.Locale.ROOT, "%s (%s, %s): %s, %d / %d rows identical; twin %.1f s; lowest SiLU input %.3f, gap inputs %d%n%s%s",
                        verdict.name(), verdict.backend(), verdict.policy(), verdict.passed() ? "PASSED" : "FAILED", verdict.identical(), verdict.rows(),
                        verdict.twinSeconds(), verdict.lowestSiluInput(), verdict.siluGapInputs(), verdict.routes(),
                        verdict.passed() ? "" : "  " + verdict.failure() + "\n");
            }
        }
        boolean passed = !verdicts.isEmpty() && verdicts.stream().allMatch(Verdict::passed);
        var document = BenchmarkReports.map("schema", 1, "gate", "exact-tier-twin-bytes", "passed", passed,
                "dumps", dumps.stream().map(Path::toString).toList(), "trajectories", verdicts.size(), "results", verdicts.stream().map(Verdict::report).toList());
        Path temporary = result.resolveSibling(result.getFileName() + ".partial");
        BenchmarkReports.write(temporary, document);
        Files.move(temporary, result, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        System.out.println("exact-tier twin gate: " + (passed ? "PASSED" : "FAILED") + " over " + verdicts.size() + " trajectories; " + result);
        return passed;
    }

    /**
     * {@code ExactTierGate FIXTURES RESULT.json DUMP_DIR...}: {@link #decide} on the fixture GGUF's trajectories. Exits 0
     * when it passed, 1 when it did not; any error leaves no result file.
     */
    public static void main(String[] args) throws Exception {
        var dumps = new ArrayList<Path>();
        for (int i = 2; i < args.length; i++) dumps.add(Path.of(args[i]));
        System.exit(decide(Path.of(args[0]).resolve("fp32-attention/model.gguf"), Path.of(args[1]), dumps) ? 0 : 1);
    }
}

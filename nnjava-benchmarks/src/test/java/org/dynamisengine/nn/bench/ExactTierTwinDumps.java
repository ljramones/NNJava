package org.dynamisengine.nn.bench;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import static org.junit.jupiter.api.Assertions.*;

/**
 * The exact tier's gate and negative controls on recorded GPU trajectories. The gate ({@link ExactTierGate}, which the
 * tier verifier and CI's twin gate run through its {@code main}): for every GPU trajectory, the GPU took the routes the
 * twin computes (from its dispatch labels) and the twin's logits equal the GPU's bit for bit at every row. The negative
 * controls: each broken variant of the twin must not match the 512-token trajectory.
 * <p>
 * They need the fixtures and GPU runs, so the default test run (and the release build, which refuses skipped tests)
 * leaves this class out: its name matches none of Surefire's default patterns. Run it by name:
 * {@code mvn -pl nnjava-benchmarks test -Dtest=ExactTierTwinDumps -Dnnjava.twin.fixtures=FIXTURES -Dnnjava.twin.gpuDumps=DIR[,DIR...]},
 * with dumps written by {@link ExactTierGpuLogits} (with {@code -Ddynamisgpu.reproducible=true}, under the GPU lock), for
 * example {@code 512:40,16:16,17:16,48:16,49:16,2040:24,300:4,1100+8:8,1119+8:4,2044+8:4,1100+16:2,1100+17:2,4090:8}.
 */
class ExactTierTwinDumps {
    private static Path gguf() {
        return Path.of(System.getProperty("nnjava.twin.fixtures").replaceFirst("^~", System.getProperty("user.home"))).resolve("fp32-attention/model.gguf");
    }

    private static List<ExactTierTrajectory> dumps() throws Exception {
        var out = new ArrayList<ExactTierTrajectory>();
        for (String directory : System.getProperty("nnjava.twin.gpuDumps").split(",")) {
            out.addAll(ExactTierTrajectory.readAll(Path.of(directory.replaceFirst("^~", System.getProperty("user.home")))));
        }
        assertFalse(out.isEmpty(), "no GPU trajectories in " + System.getProperty("nnjava.twin.gpuDumps"));
        return out;
    }

    @TestFactory @EnabledIfSystemProperty(named = "nnjava.twin.gpuDumps", matches = ".+")
    Stream<DynamicTest> everyGpuRowIsTheTwinsBitForBit() throws Exception {
        var model = ExactTierGate.Model.of(gguf());
        return dumps().stream().map(gpu -> DynamicTest.dynamicTest(gpu.name(), () -> {
            var verdict = ExactTierGate.check(gguf(), gpu, model);
            System.out.printf(java.util.Locale.ROOT, "%s (%s, C2.4 %s, %s): %d / %d rows identical; twin %.1f s; lowest SiLU input %.3f, gap inputs %d%n%s",
                    gpu.name(), gpu.metadata().get("device"), gpu.metadata().get("c24_kernels"), verdict.policy(), verdict.identical(), verdict.rows(),
                    verdict.twinSeconds(), verdict.lowestSiluInput(), verdict.siluGapInputs(), verdict.routes());
            assertTrue(verdict.passed(), () -> gpu.name() + ": " + verdict.failure());
        }));
    }

    /** Each broken twin must not match the 512-token trajectory (the Q4-FP16-LONG prompt) of the first dump holding one. */
    @TestFactory @EnabledIfSystemProperty(named = "nnjava.twin.gpuDumps", matches = ".+")
    Stream<DynamicTest> negativeControlsDoNotMatch() throws Exception {
        var gpu = dumps().stream().filter(t -> t.prompt().length == 512 && t.append().length == 0).findFirst().orElseThrow(() -> new AssertionError("no 512-token trajectory"));
        return Stream.of(ExactTierCpuTwin.Variant.values()).filter(v -> v != ExactTierCpuTwin.Variant.EXACT)
                .map(variant -> DynamicTest.dynamicTest(variant + " vs " + gpu.name(), () -> {
                    var result = ExactTierCpuTwin.run(gguf(), gpu, variant);
                    System.out.printf(java.util.Locale.ROOT, "control %s vs %s: %d / %d rows identical; first difference %s%n", variant, gpu.name(),
                            result.identical(), result.rows().size(), result.firstDifference());
                    assertTrue(result.identical() < result.rows().size(), variant + " matched every row: the gate cannot see it");
                }));
    }
}

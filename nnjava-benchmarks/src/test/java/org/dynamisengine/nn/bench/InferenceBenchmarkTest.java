package org.dynamisengine.nn.bench;

import java.nio.file.Path;
import java.nio.file.Files;
import java.io.IOException;
import java.util.List;
import java.util.Arrays;
import java.util.Map;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.generation.GenerationSession;
import org.dynamisengine.nn.pretrained.LlamaCheckpoint;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.transformer.InferenceOptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class InferenceBenchmarkTest {
    private static Path fixture() throws Exception { return Path.of(InferenceBenchmarkTest.class.getResource("/pretrained/tied-llama").toURI()); }

    @Test void timedLoopMatchesPublicGreedyGenerationAndRestoresOwnership() throws Exception {
        try (var context = ExecutionContext.cpu(); var model = LlamaCheckpoint.open(fixture()).load(context, 16)) {
            model.training(false); int baseline = context.liveAllocations(); int[] prompt = {2, 5};
            int[] expected;
            try (var generator = GenerationSession.builder().model(model).sampling(s -> s.temperature(0)).maxNewTokens(4).build()) {
                expected = generator.generate(prompt).tokenIds();
            }
            for (int i = 0; i < 2; i++) {
                var sample = InferenceBenchmark.request(model, context, prompt, 4, InferenceOptions.defaults(), false);
                assertArrayEquals(expected, sample.ids()); assertEquals(3, sample.interTokenNanos().length); assertEquals(3, sample.decodeCallNanos().length);
                assertTrue(sample.prefillNanos() > 0); assertTrue(sample.firstTokenNanos() >= sample.setupNanos() + sample.prefillNanos());
                assertEquals(sample.decodeNanos(), java.util.Arrays.stream(sample.interTokenNanos()).sum());
                assertTrue(sample.totalNanos() >= sample.firstTokenNanos() + sample.decodeNanos()); assertEquals(baseline, context.liveAllocations());
            }
            assertThrows(IllegalArgumentException.class, () -> InferenceBenchmark.request(model, context, prompt, 1, InferenceOptions.defaults(), false));
        }
    }

    @Test void separateCpuDiagnosticsCountOnlyTheMeasuredRequest() throws Exception {
        var diagnostics = new BenchmarkDiagnostics();
        try (var context = ExecutionContext.create(diagnostics.open("vectrix", "cpu")); var model = LlamaCheckpoint.open(fixture()).load(context, 16)) {
            model.training(false); diagnostics.start();
            var result = InferenceBenchmark.request(model, context, new int[]{2, 5}, 4, InferenceOptions.defaults(), false);
            var report = diagnostics.stop();
            @SuppressWarnings("unchecked") var counts = (Map<String, Long>) report.get("logical");
            assertEquals(4 * 19 * 4, counts.get("logical_download_bytes_FP32"));
            assertTrue(counts.get("logical_upload_bytes_INT32") >= (2 + 3) * 4); // Includes grouped-head indexing metadata.
            assertEquals(3 * 4, counts.get("logical_scalar_upload_bytes_INT32")); assertNull(report.get("native"));
            assertTrue(counts.get("logical_allocation_requests") > 0); assertEquals(4, result.ids().length);
        }
    }

    @Test @EnabledIfSystemProperty(named = "nn.benchmark.metal", matches = "true")
    void nativeDiagnosticsReplayActualCommandsAndPreserveDeviceTokenFeedback() throws Exception {
        for (String policy : new String[]{"fp32", "paged-fp16", "paged-fp16-replay"}) {
            var diagnostics = new BenchmarkDiagnostics();
            try (var context = ExecutionContext.create(diagnostics.open("dynamis-gpu-throughput", "")); var model = LlamaCheckpoint.open(fixture()).load(context, 16)) {
                model.training(false); diagnostics.start();
                var sample = InferenceBenchmark.request(model, context, new int[]{2, 5}, 4, InferenceBenchmark.options(policy), true);
                var report = diagnostics.stop();
                @SuppressWarnings("unchecked") var logical = (Map<String, Long>) report.get("logical");
                assertEquals(16, logical.get("logical_download_bytes_INT32")); assertFalse(logical.containsKey("logical_download_bytes_FP32"));
                assertTrue(logical.get("logical_upload_bytes_INT32") >= 8);
                assertFalse(logical.containsKey("logical_scalar_upload_bytes_INT32"));
                @SuppressWarnings("unchecked") var nativeReport = (Map<String, Object>) report.get("native");
                @SuppressWarnings("unchecked") var executed = (Map<String, Long>) nativeReport.get("executed");
                @SuppressWarnings("unchecked") var memory = (Map<String, Long>) nativeReport.get("observed_high_water");
                assertTrue(executed.get("dispatches") > 0); assertTrue(executed.get("error_readback_bytes") > 0); assertTrue(memory.get("usedBytes") > 0);
                if (policy.equals("paged-fp16-replay")) {
                    assertEquals(1, executed.get("recording_builds")); assertEquals(3, executed.get("recording_runs")); assertEquals(3, sample.replayRuns());
                } else { assertFalse(executed.containsKey("recording_runs")); }
            }
        }
    }

    @Test void reportRoundTripPreservesNumbersAndSequences(@TempDir Path directory) throws Exception {
        Path path = directory.resolve("report.json");
        BenchmarkReports.write(path, BenchmarkReports.map("ids", new int[]{3, 2}, "ns", 123456789012L, "passed", true,
                "metrics", BenchmarkReports.map("rate", 12.5, "unavailable", null)));
        var parsed = JsonDocuments.read(path); assertEquals(123456789012L, parsed.get("ns"));
        assertArrayEquals(new int[]{3, 2}, BenchmarkReference.ints(parsed.get("ids")));
        assertTrue((Boolean) parsed.get("passed")); assertNull(BenchmarkReference.object(parsed, "metrics").get("unavailable"));
    }

    @Test void quantizedReferencePinsActualBytesAndRejectsAConfusedWeightContract(@TempDir Path directory) throws Exception {
        Path weights = directory.resolve("model.gguf"); Files.write(weights, new byte[]{1, 2, 3});
        String digest = BenchmarkReference.hash(weights);
        var reference = BenchmarkReports.map("weights", BenchmarkReports.map("format", "gguf-q4_0", "sha256", digest,
                "contract", BenchmarkReference.QUANTIZED_CONTRACT));
        assertEquals(digest, BenchmarkReference.verifyWeights(reference, weights));
        assertThrows(IOException.class, () -> BenchmarkReference.verifyWeights(reference, null));
        assertThrows(IOException.class, () -> BenchmarkReference.verifyWeights(Map.of("files", Map.of()), weights));
        var wrong = BenchmarkReports.map("weights", BenchmarkReports.map("format", "gguf-q4_0", "sha256", digest, "contract", "ordinary-fp32-gemm"));
        assertThrows(IOException.class, () -> BenchmarkReference.verifyWeights(wrong, weights));
        var v1 = BenchmarkReports.map("weights", BenchmarkReports.map("format", "gguf-q4_0", "sha256", digest,
                "contract", "q4_0-fp16-input-fixed-block-sums-v1"));
        assertThrows(IOException.class, () -> BenchmarkReference.verifyWeights(v1, weights));
        Files.write(weights, new byte[]{1, 2, 4});
        assertThrows(IOException.class, () -> BenchmarkReference.verifyWeights(reference, weights));
    }

    @Test void diagnosticPrecisionReferencesCannotSilentlyReplaceTheReleaseOracle() throws Exception {
        BenchmarkReference.verifyAcceptanceOracle(Map.of("reference", Map.of("device", "cpu")));
        BenchmarkReference.verifyAcceptanceOracle(Map.of("reference", Map.of("attention_inputs", "fp32")));
        assertThrows(IOException.class, () -> BenchmarkReference.verifyAcceptanceOracle(Map.of(
                "diagnostic_only", true, "reference", Map.of("attention_inputs", "fp32"))));
        for (String policy : List.of("fp16-qkv", "fp32-q-fp16-kv", "unknown")) {
            assertThrows(IOException.class, () -> BenchmarkReference.verifyAcceptanceOracle(Map.of(
                    "reference", Map.of("attention_inputs", policy))));
        }
    }

    @Test void precisionMatchedReferenceIsAcceptedOnlyForTheExactTierQuantizedPagedGate() throws Exception {
        Map<String, Object> declared = Map.of("acceptance", Map.of("tier", "exact"),
                "reference", Map.of("attention_inputs", "fp16-qkv", "probabilities", "fp32"));
        assertTrue(BenchmarkReference.verifyAcceptanceOracle(declared, true));
        // It can never stand in for the throughput tier's (or any other) FP32-attention oracle.
        assertThrows(IOException.class, () -> BenchmarkReference.verifyAcceptanceOracle(declared, false));
        assertThrows(IOException.class, () -> BenchmarkReference.verifyAcceptanceOracle(declared));
        // The original oracle stays valid for both tiers.
        assertFalse(BenchmarkReference.verifyAcceptanceOracle(Map.of("reference", Map.of("attention_inputs", "fp32")), true));
        assertFalse(BenchmarkReference.verifyAcceptanceOracle(Map.of("reference", Map.of()), false));
        Map<String, Object> marked = Map.of("diagnostic_only", true, "acceptance", Map.of("tier", "exact"),
                "reference", Map.of("attention_inputs", "fp16-qkv", "probabilities", "fp32"));
        assertThrows(IOException.class, () -> BenchmarkReference.verifyAcceptanceOracle(marked, true));
        for (var wrong : List.<Map<String, Object>>of(
                Map.of("acceptance", Map.of("tier", "throughput"), "reference", Map.of("attention_inputs", "fp16-qkv", "probabilities", "fp32")),
                Map.of("acceptance", Map.of("tier", "exact"), "reference", Map.of("attention_inputs", "fp32-q-fp16-kv", "probabilities", "fp32")),
                Map.of("acceptance", Map.of("tier", "exact"), "reference", Map.of("attention_inputs", "fp16-qkv", "probabilities", "fp16")),
                Map.of("acceptance", Map.of("tier", "exact"), "reference", Map.of("attention_inputs", "fp32")),
                Map.of("reference", Map.of("attention_inputs", "fp16-qkv", "probabilities", "fp32")))) {
            assertThrows(IOException.class, () -> BenchmarkReference.verifyAcceptanceOracle(wrong, true), wrong.toString());
        }
    }

    @Test void tierGatesAreFixedByTheExecutionNotByTheReferenceFile() {
        var paged = InferenceOptions.pagedFp16();
        var replay = paged.withRecordedDecode();
        var fixed = InferenceOptions.defaults();
        String throughput = "dynamis-gpu-throughput";
        assertEquals(InferenceBenchmark.Gate.THROUGHPUT_Q4_PAGED, InferenceBenchmark.gate(true, false, throughput, paged, false));
        assertEquals(InferenceBenchmark.Gate.THROUGHPUT_Q4_PAGED, InferenceBenchmark.gate(true, false, throughput, replay, false));
        assertEquals(.050, InferenceBenchmark.Gate.THROUGHPUT_Q4_PAGED.maximumAbsolute());
        // Q4_0 with fixed FP32 KV on the default kernels: its own documented bound (2026-12-09).
        assertEquals(InferenceBenchmark.Gate.THROUGHPUT_Q4_FIXED, InferenceBenchmark.gate(true, false, throughput, fixed, false));
        assertEquals(.048, InferenceBenchmark.Gate.THROUGHPUT_Q4_FIXED.maximumAbsolute());
        assertEquals("throughput", InferenceBenchmark.Gate.THROUGHPUT_Q4_FIXED.tier());
        assertEquals(InferenceBenchmark.Gate.HALF, InferenceBenchmark.gate(true, false, throughput, fixed, true));
        assertEquals(InferenceBenchmark.Gate.EXACT_Q4_PAGED, InferenceBenchmark.gate(true, true, throughput, paged, true));
        assertEquals(InferenceBenchmark.Gate.EXACT_Q4_PAGED, InferenceBenchmark.gate(true, true, throughput, replay, true));
        assertFalse(InferenceBenchmark.Gate.EXACT_Q4_PAGED.bounded());
        // The exact tier against the FP32-attention oracle keeps the strict gate; no other gate changes.
        assertEquals(InferenceBenchmark.Gate.HALF, InferenceBenchmark.gate(true, false, throughput, paged, true));
        assertEquals(InferenceBenchmark.Gate.HALF, InferenceBenchmark.gate(false, false, throughput, paged, false));
        assertEquals(InferenceBenchmark.Gate.FP32, InferenceBenchmark.gate(false, false, throughput, fixed, false));
        assertEquals(InferenceBenchmark.Gate.FP32, InferenceBenchmark.gate(false, false, "vectrix-gpu-exact", fixed, true));
        assertThrows(IllegalArgumentException.class, () -> InferenceBenchmark.gate(true, true, throughput, paged, false));
        assertThrows(IllegalArgumentException.class, () -> InferenceBenchmark.gate(true, true, throughput, fixed, true));
        assertThrows(IllegalArgumentException.class, () -> InferenceBenchmark.gate(false, true, throughput, paged, true));
    }

    @Test void boundedGateRecordsRelativeViolationsButStrictGatesFailAtTheFirst() {
        float[] expected = {0f, 10f, -1f};
        float[] near = {.0397f, 10f, -1f};     // breaks 0.03 + 0.003|ref| at logit 0, within the 0.050 bound
        var bounded = new InferenceBenchmark.Agreement(InferenceBenchmark.Gate.THROUGHPUT_Q4_PAGED);
        bounded.compare(near, expected, "step=0");
        bounded.compare(expected, expected, "step=1");
        var report = bounded.finish();
        assertEquals(1L, report.get("relative_gate_violations"));
        assertEquals(6L, report.get("compared_logits"));
        assertEquals(.050, report.get("maximum_absolute_bound"));
        assertEquals("step=0 logit=0 error=" + (double) .0397f, report.get("first_relative_gate_violation"));
        var over = new InferenceBenchmark.Agreement(InferenceBenchmark.Gate.THROUGHPUT_Q4_PAGED);
        over.compare(new float[]{0f, 10.055f, -1f}, expected, "step=0");   // inside the relative gate (0.06 at 10), above the bound
        assertThrows(IllegalStateException.class, over::finish);
        for (var strict : List.of(InferenceBenchmark.Gate.EXACT_Q4_PAGED, InferenceBenchmark.Gate.HALF)) {
            var agreement = new InferenceBenchmark.Agreement(strict);
            assertThrows(IllegalStateException.class, () -> agreement.compare(near, expected, "step=0"));
            var passing = new InferenceBenchmark.Agreement(strict);
            passing.compare(new float[]{.029f, 10.059f, -1f}, expected, "step=0");
            assertEquals(0L, passing.finish().get("relative_gate_violations"));
        }
        var nonfinite = new InferenceBenchmark.Agreement(InferenceBenchmark.Gate.THROUGHPUT_Q4_PAGED);
        assertThrows(IllegalStateException.class, () -> nonfinite.compare(new float[]{Float.NaN, 10f, -1f}, expected, "step=0"));
        assertThrows(IllegalStateException.class, () -> new InferenceBenchmark.Agreement(InferenceBenchmark.Gate.HALF).finish());
    }

    @Test @EnabledIfSystemProperty(named = "nn.benchmark.metal", matches = "true")
    void quantizedTimingAndDiagnosticsPreserveTokenFeedbackAndPackedWeightOwnership() throws Exception {
        Path directory = Path.of(InferenceBenchmarkTest.class.getResource("/pretrained/gguf/q4").toURI());
        var reference = JsonDocuments.read(directory.resolve("reference.json"));
        int[] prompt = BenchmarkReference.ints(reference.get("prompt"));
        int[] expected = Arrays.copyOf(BenchmarkReference.ints(reference.get("generated_ids")), 4);
        for (String policy : List.of("fp32", "paged-fp16", "paged-fp16-replay")) {
            var diagnostics = new BenchmarkDiagnostics();
            try (var context = ExecutionContext.create(diagnostics.open("dynamis-gpu-throughput", ""))) {
                try (var model = GgufLlamaCheckpoint.open(directory.resolve("model.gguf")).load(context, 16)) {
                    assertEquals(11872, model.weightStorageBytes());
                    for (int i = 0; i < 2; i++) {
                        diagnostics.start();
                        var sample = InferenceBenchmark.request(model, context, prompt, 4, InferenceBenchmark.options(policy), true);
                        var report = diagnostics.stop();
                        assertArrayEquals(expected, sample.ids());
                        @SuppressWarnings("unchecked") var logical = (Map<String, Long>) report.get("logical");
                        assertEquals(16, logical.get("logical_download_bytes_INT32"));
                        assertFalse(logical.containsKey("logical_download_bytes_FP32"));
                        assertFalse(logical.containsKey("logical_scalar_upload_bytes_INT32"));
                        assertEquals(policy.equals("paged-fp16-replay") ? 3 : 0, sample.replayRuns());
                    }
                }
                context.synchronize(); assertEquals(0, context.liveAllocations());
            }
        }
    }
}

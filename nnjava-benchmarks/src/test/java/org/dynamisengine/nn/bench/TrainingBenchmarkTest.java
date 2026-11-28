package org.dynamisengine.nn.bench;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import static org.junit.jupiter.api.Assertions.*;

class TrainingBenchmarkTest {
    @Test void checkpointedTrainingUsesTheOrdinaryCpuOracleAndReducesObservedLiveTensorMemory() throws Exception {
        var plain=TrainingBenchmark.execute(new TrainingBenchmark.Config(8,16,4,1,2,6),"vectrix","diagnostics",1,3);
        var checkpointed=TrainingBenchmark.execute(new TrainingBenchmark.Config(8,16,4,1,2,6,2),"vectrix","diagnostics",1,3);
        assertEquals(plain.get("initial_parameters_sha256"),checkpointed.get("initial_parameters_sha256"));
        assertEquals("ordinary CPU without activation checkpointing",checkpointed.get("reference_execution"));
        var a=(Map<?,?>)plain.get("diagnostics"); var b=(Map<?,?>)checkpointed.get("diagnostics");
        assertTrue((long)b.get("observed_peak_logical_live_bytes")<(long)a.get("observed_peak_logical_live_bytes"));
        assertTrue((long)((Map<?,?>)b.get("logical")).get("operation_MATMUL")>(long)((Map<?,?>)a.get("logical")).get("operation_MATMUL"));
    }
    private static TrainingBenchmark.Config config() { return new TrainingBenchmark.Config(8,16,4,1,2,1); }
    @Test void invalidDimensionsAndUnknownVariantsRejectBeforeModelAllocation() {
        assertThrows(IllegalArgumentException.class, () -> new TrainingBenchmark.Config(12,16,4,1,2,1));
        assertThrows(IllegalArgumentException.class, () -> new TrainingBenchmark.Config(8,16,2,1,2,1));
        assertThrows(IllegalArgumentException.class, () -> new TrainingBenchmark.Config(8,16,4,1,2,1,-1));
        assertThrows(IllegalArgumentException.class, () -> TrainingBenchmark.execute(config(),"unknown","timing",1,3));
    }
    @Test void cpuTimingChecksLossWeightsGradientsMomentsAndCountsCompleteOptimizerSteps() throws Exception {
        var result=TrainingBenchmark.execute(config(),"vectrix","timing",1,3);
        assertEquals(true,((Map<?,?>)result.get("correctness")).get("passed"));
        assertNull(result.get("diagnostics"));
        var samples=(List<Map<String,Object>>)result.get("samples"); assertEquals(3,samples.size());
        for (var sample:samples) { assertEquals(7L,sample.get("valid_tokens")); assertTrue((long)sample.get("step_ns")>0); }
    }
    @Test void diagnosticsDoNotEmitTimingSamplesAndCountOptimizerUpdates() throws Exception {
        var result=TrainingBenchmark.execute(config(),"vectrix","diagnostics",1,3);
        assertTrue(((List<?>)result.get("samples")).isEmpty());
        var observed=(Map<?,?>)result.get("diagnostics"); var logical=(Map<?,?>)observed.get("logical");
        assertTrue((long)logical.get("optimizer_update_ADAMW")>0);
    }
    @Test @EnabledIfSystemProperty(named="nn.benchmark.metal",matches="true")
    void nativeMetalTrainingWorkersPassBothNumericalModes() throws Exception {
        for (String provider:List.of("vectrix-gpu-exact","dynamis-gpu-throughput")) {
            var result=TrainingBenchmark.execute(config(),provider,"timing",1,3);
            assertEquals(true,((Map<?,?>)result.get("correctness")).get("passed"));
            var observed=TrainingBenchmark.execute(config(),provider,"diagnostics",1,3);
            var diagnostics=(Map<?,?>)observed.get("diagnostics"); assertNotNull(diagnostics.get("native"));
        }
    }
}

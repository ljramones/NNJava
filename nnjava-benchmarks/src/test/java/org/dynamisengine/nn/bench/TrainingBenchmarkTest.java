package org.dynamisengine.nn.bench;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import static org.junit.jupiter.api.Assertions.*;

class TrainingBenchmarkTest {
    private static TrainingBenchmark.Config config() { return new TrainingBenchmark.Config(8,16,4,1,2,1); }
    @Test void invalidDimensionsAndUnknownVariantsRejectBeforeModelAllocation() {
        assertThrows(IllegalArgumentException.class, () -> new TrainingBenchmark.Config(12,16,4,1,2,1));
        assertThrows(IllegalArgumentException.class, () -> new TrainingBenchmark.Config(8,16,2,1,2,1));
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

package org.dynamisengine.nn.backend.gpu;

import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.*;

import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.gpu.primitives.*;
import org.dynamisengine.nn.backend.QuantizedWeightState;
import org.dynamisengine.nn.inference.*;
import org.dynamisengine.nn.pretrained.*;
import org.dynamisengine.nn.runtime.*;
import org.dynamisengine.nn.tensor.*;
import org.dynamisengine.nn.tokenizers.BytePairTokenizer;
import org.dynamisengine.nn.transformer.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
class GpuMemoryHardwareTest {
    private static GpuDevice device() throws Exception {
        var provider = (GpuProvider) Class.forName(System.getProperty("nn.gpu.backend").equals("METAL")
                ? "org.dynamisengine.gpu.metal.MetalProvider" : "org.dynamisengine.gpu.vulkan.VulkanProvider").getConstructor().newInstance();
        assertFalse(provider.adapters().isEmpty());
        return provider.adapters().getFirst().open();
    }

    private static Path fixture() throws Exception {
        return Path.of(GpuMemoryHardwareTest.class.getResource("/pretrained/gguf/q4/model.gguf").toURI());
    }

    private static BytePairTokenizer tokenizer() {
        int[] bytes = new int[256];
        Arrays.fill(bytes, -1);
        for (int i = 2; i < 48; i++) {
            bytes['a' + i - 2] = i;
        }
        return BytePairTokenizer.builder().byteTokenIds(bytes).specialToken(0, "<bos>").specialToken(1, "<eos>").bosTokenId(0).eosTokenId(1).build();
    }

    private static void empty(ExecutionContext context, GpuBackend backend) {
        context.synchronize();
        assertEquals(0, context.liveAllocations());
        assertEquals(0, backend.liveBufferHandles());
        assertEquals(0, backend.liveInferenceResources());
    }

    @Test
    void quantizedWeightsUsePackedBudgetsAndCanExceedTheIndividualTensorLimit() throws Exception {
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        try (var context = ExecutionContext.create(backend, new TensorAllocationLimit(256)); var tokenizer = tokenizer()) {
            var checkpoint = GgufLlamaCheckpoint.open(fixture());
            var plan = checkpoint.storagePlan();
            assertEquals(11872, plan.summarize(context).weightBytes());
            assertEquals(1152, plan.summarize(context).largestImportedTensorBytes());
            assertEquals(0, backend.liveInferenceResources());
            assertThrows(MemoryLimitException.class, () -> checkpoint.load(context, 4, new WeightLoadLimits(11871, 1152)));
            assertThrows(MemoryLimitException.class, () -> checkpoint.load(context, 4, new WeightLoadLimits(11872, 1151)));
            empty(context, backend);
            try (var model = TextModel.builder().gguf(fixture()).tokenizer(tokenizer).contextLength(4)
                    .limits(InferenceLimits.builder().maxWeightBytes(11872).maxImportTensorBytes(1152).build()).build(context);
                 var session = model.generation().providerSampling().sampling(s -> s.temperature(0)).maxNewTokens(1).build()) {
                assertEquals(11872, model.model().weightStorageBytes());
                assertEquals(15, backend.liveInferenceResources());
                assertEquals(1, session.generate("a").tokens().size());
            }
            empty(context, backend);
        }
    }

    @Test
    void pagedPayloadRoundsUpAndCacheBudgetRejectionDoesNotCreateNativePools() throws Exception {
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        try (var context = ExecutionContext.create(backend); var tokenizer = tokenizer()) {
            try (var model = TextModel.builder().gguf(fixture()).tokenizer(tokenizer).contextLength(33).build(context)) {
                var fixed = InferenceMemoryPlan.forModel(model.model(), InferenceOptions.defaults(), 3, 1);
                var paged = InferenceMemoryPlan.forModel(model.model(), InferenceOptions.pagedFp16(), 3, 1);
                assertEquals(8448, fixed.kvCacheBytes());
                assertEquals(8192, paged.kvCacheBytes());
                assertEquals(64, paged.allocatedCacheTokens());
                int allocations = context.liveAllocations();
                assertThrows(MemoryLimitException.class, () -> model.generation().providerSampling().inferenceOptions(InferenceOptions.pagedFp16())
                        .maxNewTokens(1).limits(InferenceLimits.builder().maxKvCacheBytes(8191).build()).build());
                assertEquals(allocations, context.liveAllocations());
                assertEquals(15, backend.liveInferenceResources());
                for (var options : List.of(InferenceOptions.pagedFp16(), InferenceOptions.pagedFp16().withRecordedDecode())) {
                    try (var session = model.generation().providerSampling().inferenceOptions(options).maxNewTokens(1).sampling(s -> s.temperature(0))
                            .limits(InferenceLimits.builder().maxKvCacheBytes(8192).build()).build()) {
                        assertEquals(8192, session.memoryPlan("adb").kvCacheBytes());
                        assertEquals(1, session.generate("adb").tokens().size());
                    }
                    assertEquals(allocations, context.liveAllocations());
                    assertEquals(15, backend.liveInferenceResources());
                }
            }
            empty(context, backend);
        }
    }

    @Test
    void wordPaddingAndLateIntermediateFailuresRespectLimitsAndCleanUp() throws Exception {
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        try (var context = ExecutionContext.create(backend, new TensorAllocationLimit(5000)); var tokenizer = tokenizer()) {
            assertEquals(4, context.tensorAllocationBytes(DType.FP16, 1));
            assertEquals(8, context.tensorAllocationBytes(DType.BOOL, 2));
            assertEquals(5004, assertThrows(MemoryLimitException.class, () -> context.empty(DType.BOOL, Shape.of(1251))).requiredBytes());
            try (var model = TextModel.builder().gguf(fixture()).tokenizer(tokenizer).contextLength(40).build(context);
                 var session = model.generation().providerSampling().sampling(s -> s.temperature(0)).maxNewTokens(1).build()) {
                int baseline = context.liveAllocations();
                assertEquals(4608, session.memoryPlan("a".repeat(24)).prefillLogitsBytes());
                assertThrows(MemoryLimitException.class, () -> session.generate("a".repeat(24)));
                context.ensureOpen();
                context.synchronize();
                assertEquals(baseline, context.liveAllocations());
                assertEquals(15, backend.liveInferenceResources());
                assertEquals(1, session.generate("a").tokens().size());
            }
            empty(context, backend);
        }
    }

    @Test
    void interLayerFrozenAliasesAreCountedOnceAlongsideTiedFloatingReadout() throws Exception {
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        try (var context = ExecutionContext.create(backend)) {
            var matrix = new QuantizedMatrix(QuantizedMatrix.Format.Q4, 32, 32, 32);
            try (var weight = context.quantizedWeights(new QuantizedWeightState.Spec(QuantizedWeightState.Format.Q4_0, 32, 32),
                    MemorySegment.ofArray(GgufBlocks.toGgml(matrix, matrix.quantize(new float[1024])))); var retained = weight.retain()) {
                assertEquals(weight.storageId(), retained.storageId());
                var definition = CausalLanguageModel.builder().vocabularySize(48).modelWidth(32).blockCount(2).contextLength(8)
                        .attention(a -> a.queryHeads(4).keyValueHeads(2)).feedForward(f -> f.hiddenWidth(64)).define();
                try (var model = definition.buildInference(context, Map.of("block0.attention.query.weight", weight, "block1.attention.query.weight", retained))) {
                    assertEquals(80512 - 8192 + 576, model.weightStorageBytes());
                    assertEquals(1, backend.liveInferenceResources());
                }
            }
            empty(context, backend);
        }
    }
}

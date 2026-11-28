package org.dynamisengine.nn.inference;

import java.lang.reflect.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.atomic.AtomicInteger;
import org.dynamisengine.nn.backend.*;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.pretrained.*;
import org.dynamisengine.nn.runtime.*;
import org.dynamisengine.nn.tensor.*;
import org.dynamisengine.nn.tokenizers.*;
import org.dynamisengine.nn.transformer.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class InferenceMemoryTest {
    @TempDir Path temporary;
    private static Path fixture(String name) throws Exception { return Path.of(InferenceMemoryTest.class.getResource("/pretrained/" + name).toURI()); }
    private static BytePairTokenizer tiny(int size) {
        int[] ids = new int[256]; Arrays.fill(ids, -1); for (int i = 2; i < size; i++) { ids['a' + i - 2] = i; }
        return BytePairTokenizer.builder().byteTokenIds(ids).specialToken(0, "<bos>").specialToken(1, "<eos>").bosTokenId(0).eosTokenId(1).build();
    }
    private static Backend counted(AtomicInteger allocations) {
        var backend = BackendProviders.open("vectrix", "cpu");
        return (Backend) Proxy.newProxyInstance(Backend.class.getClassLoader(), new Class<?>[]{Backend.class}, (ignored, method, args) -> {
            if (method.getName().equals("allocate")) { allocations.incrementAndGet(); }
            try { return method.invoke(backend, args); } catch (InvocationTargetException error) { throw error.getCause(); }
        });
    }

    @Test void checkpointPlansCountTiedWeightsOnceAndMatchLoadedStorage() throws Exception {
        try (var context = ExecutionContext.cpu()) {
            for (String name : List.of("tied-llama", "untied-llama")) {
                var checkpoint = LlamaCheckpoint.open(fixture(name)); var plan = checkpoint.storagePlan();
                var summary = plan.summarize(context); assertEquals(0, context.liveAllocations());
                assertEquals(name.startsWith("tied") ? 4608 : 5216, summary.weightBytes());
                assertEquals(summary.weightBytes() / 2, summary.sourceBytes());
                assertEquals(608, summary.largestImportedTensorBytes());
                try (var model = checkpoint.load(context, 12, new WeightLoadLimits(summary.weightBytes(), 608))) {
                    assertEquals(summary.weightBytes(), model.weightStorageBytes());
                    assertEquals(model.definition().parameterShapes().keySet(), model.namedParameters().keySet().stream()
                            .filter(key -> !key.equals("output.weight") || !model.definition().tieInputOutputEmbeddings()).collect(java.util.stream.Collectors.toSet()));
                }
                assertEquals(0, context.liveAllocations());
            }
        }
    }

    @Test void loadingBudgetsAndMalformedWeightsRejectBeforeAnyBackendAllocation() throws Exception {
        var allocations = new AtomicInteger();
        try (var context = ExecutionContext.create(counted(allocations))) {
            var checkpoint = LlamaCheckpoint.open(fixture("tied-llama"));
            var error = assertThrows(MemoryLimitException.class, () -> checkpoint.load(context, 12, new WeightLoadLimits(4607, 608)));
            assertEquals(4608, error.requiredBytes()); assertEquals(4607, error.limitBytes());
            assertThrows(MemoryLimitException.class, () -> checkpoint.load(context, 12, new WeightLoadLimits(4608, 607)));
            assertEquals(0, allocations.get()); context.ensureOpen();
            Files.copy(fixture("tied-llama").resolve("config.json"), temporary.resolve("config.json"));
            byte[] data = Files.readAllBytes(fixture("tied-llama").resolve("model.safetensors"));
            byte[] name = "model.embed_tokens.weight".getBytes(java.nio.charset.StandardCharsets.UTF_8);
            int position = new String(data, java.nio.charset.StandardCharsets.ISO_8859_1).indexOf(new String(name, java.nio.charset.StandardCharsets.UTF_8));
            assertTrue(position >= 0); data[position] = 'x'; Files.write(temporary.resolve("model.safetensors"), data);
            assertThrows(IllegalArgumentException.class, () -> LlamaCheckpoint.open(temporary).load(context, 12));
            assertEquals(0, allocations.get());
        }
        try (var context = ExecutionContext.cpu(new TensorAllocationLimit(607))) {
            assertThrows(MemoryLimitException.class, () -> LlamaCheckpoint.open(fixture("tied-llama")).load(context, 12));
            assertEquals(0, context.liveAllocations());
            try (var tensor = context.tensor(new float[]{1}, Shape.of(1))) { assertArrayEquals(new float[]{1}, tensor.toFloatArray()); }
        }
    }

    @Test void requestBudgetsRejectBeforeCacheAllocationAndCannotBroadenModelLimits() throws Exception {
        var allocations = new AtomicInteger();
        try (var context = ExecutionContext.create(counted(allocations)); var tokenizer = tiny(19)) {
            var limits = InferenceLimits.builder().maxWeightBytes(4608).maxKvCacheBytes(768).maxLogitsBytes(200)
                    .maxImportTensorBytes(608).maxContextTokens(12).maxPromptTokens(4).maxNewTokens(2).build();
            try (var model = TextModel.builder().safetensors(fixture("tied-llama")).tokenizer(tokenizer).contextLength(12).limits(limits).build(context)) {
                int baseline = allocations.get();
                assertThrows(IllegalArgumentException.class, () -> model.generation().hostSampling().limits(InferenceLimits.defaults()).maxNewTokens(3).build());
                try (var session = model.generation().hostSampling().maxNewTokens(2).sampling(s -> s.temperature(0)).build()) {
                    var plan = session.memoryPlan("a");
                    assertEquals(4608, plan.weightBytes()); assertEquals(768, plan.kvCacheBytes());
                    assertEquals(76, plan.prefillLogitsBytes()); assertEquals(76, plan.decodeLogitsBytes()); assertEquals(5452, plan.knownPayloadBytes());
                    assertEquals(baseline, allocations.get());
                    assertThrows(MemoryLimitException.class, () -> session.memoryPlan("abc"));
                    assertThrows(MemoryLimitException.class, () -> session.generate("abc"));
                    assertThrows(IllegalArgumentException.class, () -> session.generate("abcde"));
                    assertEquals(baseline, allocations.get()); context.ensureOpen();
                    assertFalse(session.generate("a").tokens().isEmpty());
                }
            }
            assertEquals(0, context.liveAllocations());
            try (var model = TextModel.builder().safetensors(fixture("tied-llama")).tokenizer(tokenizer).contextLength(12).build(context)) {
                int baseline = allocations.get();
                assertThrows(MemoryLimitException.class, () -> model.generation().hostSampling().maxNewTokens(1)
                        .limits(InferenceLimits.builder().maxKvCacheBytes(767).build()).build());
                assertEquals(baseline, allocations.get());
            }
        }
    }

    @Test void zeroGenerationNeedsNoCacheOrLogitsAndGenericAdaptersDoNotInventStorageFigures() throws Exception {
        try (var context = ExecutionContext.cpu(); var tokenizer = tiny(19);
             var model = TextModel.builder().safetensors(fixture("tied-llama")).tokenizer(tokenizer).contextLength(12).build(context);
             var session = model.generation().hostSampling().maxNewTokens(0)
                     .limits(InferenceLimits.builder().maxKvCacheBytes(0).maxLogitsBytes(0).maxNewTokens(0).build()).build()) {
            int baseline = context.liveAllocations(); var plan = session.memoryPlan("abc");
            assertEquals(0, plan.kvCacheBytes()); assertEquals(0, plan.prefillLogitsBytes()); assertEquals(4608, plan.knownPayloadBytes());
            assertTrue(session.generate("abc").tokens().isEmpty()); assertEquals(baseline, context.liveAllocations());
        }
        try (var tokenizer = TextGenerationSessionTest.tokenizer()) {
            var fake = new TextGenerationSessionTest.Fake(new int[]{97});
            assertThrows(UnsupportedOperationException.class, () -> TextGenerationSessionTest.session(fake, tokenizer)
                    .limits(InferenceLimits.builder().maxKvCacheBytes(100).build()).build());
            try (var session = TextGenerationSessionTest.session(fake, tokenizer).limits(InferenceLimits.builder().maxPromptTokens(1).build()).build()) {
                assertThrows(IllegalArgumentException.class, () -> session.generate("aa")); assertEquals(0, fake.opened);
                assertThrows(UnsupportedOperationException.class, () -> session.memoryPlan("a"));
            }
        }
    }

    @Test void tensorBoundaryAndArithmeticOverflowAreExplicitWithoutPoisoningHealthyContexts() {
        try (var context = ExecutionContext.cpu(new TensorAllocationLimit(8))) {
            assertEquals(8, context.maxTensorAllocationBytes()); assertEquals(8, context.tensorAllocationBytes(DType.FP32, 2));
            try (var a = context.tensor(new float[]{1, 2}, Shape.of(2)); var b = context.tensor(new boolean[8], Shape.of(8))) { assertEquals(2, context.liveAllocations()); }
            assertThrows(MemoryLimitException.class, () -> context.empty(DType.FP32, Shape.of(3))); context.ensureOpen();
            assertEquals(0, context.liveAllocations());
        }
        try (var context = ExecutionContext.cpu()) {
            var definition = CausalLanguageModel.builder().vocabularySize(16).modelWidth(8).blockCount(1).contextLength(32).attention(a -> a.queryHeads(2)).define();
            assertThrows(IllegalArgumentException.class, () -> InferenceMemoryPlan.plan(definition, Long.MAX_VALUE, context, InferenceOptions.defaults(), 1, 1));
        }
        assertThrows(IllegalArgumentException.class, () -> InferenceLimits.builder().maxImportTensorBytes((long) Integer.MAX_VALUE + 1).build());
        assertThrows(IllegalArgumentException.class, () -> InferenceLimits.builder().maxPromptTokens(-1).build());
    }

    @Test void aLateIntermediateTensorLimitClosesTheFailedRequestAndAllowsShorterReuse() throws Exception {
        try (var context = ExecutionContext.cpu(new TensorAllocationLimit(2048)); var tokenizer = tiny(16);
             var model = CausalLanguageModel.builder().vocabularySize(16).modelWidth(8).blockCount(1).contextLength(32)
                     .attention(a -> a.queryHeads(2)).feedForward(f -> f.hiddenWidth(32)).build(context, ParameterInitialization.ZEROS)) {
            model.training(false);
            try (var text = TextModel.builder().model(model).tokenizer(tokenizer).build();
                 var session = text.generation().hostSampling().sampling(s -> s.temperature(0)).maxNewTokens(1).build()) {
                int baseline = context.liveAllocations(); assertTrue(session.memoryPlan("a".repeat(24)).prefillLogitsBytes() < 2048);
                assertThrows(MemoryLimitException.class, () -> session.generate("a".repeat(24)));
                context.ensureOpen(); context.synchronize(); assertEquals(baseline, context.liveAllocations());
                assertEquals(1, session.generate("a").tokens().size());
            }
        }
    }

    @Test void anUnknownProviderCannotSilentlyIgnoreAFiniteTensorPolicy() {
        var closed = new AtomicInteger(); var cpu = BackendProviders.open("vectrix", "cpu");
        var unknown = (Backend) Proxy.newProxyInstance(Backend.class.getClassLoader(), new Class<?>[]{Backend.class}, (proxy, method, args) -> {
            if (method.getName().equals("configureTensorAllocationLimit")) { return InvocationHandler.invokeDefault(proxy, method, args); }
            if (method.getName().equals("close")) { closed.incrementAndGet(); }
            try { return method.invoke(cpu, args); } catch (InvocationTargetException error) { throw error.getCause(); }
        });
        assertThrows(UnsupportedOperationException.class, () -> ExecutionContext.create(unknown, new TensorAllocationLimit(16)));
        assertEquals(1, closed.get());
    }
}

package org.dynamisengine.nn.backend.gpu;

import java.lang.reflect.*;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.nn.backend.Backend;
import org.dynamisengine.nn.generation.GenerationSession;
import org.dynamisengine.nn.inference.TextModel;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tokenizers.BytePairTokenizer;
import org.dynamisengine.nn.transformer.InferenceOptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named = "nn.gpu.backend", matches = "METAL|VULKAN")
class GpuTextWorkflowHardwareTest {
    private static GpuDevice device() throws Exception {
        var provider = (GpuProvider) Class.forName(System.getProperty("nn.gpu.backend").equals("METAL")
                ? "org.dynamisengine.gpu.metal.MetalProvider" : "org.dynamisengine.gpu.vulkan.VulkanProvider").getConstructor().newInstance();
        assertFalse(provider.adapters().isEmpty());
        return provider.adapters().getFirst().open();
    }

    private static Path fixture() throws Exception {
        return Path.of(GpuTextWorkflowHardwareTest.class.getResource("/pretrained/gguf/q4/model.gguf").toURI());
    }

    private static BytePairTokenizer tokenizer() {
        int[] bytes = new int[256];
        Arrays.fill(bytes, -1);
        for (int i = 2; i < 48; i++) {
            bytes['a' + i - 2] = i;
        }
        return BytePairTokenizer.builder().byteTokenIds(bytes).specialToken(0, "<bos>").specialToken(1, "<eos>").bosTokenId(0).eosTokenId(1).build();
    }

    @Test
    void quantizedTextWorkflowKeepsLogitsOnDeviceAndCleansEveryPolicyAfterCancellation() throws Exception {
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        var floatDownloads = new AtomicInteger();
        var tokenDownloads = new AtomicInteger();
        var proxy = (Backend) Proxy.newProxyInstance(getClass().getClassLoader(), new Class<?>[]{Backend.class}, (ignored, method, args) -> {
            if (method.getName().equals("download")) {
                if (args[1] instanceof float[]) {
                    floatDownloads.incrementAndGet();
                }
                if (args[1] instanceof int[]) {
                    tokenDownloads.incrementAndGet();
                }
            }
            try {
                return method.invoke(backend, args);
            } catch (InvocationTargetException error) {
                throw error.getCause();
            }
        });
        try (var context = ExecutionContext.create(proxy); var tokenizer = tokenizer()) {
            try (var model = TextModel.builder().gguf(fixture()).tokenizer(tokenizer).contextLength(8).build(context)) {
                int baseline = context.liveAllocations();
                for (var policy : List.of(InferenceOptions.defaults(), InferenceOptions.pagedFp16(), InferenceOptions.pagedFp16().withRecordedDecode())) {
                    try (var generation = model.generation().providerSampling().inferenceOptions(policy).sampling(s -> s.temperature(0)).maxNewTokens(3).stopOnEos(false).build();
                         var executor = Executors.newSingleThreadExecutor()) {
                        int downloads = tokenDownloads.get();
                        var streamed = new StringBuilder();
                        var result = generation.generate("adb", chunk -> {
                            streamed.append(chunk.text());
                            return GenerationSession.Decision.CONTINUE;
                        });
                        assertEquals(3, result.tokens().size());
                        assertEquals(3, tokenDownloads.get() - downloads);
                        assertEquals(result.text(), streamed.toString());
                        assertEquals(tokenizer.decode(result.tokenIds()), result.text());
                        var cancelled = generation.generate("adb", chunk -> {
                            if (!chunk.terminal()) {
                                try {
                                    executor.submit(generation::cancel).get();
                                } catch (Exception error) {
                                    throw new AssertionError(error);
                                }
                            }
                            return GenerationSession.Decision.CONTINUE;
                        });
                        assertEquals(GenerationSession.StopReason.CANCELLED, cancelled.reason());
                        assertEquals(1, cancelled.tokens().size());
                        assertArrayEquals(result.tokenIds(), generation.generate("adb").tokenIds());
                    }
                    context.synchronize();
                    assertEquals(baseline, context.liveAllocations());
                    assertEquals(15, backend.liveInferenceResources());
                }
            }
            assertEquals(0, floatDownloads.get());
            context.synchronize();
            assertEquals(0, context.liveAllocations());
            assertEquals(0, backend.liveInferenceResources());
        }
    }

    @Test
    void badTokenizerAndUnsupportedSamplingFailBeforeAnyRequestAllocates() throws Exception {
        var backend = new GpuBackend(device(), GpuMode.THROUGHPUT);
        try (var context = ExecutionContext.create(backend); var wrong = BytePairTokenizer.builder().build(); var correct = tokenizer()) {
            assertThrows(IllegalArgumentException.class, () -> TextModel.builder().gguf(fixture()).tokenizer(wrong).contextLength(8).build(context));
            assertEquals(0, backend.liveInferenceResources());
            assertEquals(0, context.liveAllocations());
            try (var model = TextModel.builder().gguf(fixture()).tokenizer(correct).contextLength(8).build(context)) {
                int baseline = context.liveAllocations();
                assertThrows(UnsupportedOperationException.class, () -> model.generation().providerSampling().sampling(s -> s.repetitionPenalty(1.2f)).build());
                assertEquals(baseline, context.liveAllocations());
            }
            assertEquals(0, context.liveAllocations());
            assertEquals(0, backend.liveInferenceResources());
        }
    }
}

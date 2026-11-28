package org.dynamisengine.nn.inference;

import java.nio.file.*;
import java.io.IOException;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicInteger;

import org.dynamisengine.nn.pretrained.LlamaConfig;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tokenizers.*;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class TextModelTest {
    @TempDir
    Path temporary;

    private static Path fixture(String folder) throws Exception {
        return Path.of(TextModelTest.class.getResource("/pretrained/" + folder).toURI());
    }

    private static BytePairTokenizer tiny(int size) {
        int[] bytes = new int[256];
        Arrays.fill(bytes, -1);
        for (int i = 2; i < size; i++) {
            bytes['a' + i - 2] = i;
        }
        return BytePairTokenizer.builder().byteTokenIds(bytes).specialToken(0, "<bos>").specialToken(1, "<eos>").bosTokenId(0).eosTokenId(1).build();
    }

    private static int[] tinyBytes() {
        int[] ids = new int[256];
        Arrays.fill(ids, -1);
        for (int i = 2; i < 19; i++) {
            ids['a' + i - 2] = i;
        }
        return ids;
    }

    @Test
    void safetensorsWorkflowOwnsLoadedModelClosesSessionsAndBorrowsTokenizerAndContext() throws Exception {
        try (var context = ExecutionContext.cpu(); var tokenizer = tiny(19)) {
            var text = TextModel.builder().safetensors(fixture("tied-llama")).tokenizer(tokenizer).contextLength(12).build(context);
            var session = text.generation().hostSampling().sampling(s -> s.temperature(0)).maxNewTokens(3).build();
            var result = session.generate("abc");
            assertArrayEquals(tokenizer.encode("abc"), result.prompt().stream().mapToInt(Integer::intValue).toArray());
            assertEquals(tokenizer.decode(result.tokenIds()), result.text());
            var pending = text.generation();
            text.close();
            text.close();
            assertThrows(IllegalStateException.class, () -> session.generate("a"));
            assertThrows(IllegalStateException.class, () -> pending.hostSampling().build());
            assertEquals(0, context.liveAllocations());
            assertEquals(2, tokenizer.encode("a")[0]);
            context.ensureOpen();
        }
    }

    @Test
    void borrowedModelIsNotClosedOrSwitchedOutOfTrainingImplicitly() throws Exception {
        try (var context = ExecutionContext.cpu(); var tokenizer = tiny(19);
             var model = CausalLanguageModel.builder().vocabularySize(19).modelWidth(8).blockCount(1).contextLength(8)
                     .attention(a -> a.queryHeads(2)).build(context, ParameterInitialization.ZEROS)) {
            assertThrows(IllegalArgumentException.class, () -> TextModel.builder().model(model).tokenizer(tokenizer).build());
            assertTrue(model.isTraining());
            model.training(false);
            int allocations = context.liveAllocations();
            var text = TextModel.builder().model(model).tokenizer(tokenizer).build();
            try (var tape = context.gradientTape()) {
                assertThrows(IllegalStateException.class, () -> text.generation().hostSampling().build());
            }
            var session = text.generation().hostSampling().sampling(s -> s.temperature(0)).maxNewTokens(1).build();
            session.generate("a", chunk -> {
                assertThrows(IllegalStateException.class, text::close);
                return org.dynamisengine.nn.generation.GenerationSession.Decision.CONTINUE;
            });
            text.close();
            assertEquals(allocations, context.liveAllocations());
            assertEquals(19, model.definition().vocabularySize());
            var other = TextModel.builder().model(model).tokenizer(tokenizer).build();
            model.close();
            other.close(); // cleanup uses the borrowed context even if the model owner closed first
        }
    }

    @Test
    void mismatchedVocabularyControlsCapacityAndHashesFailBeforeModelAllocation() throws Exception {
        try (var context = ExecutionContext.cpu(); var wrongSize = tiny(18); var correct = tiny(19)) {
            assertThrows(IllegalArgumentException.class, () -> TextModel.builder().safetensors(fixture("tied-llama")).tokenizer(wrongSize).build(context));
            assertThrows(IllegalArgumentException.class, () -> TextModel.builder().safetensors(fixture("tied-llama")).tokenizer(correct).contextLength(33).build(context));
            Path tokenizer = temporary.resolve("tokenizer.json");
            Files.writeString(tokenizer, "{}");
            assertThrows(IOException.class, () -> TextModel.builder().safetensors(fixture("tied-llama")).tokenizer(tokenizer, TokenizerAssets.Options.noSpecialTokens())
                    .tokenizerSha256("0".repeat(64)).build(context));
            assertEquals(0, context.liveAllocations());
            var config = LlamaConfig.read(fixture("tied-llama").resolve("config.json"));
            var wrongControls = BytePairTokenizer.builder().byteTokenIds(tinyBytes()).specialToken(0, "<bos>").specialToken(1, "<eos>").bosTokenId(1).eosTokenId(0).build();
            assertThrows(IllegalArgumentException.class, () -> TokenizerCompatibility.validate(config, wrongControls));
            assertThrows(IllegalArgumentException.class, () -> TextModel.builder().safetensors(fixture("tied-llama")).gguf(fixture("gguf/float").resolve("model.gguf")).tokenizer(correct).build(context));
            assertEquals(0, context.liveAllocations());
        }
    }

    @Test
    void failedNumericalLoadDoesNotCloseBorrowedTokenizerAndLeavesNoWeights() throws Exception {
        var closes = new AtomicInteger();
        try (var context = ExecutionContext.cpu(); var delegate = tiny(48)) {
            var borrowed = new Tokenizer() {
                public Vocabulary vocabulary() {
                    return delegate.vocabulary();
                }

                public int[] encode(String text, EncodeOptions options) {
                    return delegate.encode(text, options);
                }

                public TokenDecoder newDecoder(DecodeOptions options) {
                    return delegate.newDecoder(options);
                }

                public void close() {
                    closes.incrementAndGet();
                }
            };
            assertThrows(UnsupportedOperationException.class, () -> TextModel.builder().gguf(fixture("gguf/q4").resolve("model.gguf")).tokenizer(borrowed).contextLength(8).build(context));
            assertEquals(0, closes.get());
            assertEquals(0, context.liveAllocations());
        }
    }
}

package org.dynamisengine.nn.inference;

import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

import org.dynamisengine.nn.generation.*;
import org.dynamisengine.nn.tokenizers.*;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class TextGenerationSessionTest {
    static BytePairTokenizer tokenizer() {
        return BytePairTokenizer.builder().specialToken(256, "<bos>").specialToken(257, "<eos>").bosTokenId(256).eosTokenId(257).build();
    }

    static int[] sequence(String text) {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        return java.util.stream.IntStream.concat(java.util.stream.IntStream.range(0, bytes.length)
                .map(i -> Byte.toUnsignedInt(bytes[i])), java.util.stream.IntStream.of(257)).toArray();
    }

    static TextGenerationSession.Builder session(Fake model, Tokenizer tokenizer) {
        return TextGenerationSession.builder().model(model).tokenizer(tokenizer).hostSampling().sampling(s -> s.temperature(0)).maxNewTokens(16);
    }

    @Test
    void unicodeStreamingCommitsTokensAndFlushesOnceWithExactResultText() {
        var model = new Fake(sequence("hi 😀"));
        var chunks = new ArrayList<TextGenerationSession.Chunk>();
        try (var tokenizer = tokenizer(); var session = session(model, tokenizer).build()) {
            var result = session.generate("a", chunk -> {
                if (!chunk.terminal()) {
                    assertEquals(chunk.index() + 2, model.length);
                }
                chunks.add(chunk);
                return GenerationSession.Decision.CONTINUE;
            });
            assertEquals("hi 😀", result.text());
            assertArrayEquals(sequence("hi 😀"), result.tokenIds());
            assertEquals(GenerationSession.StopReason.STOP_TOKEN, result.reason());
            assertEquals(result.text(), chunks.stream().map(TextGenerationSession.Chunk::text).reduce("", String::concat));
            assertEquals(1, chunks.stream().filter(TextGenerationSession.Chunk::terminal).count());
            assertEquals(-1, chunks.getLast().tokenId());
            assertEquals(result.tokens().size(), chunks.getLast().index());
            assertTrue(chunks.stream().anyMatch(c -> !c.terminal() && c.text().isEmpty()));
            assertEquals(1, model.closed);
            assertThrows(UnsupportedOperationException.class, () -> result.tokens().clear());
        }
    }

    @Test
    void cancellationAcrossThreadsFlushesIncompleteUtf8AndDoesNotLeakIntoReuse() throws Exception {
        var model = new Fake(sequence("😀"));
        try (var tokenizer = tokenizer(); var session = session(model, tokenizer).build(); var worker = Executors.newSingleThreadExecutor()) {
            var streamed = new StringBuilder();
            var result = session.generate("a", chunk -> {
                streamed.append(chunk.text());
                if (!chunk.terminal()) {
                    try {
                        worker.submit(session::cancel).get();
                    } catch (Exception error) {
                        throw new AssertionError(error);
                    }
                }
                return GenerationSession.Decision.CONTINUE;
            });
            assertEquals(GenerationSession.StopReason.CANCELLED, result.reason());
            assertEquals("�", result.text());
            assertEquals(result.text(), streamed.toString());
            assertEquals(1, result.tokens().size());
            assertEquals(1, model.closed);
            assertEquals("😀", session.generate("a").text());
            assertEquals(2, model.closed);
            worker.submit(session::cancel).get();
            var cancelled = session.generate("a");
            assertEquals(GenerationSession.StopReason.CANCELLED, cancelled.reason());
            assertEquals(2, model.opened);
            assertEquals("😀", session.generate("a").text());
            worker.submit(() -> assertThrows(IllegalStateException.class, () -> session.generate("a"))).get();
        }
    }

    @Test
    void terminalCallbackCancellationDoesNotCancelTheNextRequest() {
        var model = new Fake(sequence("ok"));
        try (var tokenizer = tokenizer(); var session = session(model, tokenizer).build()) {
            var first = session.generate("a", chunk -> {
                if (chunk.terminal()) {
                    session.cancel();
                    return GenerationSession.Decision.STOP;
                }
                return GenerationSession.Decision.CONTINUE;
            });
            assertEquals(GenerationSession.StopReason.STOP_TOKEN, first.reason());
            assertEquals("ok", session.generate("a").text());
        }
    }

    @Test
    void callbackStopAndExceptionsCloseCursorsAndAllowAnotherRequest() {
        var model = new Fake(sequence("hello"));
        var terminal = new AtomicInteger();
        try (var tokenizer = tokenizer(); var session = session(model, tokenizer).build()) {
            var stopped = session.generate("a", chunk -> {
                assertThrows(IllegalStateException.class, () -> session.generate("a"));
                assertThrows(IllegalStateException.class, session::close);
                if (chunk.terminal()) {
                    terminal.incrementAndGet();
                }
                return GenerationSession.Decision.STOP;
            });
            assertEquals("h", stopped.text());
            assertEquals(GenerationSession.StopReason.CALLBACK, stopped.reason());
            assertEquals(1, terminal.get());
            var failure = new IllegalArgumentException("listener failed");
            assertSame(failure, assertThrows(IllegalArgumentException.class, () -> session.generate("a", chunk -> {
                throw failure;
            })));
            assertEquals(2, model.closed);
            assertEquals("hello", session.generate("a").text());
            assertEquals(3, model.closed);
        }
    }

    @Test
    void preflightRejectsBadBudgetsMissingControlsAndVocabularyWithoutOpeningCaches() {
        var model = new Fake(sequence("a"));
        try (var tokenizer = tokenizer(); var session = session(model, tokenizer).maxNewTokens(4).build()) {
            assertThrows(IllegalArgumentException.class, () -> session.generate(""));
            assertThrows(IllegalArgumentException.class, () -> session.generate("x".repeat(61)));
            assertEquals(0, model.opened);
            assertThrows(IllegalStateException.class, () -> TextGenerationSession.builder().model(model).tokenizer(tokenizer).build());
            assertThrows(IllegalArgumentException.class, () -> session(model, tokenizer).providerSampling().build());
            assertThrows(IllegalArgumentException.class, () -> session(model, tokenizer).encodeOptions(EncodeOptions.plain().allowSpecial("<missing>")).build());
        }
        try (var raw = BytePairTokenizer.builder().build()) {
            assertThrows(IllegalArgumentException.class, () -> session(model, raw).build());
            var bytesOnly = new Fake(256, new int[]{1});
            assertThrows(IllegalArgumentException.class, () -> session(bytesOnly, raw).encodeOptions(EncodeOptions.plain().withBos()).build());
        }
    }

    @Test
    void bosEosMinimumAndDecodeOptionsAreExplicitAndBuilderChangesDoNotMutateSessions() {
        var model = new Fake(new int[]{257});
        try (var tokenizer = tokenizer()) {
            var builder = session(model, tokenizer).encodeOptions(EncodeOptions.plain().withBos()).maxNewTokens(4).minNewTokens(2).decodeOptions(new DecodeOptions(false));
            try (var first = builder.build()) {
                builder.maxNewTokens(0).minNewTokens(0).encodeOptions(EncodeOptions.plain());
                var result = first.generate("");
                assertEquals(List.of(256), result.prompt());
                assertEquals(3, result.tokens().size());
                assertEquals(257, result.tokens().getLast());
                assertTrue(result.text().endsWith("<eos>"));
            }
            try (var zero = builder.build()) {
                assertEquals(GenerationSession.StopReason.MAX_NEW_TOKENS, zero.generate("a").reason());
                assertEquals(1, model.opened);
            }
        }
    }

    static final class Fake implements AutoregressiveModel {
        private final int vocabulary;
        private final int[] output;
        int opened, closed, length;

        Fake(int[] output) {
            this(258, output);
        }

        Fake(int vocabulary, int[] output) {
            this.vocabulary = vocabulary;
            this.output = output;
        }

        public int vocabularySize() {
            return vocabulary;
        }

        public int contextLength() {
            return 64;
        }

        public Cursor openSession() {
            opened++;
            length = 0;
            return new Cursor() {
                int step;

                public int length() {
                    return length;
                }

                public float[] prefill(int[] ids) {
                    length += ids.length;
                    return logits();
                }

                public float[] decode(int id) {
                    length++;
                    step++;
                    return logits();
                }

                private float[] logits() {
                    float[] values = new float[vocabulary];
                    Arrays.fill(values, -10);
                    values[output[Math.min(step, output.length - 1)]] = 10;
                    return values;
                }

                public void close() {
                    closed++;
                }
            };
        }
    }
}

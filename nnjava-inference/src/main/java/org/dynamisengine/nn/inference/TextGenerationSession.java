package org.dynamisengine.nn.inference;

import java.util.*;
import java.util.function.Consumer;
import java.util.function.Supplier;

import org.dynamisengine.nn.generation.*;
import org.dynamisengine.nn.tokenizers.*;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.dynamisengine.nn.transformer.InferenceOptions;

/**
 * Reusable text requests with fresh caches/UTF-8 decoders. Borrows the tokenizer and model.
 */
public final class TextGenerationSession implements AutoCloseable {
    private final Thread owner = Thread.currentThread();
    private final Tokenizer tokenizer;
    private final EncodeOptions encode;
    private final DecodeOptions decode;
    private final GenerationConfig configuration;
    private final InferenceLimits limits;
    private final CausalLanguageModel causal;
    private final InferenceOptions inference;
    private final int capacity;
    private final Supplier<Runner> runners;
    private final Object cancellation = new Object();
    private final Runnable ownerGuard;
    private final Consumer<TextGenerationSession> release;
    private Runner active;
    private boolean cancelled;
    private boolean closed, running;

    private TextGenerationSession(Builder builder, GenerationConfig configuration, Supplier<Runner> runners, InferenceLimits limits, int capacity) {
        tokenizer = builder.tokenizer;
        encode = builder.encode;
        decode = builder.decode;
        this.configuration = configuration;
        this.runners = runners;
        this.limits = limits; this.capacity = capacity; causal = builder.causal; inference = builder.inference;
        ownerGuard = builder.ownerGuard;
        release = builder.release;
    }

    public static Builder builder() {
        return new Builder();
    }

    public GenerationConfig configuration() {
        ensureOpen();
        return configuration;
    }
    public InferenceLimits limits() { ensureOpen(); return limits; }
    /** Tokenizes and checks the request without opening a cursor or allocating tensors. */
    public InferenceMemoryPlan memoryPlan(String prompt) {
        ensureOpen();
        if (causal == null) { throw new UnsupportedOperationException("Storage planning requires a CausalLanguageModel"); }
        int[] ids = tokenizer.encode(Objects.requireNonNull(prompt), encode);
        validateRequest(ids);
        return InferenceMemoryPlan.forModel(causal, inference, ids.length, configuration.maxNewTokens());
    }
    private void validateRequest(int[] ids) {
        if (ids.length == 0 || (long) ids.length + configuration.maxNewTokens() > capacity) {
            throw new IllegalArgumentException("Nonempty prompt plus generation budget must fit context capacity=" + capacity);
        }
        InferenceLimits.checkTokens("prompt", ids.length, limits.maxPromptTokens());
        if (causal != null) { limits.validate(InferenceMemoryPlan.forModel(causal, inference, ids.length, configuration.maxNewTokens())); }
    }

    /**
     * The only cross-thread operation; observed between completed prefill/decode calls.
     */
    public void cancel() {
        synchronized (cancellation) {
            cancelled = true;
            if (active != null) {
                active.cancel();
            }
        }
    }

    public Result generate(String prompt) {
        return generate(prompt, chunk -> GenerationSession.Decision.CONTINUE);
    }

    public Result generate(String prompt, Listener listener) {
        ensureOpen();
        Objects.requireNonNull(prompt);
        Objects.requireNonNull(listener);
        if (running) {
            throw new IllegalStateException("Text callbacks cannot reenter generation");
        }
        running = true;
        long started = System.nanoTime();
        try {
            int[] ids = tokenizer.encode(prompt, encode);
            validateRequest(ids);
            var text = new StringBuilder();
            try (var runner = runners.get(); var decoder = tokenizer.newDecoder(decode)) {
                synchronized (cancellation) {
                    active = runner;
                    if (cancelled) {
                        runner.cancel();
                    }
                }
                var result = runner.generate(ids, (id, index) -> {
                    String delta = decoder.accept(id);
                    text.append(delta);
                    return Objects.requireNonNull(listener.onChunk(new Chunk(id, index, delta, false)), "text listener decision");
                });
                String tail = decoder.finish();
                text.append(tail);
                // Generation is complete: a terminal callback's decision cannot change its stop reason.
                Objects.requireNonNull(listener.onChunk(new Chunk(-1, result.tokens.size(), tail, true)), "terminal listener decision");
                return new Result(Arrays.stream(ids).boxed().toList(), result.tokens, text.toString(), result.reason, System.nanoTime() - started);
            }
        } finally {
            synchronized (cancellation) {
                active = null;
                cancelled = false;
            }
            running = false;
        }
    }

    boolean isRunning() {
        return running;
    }

    private void ensureOpen() {
        checkThread();
        if (closed) {
            throw new IllegalStateException("Text generation session is closed");
        }
        ownerGuard.run();
    }

    private void checkThread() {
        if (Thread.currentThread() != owner) {
            throw new IllegalStateException("Text generation is thread-confined");
        }
    }

    @Override
    public void close() {
        checkThread();
        if (!closed) {
            if (running) {
                throw new IllegalStateException("Cannot close a running text session; cancel instead");
            }
            closed = true;
            release.accept(this);
        }
    }

    @FunctionalInterface
    public interface Listener {
        GenerationSession.Decision onChunk(Chunk chunk);
    }

    @FunctionalInterface
    private interface TokenListener {
        GenerationSession.Decision onToken(int id, int index);
    }

    private interface Runner extends AutoCloseable {
        Tokens generate(int[] prompt, TokenListener listener);

        void cancel();

        @Override
        void close();
    }

    /**
     * Terminal chunks have tokenId=-1 and index=generated count, and carry any final UTF-8 replacement.
     */
    public record Chunk(int tokenId, int index, String text, boolean terminal) {
    }

    public record Result(List<Integer> prompt, List<Integer> tokens, String text, GenerationSession.StopReason reason,
                         long totalNanos) {
        public Result {
            prompt = List.copyOf(prompt);
            tokens = List.copyOf(tokens);
            Objects.requireNonNull(text);
            Objects.requireNonNull(reason);
        }

        public int[] tokenIds() {
            return tokens.stream().mapToInt(Integer::intValue).toArray();
        }
    }

    private record Tokens(List<Integer> tokens, GenerationSession.StopReason reason) {
    }

    public static final class Builder {
        private final GenerationSession.Builder settings = GenerationSession.builder();
        private CausalLanguageModel causal;
        private AutoregressiveModel hostModel;
        private TensorAutoregressiveModel tensorModel;
        private Tokenizer tokenizer;
        private Boolean providerSampling;
        private InferenceOptions inference = InferenceOptions.defaults();
        private EncodeOptions encode = EncodeOptions.plain();
        private DecodeOptions decode = DecodeOptions.defaults();
        private boolean stopOnEos = true;
        private Runnable ownerGuard = () -> {
        };
        private Consumer<TextGenerationSession> register = session -> {
        }, release = session -> {
        };
        private List<Integer> checkpointEos = List.of();
        private InferenceLimits requestedLimits = InferenceLimits.defaults(), ownerLimits = InferenceLimits.defaults();
        public Builder limits(InferenceLimits value) { requestedLimits = Objects.requireNonNull(value); return this; }

        private Builder() {
        }

        public Builder model(CausalLanguageModel value) {
            causal = Objects.requireNonNull(value);
            return this;
        }

        /**
         * Explicit host-logit adapter; token generation does not take ownership.
         */
        public Builder model(AutoregressiveModel value) {
            hostModel = Objects.requireNonNull(value);
            return this;
        }

        /**
         * Explicit tensor-logit adapter; token generation does not take ownership.
         */
        public Builder model(TensorAutoregressiveModel value) {
            tensorModel = Objects.requireNonNull(value);
            return this;
        }

        public Builder tokenizer(Tokenizer value) {
            tokenizer = Objects.requireNonNull(value);
            return this;
        }

        /**
         * Host sampling intentionally reads logits; it is never an automatic provider fallback.
         */
        public Builder hostSampling() {
            providerSampling = false;
            return this;
        }

        public Builder providerSampling() {
            providerSampling = true;
            return this;
        }

        public Builder inferenceOptions(InferenceOptions value) {
            inference = Objects.requireNonNull(value);
            return this;
        }

        public Builder encodeOptions(EncodeOptions value) {
            encode = Objects.requireNonNull(value);
            return this;
        }

        public Builder decodeOptions(DecodeOptions value) {
            decode = Objects.requireNonNull(value);
            return this;
        }

        public Builder stopOnEos(boolean value) {
            stopOnEos = value;
            return this;
        }

        public Builder maxNewTokens(int value) {
            settings.maxNewTokens(value);
            return this;
        }

        public Builder minNewTokens(int value) {
            settings.minNewTokens(value);
            return this;
        }

        public Builder stopTokenIds(int... ids) {
            settings.stopTokenIds(ids);
            return this;
        }

        public Builder stopSequence(int... ids) {
            settings.stopSequence(ids);
            return this;
        }

        public Builder sampling(Consumer<SamplingParameters.Builder> value) {
            settings.sampling(value);
            return this;
        }

        public Builder configuration(GenerationConfig value) {
            settings.configuration(value);
            return this;
        }

        Builder owner(Runnable guard, Consumer<TextGenerationSession> register, Consumer<TextGenerationSession> release, List<Integer> eos, InferenceLimits limits) {
            ownerGuard = guard;
            this.register = register;
            this.release = release;
            checkpointEos = List.copyOf(eos);
            ownerLimits = limits;
            return this;
        }

        public TextGenerationSession build() {
            ownerGuard.run();
            Objects.requireNonNull(tokenizer, "tokenizer");
            if ((causal == null ? 0 : 1) + (hostModel == null ? 0 : 1) + (tensorModel == null ? 0 : 1) != 1) {
                throw new IllegalArgumentException("Choose exactly one text-generation model");
            }
            if (providerSampling == null) {
                throw new IllegalStateException("Choose hostSampling() or providerSampling() explicitly");
            }
            if (causal != null) {
                causal.executionContext().ensureOpen();
                if (causal.isTraining() || causal.executionContext().activeTape() != null) {
                    throw new IllegalStateException("Text generation requires evaluation mode outside a gradient tape");
                }
                TokenizerCompatibility.validate(causal.definition().vocabularySize(), tokenizer);
            } else {
                TokenizerCompatibility.validate(hostModel != null ? hostModel.vocabularySize() : tensorModel.vocabularySize(), tokenizer);
                if (hostModel != null && providerSampling || tensorModel != null && !providerSampling) {
                    throw new IllegalArgumentException("Sampling location must match the supplied host/tensor adapter");
                }
                if (!inference.equals(InferenceOptions.defaults())) {
                    throw new IllegalArgumentException("Configure inference options on the supplied adapter");
                }
            }
            if (encode.addBos() && tokenizer.vocabulary().bosTokenId().isEmpty()
                    || encode.addEos() && tokenizer.vocabulary().eosTokenId().isEmpty()
                    || !tokenizer.vocabulary().specialTokens().keySet().containsAll(encode.allowedSpecial())) {
                throw new IllegalArgumentException("Prompt options refer to unconfigured tokenizer special tokens");
            }
            GenerationConfig base = settings.define();
            var stops = new LinkedHashSet<>(base.stopTokenIds());
            if (stopOnEos) {
                if (!checkpointEos.isEmpty()) {
                    stops.addAll(checkpointEos);
                } else {
                    tokenizer.vocabulary().eosTokenId().ifPresent(stops::add);
                }
            }
            var config = new GenerationConfig(base.sampling(), base.maxNewTokens(), base.minNewTokens(), stops, base.stopSequences());
            Supplier<Runner> runners;
            if (providerSampling) {
                var model = causal != null ? CausalModels.adaptDevice(causal, inference) : tensorModel;
                runners = () -> {
                    var session = DeviceGenerationSession.builder().model(model).configuration(config).build();
                    return new Runner() {
                        public Tokens generate(int[] prompt, TokenListener listener) {
                            var result = session.generate(prompt, token -> listener.onToken(token.tokenId(), token.index()));
                            return new Tokens(Arrays.stream(result.tokenIds()).boxed().toList(), result.reason());
                        }

                        public void cancel() {
                            session.cancel();
                        }

                        public void close() {
                            session.close();
                        }
                    };
                };
            } else {
                var model = causal != null ? CausalModels.adapt(causal, inference) : hostModel;
                runners = () -> {
                    var session = GenerationSession.builder().model(model).configuration(config).build();
                    return new Runner() {
                        public Tokens generate(int[] prompt, TokenListener listener) {
                            var result = session.generate(prompt, token -> listener.onToken(token.tokenId(), token.index()));
                            return new Tokens(Arrays.stream(result.tokenIds()).boxed().toList(), result.reason());
                        }

                        public void cancel() {
                            session.cancel();
                        }

                        public void close() {
                            session.close();
                        }
                    };
                };
            }
            try (var preflight = runners.get()) { /* Validate sampling without opening an inference cursor. */ }
            var limits = ownerLimits.intersect(requestedLimits);
            int capacity = causal != null ? causal.definition().contextLength() : hostModel != null ? hostModel.contextLength() : tensorModel.contextLength();
            InferenceLimits.checkTokens("context", capacity, limits.maxContextTokens());
            InferenceLimits.checkTokens("generation", config.maxNewTokens(), limits.maxNewTokens());
            if (config.maxNewTokens() > capacity) { throw new IllegalArgumentException("Generation budget exceeds context capacity=" + capacity); }
            if (causal != null) { limits.validate(InferenceMemoryPlan.forModel(causal, inference, 0, config.maxNewTokens())); }
            else if (limits.maxWeightBytes() != Long.MAX_VALUE || limits.maxKvCacheBytes() != Long.MAX_VALUE || limits.maxLogitsBytes() != Long.MAX_VALUE) {
                throw new UnsupportedOperationException("Storage budgets require a CausalLanguageModel; a generic adapter exposes no weight/cache allocation contract");
            }
            var session = new TextGenerationSession(this, config, runners, limits, capacity);
            try {
                register.accept(session);
                return session;
            } catch (RuntimeException | Error failure) {
                session.close();
                throw failure;
            }
        }
    }
}

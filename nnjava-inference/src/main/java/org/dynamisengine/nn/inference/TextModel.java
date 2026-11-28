package org.dynamisengine.nn.inference;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.*;

import org.dynamisengine.nn.pretrained.*;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tokenizers.*;
import org.dynamisengine.nn.transformer.CausalLanguageModel;

/**
 * Local text model. Owns resources loaded from paths, borrows supplied resources and always borrows the context.
 */
public final class TextModel implements AutoCloseable {
    private final CausalLanguageModel model;
    private final ExecutionContext context;
    private final Tokenizer tokenizer;
    private final boolean ownsModel, ownsTokenizer;
    private final List<Integer> eos;
    private final InferenceLimits limits;
    private final Set<TextGenerationSession> sessions = new LinkedHashSet<>();
    private boolean closed;

    private TextModel(CausalLanguageModel model, Tokenizer tokenizer, boolean ownsModel, boolean ownsTokenizer, List<Integer> eos, InferenceLimits limits) {
        this.model = model;
        context = model.executionContext();
        this.tokenizer = tokenizer;
        this.ownsModel = ownsModel;
        this.ownsTokenizer = ownsTokenizer;
        this.eos = List.copyOf(eos);
        this.limits = limits;
    }

    public static Builder builder() {
        return new Builder();
    }

    /**
     * Borrowed model and tokenizer remain valid only while their respective owners are open.
     */
    public CausalLanguageModel model() {
        ensureOpen();
        return model;
    }

    public Tokenizer tokenizer() {
        ensureOpen();
        return tokenizer;
    }

    public TextGenerationSession.Builder generation() {
        ensureOpen();
        return TextGenerationSession.builder().model(model).tokenizer(tokenizer)
                .owner(this::ensureOpen, session -> {
                    ensureOpen();
                    sessions.add(session);
                }, sessions::remove, eos, limits);
    }
    public InferenceLimits limits() { ensureOpen(); return limits; }

    private void ensureOpen() {
        context.ensureOpen();
        if (closed) {
            throw new IllegalStateException("Text model is closed");
        }
    }

    @Override
    public void close() {
        context.checkThread();
        if (closed) {
            return;
        }
        if (sessions.stream().anyMatch(TextGenerationSession::isRunning)) {
            throw new IllegalStateException("Cannot close a text model during generation; cancel the session");
        }
        closed = true;
        RuntimeException failure = null;
        var resources = new ArrayList<AutoCloseable>(sessions);
        if (ownsModel) {
            resources.add(model);
        }
        if (ownsTokenizer) {
            resources.add(tokenizer);
        }
        for (var resource : resources) {
            try {
                resource.close();
            } catch (Exception error) {
                if (failure == null) {
                    failure = new IllegalStateException("Text model cleanup failed", error);
                } else {
                    failure.addSuppressed(error);
                }
            }
        }
        if (failure != null) {
            throw failure;
        }
    }

    public static final class Builder {
        private CausalLanguageModel model;
        private Path safetensors, gguf, tokenizerPath;
        private Tokenizer tokenizer;
        private TokenizerAssets.Options tokenizerOptions;
        private String tokenizerHash;
        private int capacity;
        private InferenceLimits limits = InferenceLimits.defaults();
        public Builder limits(InferenceLimits value) { limits = Objects.requireNonNull(value); return this; }

        private Builder() {
        }

        private static String sha256(Path path) throws IOException {
            try {
                var digest = MessageDigest.getInstance("SHA-256");
                try (var stream = Files.newInputStream(path)) {
                    byte[] bytes = new byte[65536];
                    int n;
                    while ((n = stream.read(bytes)) != -1) {
                        digest.update(bytes, 0, n);
                    }
                }
                return HexFormat.of().formatHex(digest.digest());
            } catch (java.security.NoSuchAlgorithmException impossible) {
                throw new AssertionError(impossible);
            }
        }

        public Builder model(CausalLanguageModel value) {
            model = Objects.requireNonNull(value);
            return this;
        }

        public Builder safetensors(Path directory) {
            safetensors = Objects.requireNonNull(directory);
            return this;
        }

        public Builder gguf(Path path) {
            gguf = Objects.requireNonNull(path);
            return this;
        }

        public Builder contextLength(int value) {
            if (value < 1) {
                throw new IllegalArgumentException("Positive context length required");
            }
            capacity = value;
            return this;
        }

        public Builder tokenizer(Tokenizer value) {
            tokenizer = Objects.requireNonNull(value);
            return this;
        }

        public Builder tokenizer(Path path, TokenizerAssets.Options options) {
            tokenizerPath = Objects.requireNonNull(path);
            tokenizerOptions = Objects.requireNonNull(options);
            return this;
        }

        /**
         * Optional caller-pinned file identity, checked before parsing or allocating model weights.
         */
        public Builder tokenizerSha256(String value) {
            if (value == null || !value.matches("[0-9a-fA-F]{64}")) {
                throw new IllegalArgumentException("Expected tokenizer SHA-256");
            }
            tokenizerHash = value.toLowerCase(Locale.ROOT);
            return this;
        }

        public TextModel build() throws IOException {
            if (model == null) {
                throw new IllegalStateException("Supply an execution context when loading a checkpoint");
            }
            return build(model.executionContext());
        }

        public TextModel build(ExecutionContext context) throws IOException {
            Objects.requireNonNull(context).ensureOpen();
            if (context.activeTape() != null) {
                throw new IllegalStateException("Construct text models outside a gradient tape");
            }
            if ((model == null ? 0 : 1) + (safetensors == null ? 0 : 1) + (gguf == null ? 0 : 1) != 1
                    || (tokenizer == null ? 0 : 1) + (tokenizerPath == null ? 0 : 1) != 1) {
                throw new IllegalArgumentException("Choose exactly one model source and one tokenizer source");
            }
            if (tokenizerHash != null && tokenizerPath == null) {
                throw new IllegalArgumentException("A tokenizer hash requires a tokenizer file");
            }
            if (model != null && (model.executionContext() != context || model.isTraining()
                    || capacity != 0 && capacity != model.definition().contextLength())) {
                throw new IllegalArgumentException("Borrowed model must be in evaluation mode, use this context and retain its defined capacity");
            }
            LlamaCheckpoint hf = safetensors == null ? null : LlamaCheckpoint.open(safetensors);
            GgufLlamaCheckpoint quantized = gguf == null ? null : GgufLlamaCheckpoint.open(gguf);
            LlamaConfig config = hf != null ? hf.configuration() : quantized != null ? quantized.configuration() : null;
            int limit = capacity == 0 ? (config == null ? model.definition().contextLength() : config.contextLength()) : capacity;
            InferenceLimits.checkTokens("context", limit, limits.maxContextTokens());
            if (config != null) {
                config.definition(limit);
            } // capacity preflight before opening tokenizer or weights
            if (tokenizerHash != null && !sha256(tokenizerPath).equals(tokenizerHash)) {
                throw new IOException("Tokenizer SHA-256 mismatch");
            }
            Tokenizer selected = tokenizer == null ? TokenizerAssets.huggingFace(tokenizerPath, tokenizerOptions) : tokenizer;
            CausalLanguageModel loaded = null;
            try {
                if (config != null) {
                    TokenizerCompatibility.validate(config, selected);
                } else {
                    TokenizerCompatibility.validate(model.definition().vocabularySize(), selected);
                }
                if (model == null) {
                    var plan = hf != null ? hf.storagePlan() : quantized.storagePlan();
                    plan.validate(context, limits.weightLoadLimits());
                } else {
                    org.dynamisengine.nn.runtime.MemoryLimitException.requireWithin("unique weight payload", model.weightStorageBytes(), limits.maxWeightBytes());
                }
                loaded = model != null ? model : hf != null ? hf.load(context, limit, limits.weightLoadLimits()) : quantized.load(context, limit, limits.weightLoadLimits());
                if (model == null) {
                    loaded.training(false);
                }
                var stops = config == null || config.eosTokenIds().isEmpty()
                        ? selected.vocabulary().eosTokenId().stream().boxed().toList() : config.eosTokenIds();
                return new TextModel(loaded, selected, model == null, tokenizer == null, stops, limits);
            } catch (RuntimeException | Error | IOException failure) {
                if (model == null && loaded != null) {
                    try {
                        loaded.close();
                    } catch (RuntimeException cleanup) {
                        failure.addSuppressed(cleanup);
                    }
                }
                if (tokenizer == null) {
                    try {
                        selected.close();
                    } catch (RuntimeException cleanup) {
                        failure.addSuppressed(cleanup);
                    }
                }
                throw failure;
            }
        }
    }
}

package org.dynamisengine.nn.inference;

import org.dynamisengine.nn.pretrained.WeightLoadLimits;
import org.dynamisengine.nn.runtime.MemoryLimitException;

/**
 * Independent admission limits for known payloads. Does not claim an aggregate CPU heap/GPU memory cap.
 */
public record InferenceLimits(long maxWeightBytes, long maxKvCacheBytes, long maxLogitsBytes,
                              long maxImportTensorBytes, int maxContextTokens, int maxPromptTokens, int maxNewTokens) {
    public InferenceLimits {
        if (maxWeightBytes < 0 || maxKvCacheBytes < 0 || maxLogitsBytes < 0 || maxImportTensorBytes < 0
                || maxImportTensorBytes > Integer.MAX_VALUE || maxContextTokens < 1 || maxPromptTokens < 0 || maxNewTokens < 0) {
            throw new IllegalArgumentException("Invalid inference byte/token limits");
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    public static InferenceLimits defaults() {
        return builder().build();
    }

    static void checkTokens(String component, int requested, int limit) {
        if (requested > limit) {
            throw new IllegalArgumentException(component + " requires " + requested + " tokens; limit is " + limit);
        }
    }

    public WeightLoadLimits weightLoadLimits() {
        return new WeightLoadLimits(maxWeightBytes, maxImportTensorBytes);
    }

    public InferenceLimits intersect(InferenceLimits other) {
        return new InferenceLimits(Math.min(maxWeightBytes, other.maxWeightBytes), Math.min(maxKvCacheBytes, other.maxKvCacheBytes),
                Math.min(maxLogitsBytes, other.maxLogitsBytes), Math.min(maxImportTensorBytes, other.maxImportTensorBytes),
                Math.min(maxContextTokens, other.maxContextTokens), Math.min(maxPromptTokens, other.maxPromptTokens), Math.min(maxNewTokens, other.maxNewTokens));
    }

    public void validate(InferenceMemoryPlan plan) {
        checkTokens("context", plan.contextTokens(), maxContextTokens);
        checkTokens("prompt", plan.promptTokens(), maxPromptTokens);
        checkTokens("generation", plan.maxNewTokens(), maxNewTokens);
        MemoryLimitException.requireWithin("unique weight payload", plan.weightBytes(), maxWeightBytes);
        MemoryLimitException.requireWithin("KV cache payload", plan.kvCacheBytes(), maxKvCacheBytes);
        MemoryLimitException.requireWithin("prefill logits", plan.prefillLogitsBytes(), maxLogitsBytes);
        MemoryLimitException.requireWithin("decode logits", plan.decodeLogitsBytes(), maxLogitsBytes);
    }

    public static final class Builder {
        private long weights = Long.MAX_VALUE, cache = Long.MAX_VALUE, logits = Long.MAX_VALUE, imported = 256L * 1024 * 1024;
        private int context = Integer.MAX_VALUE, prompt = Integer.MAX_VALUE, generated = Integer.MAX_VALUE;

        private Builder() {
        }

        public Builder maxWeightBytes(long value) {
            weights = value;
            return this;
        }

        public Builder maxKvCacheBytes(long value) {
            cache = value;
            return this;
        }

        public Builder maxLogitsBytes(long value) {
            logits = value;
            return this;
        }

        public Builder maxImportTensorBytes(long value) {
            imported = value;
            return this;
        }

        public Builder maxContextTokens(int value) {
            context = value;
            return this;
        }

        public Builder maxPromptTokens(int value) {
            prompt = value;
            return this;
        }

        public Builder maxNewTokens(int value) {
            generated = value;
            return this;
        }

        public InferenceLimits build() {
            return new InferenceLimits(weights, cache, logits, imported, context, prompt, generated);
        }
    }
}

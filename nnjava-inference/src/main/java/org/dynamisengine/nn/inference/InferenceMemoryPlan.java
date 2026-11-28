package org.dynamisengine.nn.inference;

import org.dynamisengine.nn.backend.PagedAttentionState;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.runtime.MemoryLimitException;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.dynamisengine.nn.transformer.InferenceOptions;

/**
 * Known payloads for batch-one causal generation. Excludes workspace, driver pools, recording and host staging.
 */
public record InferenceMemoryPlan(long weightBytes, long kvCacheBytes, long prefillLogitsBytes, long decodeLogitsBytes,
                                  int contextTokens, int allocatedCacheTokens, int promptTokens, int maxNewTokens) {
    public InferenceMemoryPlan {
        if (weightBytes < 0 || kvCacheBytes < 0 || prefillLogitsBytes < 0 || decodeLogitsBytes < 0
                || contextTokens < 1 || allocatedCacheTokens < 0 || promptTokens < 0 || maxNewTokens < 0) {
            throw new IllegalArgumentException("Invalid inference memory plan");
        }
    }
    /** Plans before model loading; obtain unique weightBytes from the checkpoint's storage plan. */
    public static InferenceMemoryPlan forDefinition(CausalLanguageModel.Definition definition, long weightBytes, ExecutionContext context,
                                                    InferenceOptions options, int promptTokens, int maxNewTokens) {
        return plan(java.util.Objects.requireNonNull(definition), weightBytes, java.util.Objects.requireNonNull(context),
                java.util.Objects.requireNonNull(options), promptTokens, maxNewTokens);
    }
    public static InferenceMemoryPlan forModel(CausalLanguageModel model, InferenceOptions options, int prompt, int generated) {
        return plan(model.definition(), model.weightStorageBytes(), model.executionContext(), options, prompt, generated);
    }

    static InferenceMemoryPlan plan(CausalLanguageModel.Definition definition, long weights, ExecutionContext context,
                                    InferenceOptions options, int prompt, int generated) {
        context.ensureOpen();
        if (weights < 0 || prompt < 0 || generated < 0 || (long) prompt + generated > definition.contextLength()) {
            throw new IllegalArgumentException("Prompt plus generation budget must fit context capacity=" + definition.contextLength());
        }
        var attention = definition.block().attention();
        int dim = definition.modelWidth() / attention.heads();
        boolean paged = options.cachePrecision() == InferenceOptions.CachePrecision.FP16_PAGED;
        try {
            if (paged) {
                var dimensions = new PagedAttentionState.Config(definition.blockCount(), attention.heads(), attention.kvHeads(), dim, definition.contextLength(), options.pageSize());
                if (!context.supportsPagedAttention(dimensions) || options.recordDecode() && !context.supportsCommandRecording()) {
                    throw new UnsupportedOperationException("Provider cannot execute the requested paged/recorded inference policy");
                }
            }
            int capacity = paged ? Math.multiplyExact(Math.ceilDiv(definition.contextLength(), options.pageSize()), options.pageSize()) : definition.contextLength();
            if (generated == 0) {
                return new InferenceMemoryPlan(weights, 0, 0, 0, definition.contextLength(), 0, prompt, 0);
            }
            long perLayer = Math.multiplyExact(Math.multiplyExact((long) attention.kvHeads(), capacity), dim);
            if (!paged && perLayer > context.maxElements(DType.FP32)) {
                throw new IllegalArgumentException("KV tensor exceeds provider element limit");
            }
            long pool = Math.multiplyExact(perLayer, paged ? 2 : 4);
            if (!paged) {
                MemoryLimitException.requireWithin("KV tensor allocation", context.tensorAllocationBytes(DType.FP32, perLayer), context.maxTensorAllocationBytes());
            }
            long cache = Math.multiplyExact(Math.multiplyExact(pool, 2), definition.blockCount());
            long prefillElements = Math.multiplyExact((long) prompt, definition.vocabularySize());
            if (prefillElements > context.maxElements(DType.FP32)) {
                throw new IllegalArgumentException("Prefill logits exceed provider element limit");
            }
            long prefill = context.tensorAllocationBytes(DType.FP32, prefillElements);
            long decode = context.tensorAllocationBytes(DType.FP32, definition.vocabularySize());
            MemoryLimitException.requireWithin("prefill logit tensor allocation", prefill, context.maxTensorAllocationBytes());
            MemoryLimitException.requireWithin("decode logit tensor allocation", decode, context.maxTensorAllocationBytes());
            Math.addExact(Math.addExact(weights, cache), Math.max(prefill, decode));
            return new InferenceMemoryPlan(weights, cache, prefill, decode, definition.contextLength(), capacity, prompt, generated);
        } catch (ArithmeticException failure) {
            throw new IllegalArgumentException("Inference storage geometry overflows a 64-bit byte count", failure);
        }
    }

    /**
     * Persistent weights/cache plus one largest output; a lower bound, not a total peak-memory estimate.
     */
    public long knownPayloadBytes() {
        return Math.addExact(Math.addExact(weightBytes, kvCacheBytes), Math.max(prefillLogitsBytes, decodeLogitsBytes));
    }
}

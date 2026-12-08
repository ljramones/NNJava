package org.dynamisengine.nn.pretrained;

import org.dynamisengine.nn.backend.QuantizedWeightState;
import org.dynamisengine.nn.formats.TensorDescriptor;
import org.dynamisengine.nn.formats.TensorFile;
import org.dynamisengine.nn.formats.TensorType;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.runtime.MemoryLimitException;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.Shape;

import java.util.*;

/**
 * Immutable checked metadata, independent of the source mapping's lifetime. No numerical allocations.
 */
public final class WeightStoragePlan {
    private final List<Entry> entries;

    private WeightStoragePlan(List<Entry> entries) {
        this.entries = List.copyOf(entries);
    }

    static WeightStoragePlan create(TensorFile file, Map<String, String> mappings, Map<String, Shape> expected,
                                    Set<String> ignored, Set<String> quantizedTargets) {
        var used = new HashSet<>(mappings.keySet());
        used.addAll(ignored);
        if (!used.equals(file.tensors().keySet()) || mappings.size() != expected.size()
                || !new HashSet<>(mappings.values()).equals(expected.keySet())) {
            throw new IllegalArgumentException("Checkpoint source/target coverage differs from the model definition");
        }
        var entries = new ArrayList<Entry>();
        for (var mapping : mappings.entrySet()) {
            var descriptor = file.tensors().get(mapping.getKey());
            if (descriptor == null || !Shape.of(descriptor.dimensions()).equals(expected.get(mapping.getValue()))
                    || descriptor.elements() > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("Checkpoint shape or element limit mismatch: " + mapping.getKey());
            }
            if (descriptor.type() != TensorType.F32 && descriptor.type() != TensorType.F16 && descriptor.type() != TensorType.BF16
                    && !(quantized(descriptor.type()) != null && quantizedTargets.contains(mapping.getValue()))) {
                throw new UnsupportedOperationException("Unsupported checkpoint type: " + mapping.getKey() + "/" + descriptor.type());
            }
            entries.add(new Entry(mapping.getKey(), mapping.getValue(), descriptor));
        }
        return new WeightStoragePlan(entries);
    }

    /** The frozen-weight format that keeps this GGML type's blocks, or null if the type expands to FP32. */
    static QuantizedWeightState.Format quantized(TensorType type) {
        return switch (type) {
            case Q4_0 -> QuantizedWeightState.Format.Q4_0;
            case Q4_K -> QuantizedWeightState.Format.Q4_K;
            case Q6_K -> QuantizedWeightState.Format.Q6_K;
            default -> null;
        };
    }

    private static long residentBytes(ExecutionContext context, TensorDescriptor descriptor) {
        var format = quantized(descriptor.type());
        return format != null
                ? context.quantizedWeightBytes(new QuantizedWeightState.Spec(format,
                Math.toIntExact(descriptor.shape().getFirst()), Math.toIntExact(descriptor.shape().getLast())))
                : context.tensorAllocationBytes(DType.FP32, descriptor.elements());
    }

    public List<Entry> entries() {
        return entries;
    }

    public Summary summarize(ExecutionContext context) {
        context.ensureOpen();
        long source = 0, resident = 0, largestSource = 0, largestImport = 0;
        for (var entry : entries) {
            long bytes = residentBytes(context, entry.descriptor);
            source = Math.addExact(source, entry.descriptor.byteSize());
            resident = Math.addExact(resident, bytes);
            largestSource = Math.max(largestSource, entry.descriptor.byteSize());
            largestImport = Math.max(largestImport, Math.max(bytes, entry.descriptor.byteSize()));
        }
        return new Summary(source, resident, largestSource, largestImport, entries.size());
    }

    public Summary validate(ExecutionContext context, WeightLoadLimits limits) {
        Objects.requireNonNull(limits);
        var summary = summarize(context);
        MemoryLimitException.requireWithin("unique weight payload", summary.weightBytes(), limits.maxWeightBytes());
        for (var entry : entries) {
            long resident = residentBytes(context, entry.descriptor);
            MemoryLimitException.requireWithin("import payload " + entry.source, Math.max(resident, entry.descriptor.byteSize()), limits.maxTensorBytes());
            if (quantized(entry.descriptor.type()) == null) {
                if (entry.descriptor.elements() > context.maxElements(DType.FP32)) {
                    throw new IllegalArgumentException("Weight exceeds provider element limit: " + entry.source);
                }
                MemoryLimitException.requireWithin("weight tensor allocation " + entry.source, resident, context.maxTensorAllocationBytes());
            }
        }
        return summary;
    }

    public record Entry(String source, String target, TensorDescriptor descriptor) {
    }

    public record Summary(long sourceBytes, long weightBytes, long largestSourceTensorBytes,
                          long largestImportedTensorBytes, int uniqueWeights) {
    }
}

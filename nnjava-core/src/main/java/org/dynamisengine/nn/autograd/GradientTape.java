package org.dynamisengine.nn.autograd;

import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;
import org.dynamisengine.nn.tensor.TensorAccess;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.HashSet;
import java.util.Objects;
import java.util.function.Function;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Scoped, single-use reverse-mode tape. Backward retains accumulated leaf gradients.
 */
public final class GradientTape implements AutoCloseable {
    private static final AtomicLong IDS = new AtomicLong();
    private final long id = IDS.incrementAndGet();
    private final ExecutionContext context;
    private final List<Node> nodes = new ArrayList<>();
    private boolean closed;

    public GradientTape(ExecutionContext context) {
        this.context = context;
        context.attachTape(this);
    }

    /**
     * Used by Ops before allocating a result.
     */
    public boolean watches(List<Tensor> inputs) {
        ensureRecording();
        boolean watches = false;
        for (Tensor input : inputs) {
            context.requireContext(input);
            if (input.requiresGrad()) {
                long owner = TensorAccess.tapeId(input);
                if (owner != 0 && owner != id) {
                    throw new IllegalStateException("Tensor belongs to another tape; detach it before reuse");
                }
                watches = true;
            }
        }
        return watches;
    }

    public void record(Tensor output, List<Tensor> inputs, BackwardRule backward) {
        if (!watches(inputs)) {
            return;
        }
        context.requireContext(output);
        if (output.dtype() != DType.FP32 || output.requiresGrad()) {
            throw new IllegalArgumentException("A recorded operation needs a fresh FP32 result");
        }
        List<TensorAccess.Saved> saved = new ArrayList<>();
        try {
            for (Tensor input : inputs) {
                saved.add(TensorAccess.save(input));
            }
            TensorAccess.track(output, id);
            nodes.add(new Node(output.retain(), List.copyOf(saved), backward));
        } catch (RuntimeException error) {
            saved.forEach(TensorAccess.Saved::close);
            throw error;
        }
    }

    /**
     * Records a recomputed region instead of its intermediate operations. Declare every captured
     * parameter leaf; forward must use the supplied boundary handles and reproduce its computation.
     * The callback owns its result and borrows inputs. Mutable/random state is the caller's responsibility.
     */
    public Tensor checkpoint(List<Tensor> boundaries, List<Tensor> parameters, Function<List<Tensor>, Tensor> forward) {
        ensureRecording(); Objects.requireNonNull(forward); boundaries = List.copyOf(boundaries);
        var inputs = new ArrayList<>(boundaries); var seen = new HashSet<Long>();
        for (var parameter : parameters) {
            context.requireContext(parameter);
            if (parameter.dtype() != DType.FP32 || TensorAccess.tapeId(parameter) != 0) {
                throw new IllegalArgumentException("Checkpoint parameters must be FP32 leaves");
            }
            if (seen.add(parameter.id())) { inputs.add(parameter); }
        }
        if (!watches(inputs)) { return forward.apply(boundaries); }
        int boundaryCount = boundaries.size(); var saved = new ArrayList<TensorAccess.Saved>();
        Tensor output = null;
        try {
            // Protect every dependency before running the unrecorded forward, including frozen weights.
            for (var input : inputs) { saved.add(TensorAccess.save(input)); }
            List<Tensor> arguments = boundaries;
            try (var computed = context.suspendRecording(this, () -> Objects.requireNonNull(forward.apply(arguments)))) {
                context.requireContext(computed);
                if (computed.dtype() != DType.FP32) { throw new IllegalArgumentException("Checkpoint output must be FP32"); }
                output = computed.detach();
            }
            Shape shape = output.shape();
            TensorAccess.track(output,id);
            nodes.add(new Node(output.retain(),List.copyOf(saved),
                    (upstream, values) -> recompute(values,boundaryCount,shape,upstream,forward)));
            return output;
        } catch (RuntimeException | Error error) {
            saved.forEach(TensorAccess.Saved::close);
            if (output != null) { output.close(); }
            throw error;
        }
    }

    private Tensor[] recompute(List<Tensor> values,int boundaryCount,Shape shape,Tensor upstream,Function<List<Tensor>,Tensor> forward) {
        var boundaries = new ArrayList<Tensor>(); var targets = new ArrayList<Tensor>();
        try {
            for (int i=0;i<boundaryCount;i++) { boundaries.add(TensorAccess.recomputationLeaf(values.get(i))); }
            targets.addAll(boundaries); targets.addAll(values.subList(boundaryCount,values.size()));
            try (var inner = context.gradientTape(); var result = Objects.requireNonNull(forward.apply(List.copyOf(boundaries)))) {
                context.requireContext(result);
                if (result.dtype() != DType.FP32 || !shape.equals(result.shape())) { throw new IllegalStateException("Recomputed output type/shape changed"); }
                var allowed = new HashSet<Long>(); targets.forEach(value -> allowed.add(value.id()));
                if (result.isLeaf() && !allowed.contains(result.id())) { throw new IllegalStateException("Undeclared parameter in checkpoint output"); }
                for (var node : inner.nodes) for (var input : node.inputs) {
                    var value = input.tensor();
                    if (value.isLeaf() && !allowed.contains(value.id())) { throw new IllegalStateException("Undeclared parameter in checkpoint forward"); }
                }
                return inner.derivatives(result,upstream,targets);
            }
        } finally { boundaries.forEach(Tensor::close); }
    }

    public void backward(Tensor loss) {
        if (!loss.shape().equals(Shape.of())) {
            throw new IllegalArgumentException("Non-scalar outputs require an explicit upstream gradient");
        }
        try (Tensor seed = context.full(Shape.of(), 1f)) {
            backward(loss, seed);
        }
    }

    public void backward(Tensor output, Tensor upstream) {
        validateBackward(output,upstream);
        Map<Long,Tensor> gradients = null;
        try {
            gradients = differentiate(output,upstream);
            var leaves = new LinkedHashMap<Long,Tensor>();
            if (output.isLeaf()) { leaves.put(output.id(),output); }
            for (var node : nodes) for (var saved : node.inputs) {
                var value = saved.tensor(); if (value.isLeaf()) { leaves.putIfAbsent(value.id(),value); }
            }
            for (var entry : leaves.entrySet()) {
                Tensor gradient = gradients.get(entry.getKey());
                if (gradient != null) {
                    Tensor leaf = entry.getValue();
                    if (leaf.hasGradient()) {
                        try (Tensor previous = leaf.gradient(); Tensor combined = Ops.add(previous,gradient)) { TensorAccess.setGradient(leaf,combined); }
                    } else { TensorAccess.setGradient(leaf,gradient); }
                }
            }
        } finally {
            if (gradients != null) { gradients.values().forEach(Tensor::close); }
            close();
        }
    }

    /** Local VJP: returns contributions without committing to any original parameter's gradient. */
    private Tensor[] derivatives(Tensor output,Tensor upstream,List<Tensor> targets) {
        Tensor[] result = new Tensor[targets.size()]; Map<Long,Tensor> gradients = null;
        try {
            if (output.requiresGrad()) { gradients = differentiate(output,upstream); }
            if (gradients != null) for (int i=0;i<result.length;i++) {
                var target = targets.get(i); Tensor gradient = gradients.get(target.id());
                if (target.requiresGrad() && gradient != null) { result[i] = gradient.retain(); }
            }
            return result;
        } catch (RuntimeException | Error error) {
            for (var value : result) { if (value != null) { value.close(); } }
            throw error;
        } finally {
            if (gradients != null) { gradients.values().forEach(Tensor::close); }
        }
    }

    private void validateBackward(Tensor output,Tensor upstream) {
        ensureRecording();
        context.requireContext(output);
        context.requireContext(upstream);
        if (!output.requiresGrad() || !output.shape().equals(upstream.shape())
                || output.dtype() != upstream.dtype()) {
            throw new IllegalArgumentException("Backward requires tracked output and a matching upstream gradient");
        }
        watches(List.of(output));
    }

    private Map<Long,Tensor> differentiate(Tensor output,Tensor upstream) {
        validateBackward(output,upstream);
        context.detachTape(this);
        Map<Long, Tensor> gradients = new LinkedHashMap<>();
        try {
            gradients.put(output.id(), Ops.copy(upstream));
            for (int i = nodes.size() - 1; i >= 0; i--) {
                Node node = nodes.get(i);
                Tensor gradient = gradients.remove(node.output.id());
                if (gradient == null) {
                    continue;
                }
                try (gradient) {
                    List<Tensor> inputs = node.inputs.stream().map(TensorAccess.Saved::tensor).toList();
                    Tensor[] contributions = node.backward.apply(gradient, inputs);
                    try {
                        if (contributions.length != inputs.size()) {
                            throw new IllegalStateException("Backward rule returned the wrong number of gradients");
                        }
                        for (int j = 0; j < inputs.size(); j++) {
                            Tensor input = inputs.get(j);
                            Tensor contribution = contributions[j];
                            if (!input.requiresGrad() || contribution == null) {
                                continue;
                            }
                            context.requireContext(contribution);
                            if (!input.shape().equals(contribution.shape()) || input.dtype() != contribution.dtype()) {
                                throw new IllegalStateException("Backward rule returned an invalid input gradient");
                            }
                            Tensor previous = gradients.get(input.id());
                            Tensor combined = previous == null ? contribution.retain() : Ops.add(previous, contribution);
                            gradients.put(input.id(), combined);
                            if (previous != null) {
                                previous.close();
                            }
                        }
                    } finally {
                        for (Tensor contribution : contributions) {
                            if (contribution != null) {
                                contribution.close();
                            }
                        }
                    }
                }
            }
            // Observe deferred failures before committing any new leaf gradients.
            context.synchronize();
            return gradients;
        } catch (RuntimeException | Error error) {
            gradients.values().forEach(Tensor::close);
            throw error;
        }
    }

    private void ensureRecording() {
        context.ensureOpen();
        if (closed || context.activeTape() != this) {
            throw new IllegalStateException("Gradient tape is closed or already consumed");
        }
    }

    @Override
    public void close() {
        context.checkThread();
        if (!closed) {
            closed = true;
            context.detachTape(this);
            for (Node node : nodes) {
                node.inputs.forEach(TensorAccess.Saved::close);
                node.output.close();
            }
            nodes.clear();
        }
    }

    private record Node(Tensor output, List<TensorAccess.Saved> inputs, BackwardRule backward) {
    }
}

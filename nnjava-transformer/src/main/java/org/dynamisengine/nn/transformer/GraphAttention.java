package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.Linear;
import org.dynamisengine.nn.nn.Parameter;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * A graph attention layer (Veličković et al., "Graph Attention Networks", 2018). For each head,
 * {@code e_ij = LeakyReLU(a_srcᵀ W h_i + a_dstᵀ W h_j)} with slope 0.2, {@code α_ij = softmax_j e_ij} over the
 * neighbours j of node i, and {@code h'_i = Σ_j α_ij W h_j}. Heads are concatenated, or averaged as in the paper's
 * output layer. The nonlinearity after the layer (ELU in the paper) is the caller's. Nodes are [batch,nodes,features];
 * the adjacency is a BOOL mask broadcasting to [batch,heads,nodes,nodes], true where j is a neighbour of i, and should
 * include self-loops as in the paper.
 *
 * <p>Parameters: {@code weight} (Linear, features → heads·outputs, no bias, seed), {@code source} and {@code target}
 * attention vectors [heads,outputs] (seeds + 1 and + 2).
 */
public final class GraphAttention extends AbstractModule {
    private final int heads, outputs;
    private final boolean concatenate;
    private final float negativeSlope;
    private final Linear weight;
    private final Parameter source, target;

    public GraphAttention(ExecutionContext context, int features, int outputs, int heads, boolean concatenate, long seed) {
        this(context, features, outputs, heads, concatenate, 0.2f, seed, ParameterInitialization.DEFAULT);
    }

    public GraphAttention(ExecutionContext context, int features, int outputs, int heads, boolean concatenate, float negativeSlope,
                          long seed, ParameterInitialization initialization) {
        super(context);
        if (features <= 0 || outputs <= 0 || heads <= 0 || !(negativeSlope >= 0) || !Float.isFinite(negativeSlope)) {
            throw new IllegalArgumentException("Invalid graph attention configuration");
        }
        this.heads = heads;
        this.outputs = outputs;
        this.concatenate = concatenate;
        this.negativeSlope = negativeSlope;
        try {
            weight = register("weight", new Linear(context, features, (long) heads * outputs, seed, false, initialization));
            float deviation = (float) Math.sqrt(1.0 / outputs);
            try (Tensor a = initialization.normal(context, Shape.of(heads, outputs), seed + 1, deviation);
                 Tensor b = initialization.normal(context, Shape.of(heads, outputs), seed + 2, deviation)) {
                source = register("source", a);
                target = register("target", b);
            }
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    /** The attention coefficients α, [batch,heads,nodes,nodes]. */
    public Tensor coefficients(Tensor nodes, Tensor adjacency) {
        try (Tensor projected = project(nodes)) {
            return coefficientsOf(projected, adjacency);
        }
    }

    public Tensor forward(Tensor nodes, Tensor adjacency) {
        try (Tensor projected = project(nodes); Tensor alpha = coefficientsOf(projected, adjacency);
             Tensor mixed = Ops.matmul(alpha, projected)) {
            if (!concatenate) {
                return Ops.mean(mixed, 1, false);
            }
            Shape shape = nodes.shape();
            try (Tensor nodeMajor = Ops.permute(mixed, 0, 2, 1, 3); Tensor dense = Ops.contiguous(nodeMajor)) {
                return Ops.reshape(dense, Shape.of(shape.dimension(0), shape.dimension(1), (long) heads * outputs));
            }
        }
    }

    /** W h per head, [batch,heads,nodes,outputs]. */
    private Tensor project(Tensor nodes) {
        ensureOpen();
        context.requireContext(nodes);
        Shape shape = nodes.shape();
        if (shape.rank() != 3) {
            throw new IllegalArgumentException("Nodes must be [batch,nodes,features]");
        }
        try (Tensor flat = weight.forward(nodes);
             Tensor split = Ops.reshape(flat, Shape.of(shape.dimension(0), shape.dimension(1), heads, outputs))) {
            return Ops.permute(split, 0, 2, 1, 3);
        }
    }

    private Tensor coefficientsOf(Tensor projected, Tensor adjacency) {
        try (Tensor a = source.value(); Tensor b = target.value();
             Tensor aRows = Ops.reshape(a, Shape.of(1, heads, 1, outputs)); Tensor bRows = Ops.reshape(b, Shape.of(1, heads, 1, outputs));
             Tensor sourceTerms = Ops.multiply(projected, aRows); Tensor targetTerms = Ops.multiply(projected, bRows);
             Tensor sourceScore = Ops.sum(sourceTerms, 3, true); Tensor targetScore = Ops.sum(targetTerms, 3, true);
             Tensor targetRow = Ops.transpose(targetScore); Tensor scores = Ops.add(sourceScore, targetRow);
             Tensor zero = context.full(Shape.of(), 0f); Tensor positive = Ops.greater(scores, zero);
             Tensor leak = Ops.scale(scores, negativeSlope); Tensor activated = Ops.where(positive, scores, leak)) {
            return AttentionWeights.softmax(activated, adjacency);
        }
    }
}

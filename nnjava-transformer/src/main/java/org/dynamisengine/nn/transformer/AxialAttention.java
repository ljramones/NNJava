package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Axial attention (Ho, Kalchbrenner, Weissenborn and Salimans, "Axial Attention in Multidimensional Transformers",
 * 2019) over a [batch,height,width,features] grid: self-attention along each row, then along each column, so two
 * layers reach every position at O(HW(H + W)) cost instead of O((HW)²). Each axis has its own
 * {@link MultiHeadAttention}: {@code rows} (seed) and {@code columns} (seed + 5). Residuals and normalization around
 * the two steps are the caller's.
 */
public final class AxialAttention extends AbstractModule {
    private final int features;
    private final MultiHeadAttention rows, columns;

    public AxialAttention(ExecutionContext context, MultiHeadAttention.Config config, long seed) {
        super(context);
        features = config.features();
        try {
            rows = register("rows", new MultiHeadAttention(context, config, seed));
            columns = register("columns", new MultiHeadAttention(context, config, seed + 5));
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    /** Attention within each row: every position sees the positions of its own row. */
    public Tensor rows(Tensor grid) {
        Shape shape = check(grid);
        long batch = shape.dimension(0), height = shape.dimension(1), width = shape.dimension(2);
        try (Tensor sequences = Ops.reshape(grid, Shape.of(batch * height, width, features));
             Tensor attended = rows.forward(sequences, null, false)) {
            return Ops.reshape(attended, shape);
        }
    }

    /** Attention within each column. */
    public Tensor columns(Tensor grid) {
        Shape shape = check(grid);
        long batch = shape.dimension(0), height = shape.dimension(1), width = shape.dimension(2);
        try (Tensor swapped = Ops.permute(grid, 0, 2, 1, 3); Tensor dense = Ops.contiguous(swapped);
             Tensor sequences = Ops.reshape(dense, Shape.of(batch * width, height, features));
             Tensor attended = columns.forward(sequences, null, false);
             Tensor back = Ops.reshape(attended, Shape.of(batch, width, height, features));
             Tensor restored = Ops.permute(back, 0, 2, 1, 3)) {
            return Ops.contiguous(restored);
        }
    }

    public Tensor forward(Tensor grid) {
        try (Tensor rowMixed = rows(grid)) {
            return columns(rowMixed);
        }
    }

    private Shape check(Tensor grid) {
        ensureOpen();
        context.requireContext(grid);
        Shape shape = grid.shape();
        if (shape.rank() != 4 || shape.dimension(3) != features) {
            throw new IllegalArgumentException("Axial attention needs [batch,height,width," + features + "]");
        }
        return shape;
    }
}

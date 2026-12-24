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
 * Swin Transformer's (shifted) window attention (Liu et al., "Swin Transformer: Hierarchical Vision Transformer using
 * Shifted Windows", 2021) over a [batch,height,width,features] grid whose sides are multiples of the window M.
 * Multi-head self-attention runs inside each M×M window with a learned relative position bias,
 * {@code softmax(QKᵀ/√d + B)V}, where B is looked up from a {@code (2M−1)²×heads} table by the query–key offset. With
 * a shift s (the paper uses ⌊M/2⌋ in alternate blocks), the grid is cyclically shifted by −s on both axes first, a token
 * attends only within its window and to tokens from the same pre-shift region, and the output is shifted back. The
 * reference code masks other regions with −100; this class excludes them, which differs by at most e^−100.
 *
 * <p>Parameters: {@code query}, {@code key}, {@code value} (features → features, with bias; seeds +0..+2),
 * {@code output} (+3) and {@code relativeBias} [(2M−1)², heads] (+4, normal with deviation 0.02).
 */
public final class SwinWindowAttention extends AbstractModule {
    private final int features, heads, window, shift;
    private final Linear query, key, value, output;
    private final Parameter relativeBias;
    private final int[] relativeIndex;

    public SwinWindowAttention(ExecutionContext context, int features, int heads, int window, int shift, long seed) {
        this(context, features, heads, window, shift, seed, ParameterInitialization.DEFAULT);
    }

    public SwinWindowAttention(ExecutionContext context, int features, int heads, int window, int shift, long seed,
                               ParameterInitialization initialization) {
        super(context);
        if (features <= 0 || heads <= 0 || features % heads != 0 || window <= 0 || shift < 0 || shift >= window) {
            throw new IllegalArgumentException("Invalid Swin window attention configuration");
        }
        this.features = features;
        this.heads = heads;
        this.window = window;
        this.shift = shift;
        int span = 2 * window - 1, area = window * window;
        relativeIndex = new int[area * area];
        for (int a = 0; a < area; a++) {
            for (int b = 0; b < area; b++) {
                int dy = a / window - b / window + window - 1, dx = a % window - b % window + window - 1;
                relativeIndex[a * area + b] = dy * span + dx;
            }
        }
        try {
            query = register("query", new Linear(context, features, features, seed, true, initialization));
            key = register("key", new Linear(context, features, features, seed + 1, true, initialization));
            value = register("value", new Linear(context, features, features, seed + 2, true, initialization));
            output = register("output", new Linear(context, features, features, seed + 3, true, initialization));
            try (Tensor table = initialization.normal(context, Shape.of((long) span * span, heads), seed + 4, 0.02f)) {
                relativeBias = register("relativeBias", table);
            }
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    public Tensor forward(Tensor grid) {
        ensureOpen();
        context.requireContext(grid);
        Shape shape = grid.shape();
        if (shape.rank() != 4 || shape.dimension(3) != features || shape.dimension(1) % window != 0 || shape.dimension(2) % window != 0) {
            throw new IllegalArgumentException("Swin windows need [batch,height,width," + features + "] with sides divisible by " + window);
        }
        long batch = shape.dimension(0), height = shape.dimension(1), width = shape.dimension(2);
        long rows = height / window, columns = width / window, windows = batch * rows * columns;
        int area = window * window, d = features / heads;
        try (Tensor shifted = roll(grid, -shift);
             Tensor tiled = Ops.reshape(shifted, Shape.of(batch, rows, window, columns, window, features));
             Tensor windowMajor = Ops.permute(tiled, 0, 1, 3, 2, 4, 5); Tensor dense = Ops.contiguous(windowMajor);
             Tensor tokens = Ops.reshape(dense, Shape.of(windows, area, features));
             Tensor q = split(query, tokens, windows, area, d); Tensor k = split(key, tokens, windows, area, d);
             Tensor v = split(value, tokens, windows, area, d); Tensor bias = bias(area);
             Tensor allowed = shift == 0 ? null : regionMask(batch, height, width);
             Tensor attended = BiasedAttention.attend(q, k, v, bias, allowed, null);
             Tensor tokenMajor = Ops.permute(attended, 0, 2, 1, 3); Tensor denseTokens = Ops.contiguous(tokenMajor);
             Tensor merged = Ops.reshape(denseTokens, Shape.of(windows, area, features)); Tensor projected = output.forward(merged);
             Tensor back = Ops.reshape(projected, Shape.of(batch, rows, columns, window, window, features));
             Tensor gridMajor = Ops.permute(back, 0, 1, 3, 2, 4, 5); Tensor denseGrid = Ops.contiguous(gridMajor);
             Tensor restored = Ops.reshape(denseGrid, shape)) {
            return roll(restored, shift);
        }
    }

    /** {@code torch.roll} on the height and width axes: {@code y[i] = x[i − amount]}. */
    private static Tensor roll(Tensor grid, int amount) {
        if (amount == 0) {
            return grid.retain();
        }
        try (Tensor rowsRolled = roll(grid, 1, amount)) {
            return roll(rowsRolled, 2, amount);
        }
    }

    private static Tensor roll(Tensor x, int axis, int amount) {
        long n = x.shape().dimension(axis), cut = Math.floorMod(-amount, n);
        try (Tensor head = Ops.slice(x, axis, cut, n); Tensor tail = Ops.slice(x, axis, 0, cut)) {
            return Ops.concat(axis, head, tail);
        }
    }

    private Tensor split(Linear projection, Tensor tokens, long windows, int area, int d) {
        try (Tensor projected = projection.forward(tokens); Tensor parts = Ops.reshape(projected, Shape.of(windows, area, heads, d));
             Tensor headMajor = Ops.permute(parts, 0, 2, 1, 3)) {
            return Ops.contiguous(headMajor);
        }
    }

    /** B[h,a,b] = table[index(a,b), h], [1,heads,area,area]. */
    private Tensor bias(int area) {
        try (Tensor table = relativeBias.value(); Tensor index = context.tensor(relativeIndex, Shape.of(relativeIndex.length));
             Tensor gathered = Ops.gather(table, 0, index); Tensor square = Ops.reshape(gathered, Shape.of(area, area, heads));
             Tensor headMajor = Ops.permute(square, 2, 0, 1); Tensor dense = Ops.contiguous(headMajor)) {
            return Ops.reshape(dense, Shape.of(1, heads, area, area));
        }
    }

    /**
     * After the shift, tokens of a window may come from different regions of the unshifted grid; as in the reference
     * code, each shifted axis splits into [0, n−M), [n−M, n−s) and [n−s, n), and only tokens of the same region pair
     * see each other. [windows,1,area,area].
     */
    private Tensor regionMask(long batch, long height, long width) {
        int h = Math.toIntExact(height), w = Math.toIntExact(width), area = window * window;
        int rows = h / window, columns = w / window;
        boolean[] values = new boolean[Math.toIntExact(batch * rows * columns * area * area)];
        int index = 0;
        for (long b = 0; b < batch; b++) {
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < columns; c++) {
                    for (int a = 0; a < area; a++) {
                        int ya = r * window + a / window, xa = c * window + a % window;
                        for (int o = 0; o < area; o++) {
                            int yo = r * window + o / window, xo = c * window + o % window;
                            values[index++] = region(ya, h) == region(yo, h) && region(xa, w) == region(xo, w);
                        }
                    }
                }
            }
        }
        return context.tensor(values, Shape.of(batch * rows * columns, 1, area, area));
    }

    private int region(int position, int size) {
        return position < size - window ? 0 : position < size - shift ? 1 : 2;
    }
}

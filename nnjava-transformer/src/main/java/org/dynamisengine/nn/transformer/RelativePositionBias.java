package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.nn.AbstractModule;
import org.dynamisengine.nn.nn.Parameter;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * T5's learned, bucketed relative position bias (Raffel et al., "Exploring the Limits of Transfer Learning with a
 * Unified Text-to-Text Transformer", 2020): the offset {@code key − query} falls into one of {@code buckets} buckets,
 * exact for small distances and logarithmic up to {@code maxDistance}, and each head learns one scalar per bucket.
 * Bidirectional (encoder) buckets split by sign; unidirectional (decoder) buckets count only keys before the query.
 * {@link #bias} gives [1,heads,queries,keys] for {@link BiasedAttention}. The table {@code table} is
 * [buckets,heads] (seed; normal, deviation 0.02).
 */
public final class RelativePositionBias extends AbstractModule {
    private final int heads, buckets, maxDistance;
    private final boolean bidirectional;
    private final Parameter table;

    public RelativePositionBias(ExecutionContext context, int heads, int buckets, int maxDistance, boolean bidirectional, long seed) {
        super(context);
        int exactLimit = (bidirectional ? buckets / 2 : buckets) / 2;
        if (heads <= 0 || buckets < (bidirectional ? 4 : 2) || maxDistance <= exactLimit) {
            throw new IllegalArgumentException("Invalid relative position bias configuration");
        }
        this.heads = heads;
        this.buckets = buckets;
        this.maxDistance = maxDistance;
        this.bidirectional = bidirectional;
        try (Tensor initial = ParameterInitialization.DEFAULT.normal(context, Shape.of(buckets, heads), seed, 0.02f)) {
            table = register("table", initial);
        } catch (RuntimeException | Error error) {
            close();
            throw error;
        }
    }

    /** The bucket of {@code relative = key − query}, as in T5's reference implementation. */
    public static int bucket(long relative, boolean bidirectional, int buckets, int maxDistance) {
        int result = 0, n = buckets;
        long distance;
        if (bidirectional) {
            n /= 2;
            if (relative > 0) {
                result += n;
            }
            distance = Math.abs(relative);
        } else {
            distance = -Math.min(relative, 0);
        }
        int exact = n / 2;
        if (distance < exact) {
            return result + (int) distance;
        }
        int large = exact + (int) (Math.log((double) distance / exact) / Math.log((double) maxDistance / exact) * (n - exact));
        return result + Math.min(large, n - 1);
    }

    public Tensor bias(int queries, int keys, long queryOffset) {
        ensureOpen();
        if (queries <= 0 || keys <= 0 || queryOffset < 0) {
            throw new IllegalArgumentException("Invalid bias dimensions");
        }
        int[] index = new int[Math.multiplyExact(queries, keys)];
        for (int i = 0; i < queries; i++) {
            for (int j = 0; j < keys; j++) index[i * keys + j] = bucket(j - (queryOffset + i), bidirectional, buckets, maxDistance);
        }
        try (Tensor values = table.value(); Tensor indices = context.tensor(index, Shape.of(index.length));
             Tensor gathered = Ops.gather(values, 0, indices); Tensor grid = Ops.reshape(gathered, Shape.of(queries, keys, heads));
             Tensor headMajor = Ops.permute(grid, 2, 0, 1); Tensor dense = Ops.contiguous(headMajor)) {
            return Ops.reshape(dense, Shape.of(1, heads, queries, keys));
        }
    }
}

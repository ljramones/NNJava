package org.dynamisengine.nn.transformer;

import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Kernelized linear attention (Katharopoulos, Vyas, Pappas and Fleuret, "Transformers are RNNs", 2020):
 * {@code out_i = φ(q_i)ᵀ Σ_j φ(k_j) v_jᵀ / φ(q_i)ᵀ Σ_j φ(k_j)}, with the sums over all keys, or over {@code j <= i}
 * when causal. Queries and keys are [batch,heads,time,features] and values [batch,heads,time,valueFeatures], with the
 * same head count throughout.
 *
 * <p>Non-causal attention uses the associative form {@code φ(Q)(φ(K)ᵀV)}, linear in the sequence length. Causal
 * training uses the exact masked form, which is quadratic. {@link State} is the recurrent form for decoding, linear in
 * the sequence length with constant memory per step. Feature maps are {@link #eluPlusOne()} (the paper's) or a
 * {@link Performer} random-feature map.
 */
public final class LinearAttention {
    private LinearAttention() {
    }

    /** A positive feature map φ applied to the last axis; it may change that axis's width. */
    public interface FeatureMap {
        Tensor apply(Tensor x);
    }

    /** {@code φ(x) = elu(x) + 1}: {@code x + 1} for positive x, {@code exp(x)} otherwise. */
    public static FeatureMap eluPlusOne() {
        return x -> {
            try (Tensor zero = x.context().full(Shape.of(), 0f); Tensor one = x.context().full(Shape.of(), 1f);
                 Tensor positive = Ops.greater(x, zero); Tensor shifted = Ops.add(x, one); Tensor exponential = Ops.exp(x)) {
                return Ops.where(positive, shifted, exponential);
            }
        };
    }

    public static Tensor attend(Tensor query, Tensor key, Tensor value, FeatureMap map, boolean causal) {
        var context = query.context();
        context.requireContext(key);
        context.requireContext(value);
        Shape q = query.shape(), k = key.shape(), v = value.shape();
        if (q.rank() != 4 || k.rank() != 4 || v.rank() != 4 || q.dimension(0) != k.dimension(0) || q.dimension(1) != k.dimension(1)
                || k.dimension(1) != v.dimension(1) || q.dimension(3) != k.dimension(3) || k.dimension(2) != v.dimension(2)
                || causal && q.dimension(2) != k.dimension(2)) {
            throw new IllegalArgumentException("Invalid linear attention dimensions");
        }
        try (Tensor fq = map.apply(query); Tensor fk = map.apply(key)) {
            if (!causal) {
                try (Tensor fkT = Ops.transpose(fk); Tensor kv = Ops.matmul(fkT, value); Tensor numerator = Ops.matmul(fq, kv);
                     Tensor z = Ops.sum(fk, 2, true); Tensor projected = Ops.multiply(fq, z);
                     Tensor denominator = Ops.sum(projected, 3, true)) {
                    return Ops.divide(numerator, denominator);
                }
            }
            try (Tensor fkT = Ops.transpose(fk); Tensor scores = Ops.matmul(fq, fkT);
                 Tensor triangle = Masks.causal(context, Math.toIntExact(q.dimension(2)), Math.toIntExact(k.dimension(2)), 0);
                 Tensor zero = context.full(Shape.of(), 0f); Tensor masked = Ops.where(triangle, scores, zero);
                 Tensor numerator = Ops.matmul(masked, value); Tensor denominator = Ops.sum(masked, 3, true)) {
                return Ops.divide(numerator, denominator);
            }
        }
    }

    /**
     * The recurrent form for causal decoding: {@code S = Σ φ(k) vᵀ} and {@code z = Σ φ(k)} accumulate one token at a
     * time. Inference only; close to release the state.
     */
    public static final class State implements AutoCloseable {
        private final FeatureMap map;
        private Tensor sum, normalizer;
        private long length;

        public State(FeatureMap map) {
            this.map = java.util.Objects.requireNonNull(map);
        }

        public long length() {
            return length;
        }

        /** Appends the keys and values of each step in order and returns each step's output, [batch,heads,time,valueFeatures]. */
        public Tensor step(Tensor query, Tensor key, Tensor value) {
            long time = query.shape().dimension(2);
            if (query.shape().rank() != 4 || key.shape().dimension(2) != time || value.shape().dimension(2) != time) {
                throw new IllegalArgumentException("Recurrent steps need matching query, key and value times");
            }
            Tensor[] outputs = new Tensor[Math.toIntExact(time)];
            try {
                for (int t = 0; t < time; t++) {
                    try (Tensor q = Ops.slice(query, 2, t, t + 1); Tensor k = Ops.slice(key, 2, t, t + 1);
                         Tensor v = Ops.slice(value, 2, t, t + 1); Tensor fq = map.apply(q); Tensor fk = map.apply(k);
                         Tensor fkT = Ops.transpose(fk); Tensor update = Ops.matmul(fkT, v)) {
                        replace(update, fk);
                        try (Tensor numerator = Ops.matmul(fq, sum); Tensor projected = Ops.multiply(fq, normalizer);
                             Tensor denominator = Ops.sum(projected, 3, true)) {
                            outputs[t] = Ops.divide(numerator, denominator);
                        }
                    }
                    length++;
                }
                return outputs.length == 1 ? outputs[0].retain() : Ops.concat(2, outputs);
            } finally {
                for (Tensor output : outputs) {
                    if (output != null) {
                        output.close();
                    }
                }
            }
        }

        private void replace(Tensor update, Tensor features) {
            Tensor nextSum = sum == null ? update.retain() : Ops.add(sum, update);
            Tensor nextNormalizer;
            try {
                nextNormalizer = normalizer == null ? features.retain() : Ops.add(normalizer, features);
            } catch (RuntimeException | Error error) {
                nextSum.close();
                throw error;
            }
            close();
            sum = nextSum;
            normalizer = nextNormalizer;
        }

        @Override
        public void close() {
            try (Tensor a = sum; Tensor b = normalizer) {
                sum = null;
                normalizer = null;
            }
        }
    }

    /**
     * Performer's FAVOR+ positive random features (Choromanski et al., "Rethinking Attention with Performers", 2021):
     * {@code φ(x) = exp(ωᵀx' − ‖x'‖²/2) / √m} with {@code x' = x / d^¼}, so that {@code E[φ(q)ᵀφ(k)] = exp(qᵀk/√d)},
     * the softmax kernel. The m projections ω are drawn from {@code seed}; with {@code orthogonal} they are orthogonal
     * within blocks of d and rescaled to Gaussian norms, as in the paper. The map is a fixed, non-trainable buffer;
     * close it to release the projection.
     */
    public static final class Performer implements FeatureMap, AutoCloseable {
        private final Tensor projection; // [d, m]
        private final int features, randomFeatures;

        public Performer(ExecutionContext context, int features, int randomFeatures, boolean orthogonal, long seed) {
            if (features <= 0 || randomFeatures <= 0) {
                throw new IllegalArgumentException("Invalid Performer dimensions");
            }
            this.features = features;
            this.randomFeatures = randomFeatures;
            var random = new java.util.SplittableRandom(seed);
            double[][] rows = new double[randomFeatures][features];
            for (int start = 0; start < randomFeatures; start += features) {
                int count = Math.min(features, randomFeatures - start);
                for (int r = 0; r < count; r++) {
                    double[] row = rows[start + r];
                    for (int i = 0; i < features; i++) row[i] = random.nextGaussian();
                    if (orthogonal) {
                        for (int p = 0; p < r; p++) {
                            double[] previous = rows[start + p];
                            double dot = 0;
                            for (int i = 0; i < features; i++) dot += row[i] * previous[i];
                            for (int i = 0; i < features; i++) row[i] -= dot * previous[i];
                        }
                        double norm = 0;
                        for (double value : row) norm += value * value;
                        norm = Math.sqrt(norm);
                        for (int i = 0; i < features; i++) row[i] /= norm;
                    }
                }
                if (orthogonal) {
                    for (int r = 0; r < count; r++) {
                        double chi = 0;
                        for (int i = 0; i < features; i++) {
                            double g = random.nextGaussian();
                            chi += g * g;
                        }
                        chi = Math.sqrt(chi);
                        for (int i = 0; i < features; i++) rows[start + r][i] *= chi;
                    }
                }
            }
            float[] values = new float[features * randomFeatures];
            for (int r = 0; r < randomFeatures; r++) {
                for (int i = 0; i < features; i++) values[i * randomFeatures + r] = (float) rows[r][i];
            }
            projection = context.tensor(values, Shape.of(features, randomFeatures));
        }

        @Override
        public Tensor apply(Tensor x) {
            Shape shape = x.shape();
            if (shape.dimension(shape.rank() - 1) != features) {
                throw new IllegalArgumentException("Performer features differ from the input");
            }
            float scale = (float) Math.pow(features, -0.25);
            try (Tensor scaled = Ops.scale(x, scale); Tensor projected = Ops.matmul(scaled, broadcast(shape));
                 Tensor squared = Ops.square(scaled); Tensor norms = Ops.sum(squared, shape.rank() - 1, true);
                 Tensor half = Ops.scale(norms, 0.5f); Tensor exponent = Ops.subtract(projected, half);
                 Tensor exponential = Ops.exp(exponent)) {
                return Ops.scale(exponential, (float) (1 / Math.sqrt(randomFeatures)));
            }
        }

        private Tensor broadcast(Shape input) {
            long[] dims = new long[input.rank()];
            for (int i = 0; i < input.rank() - 2; i++) dims[i] = input.dimension(i);
            dims[input.rank() - 2] = features;
            dims[input.rank() - 1] = randomFeatures;
            try (Tensor view = Ops.broadcastTo(projection, Shape.of(dims))) {
                return Ops.contiguous(view);
            }
        }

        @Override
        public void close() {
            projection.close();
        }
    }
}

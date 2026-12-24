package org.dynamisengine.nn;

import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;
import org.dynamisengine.nn.transformer.*;
import org.junit.jupiter.api.Test;

import java.util.BitSet;
import java.util.Random;
import java.util.function.BiPredicate;

import static org.junit.jupiter.api.Assertions.*;

/** Foundational, cross and sparse attention: masks against their papers' definitions, modules against references. */
class AttentionVariantsTest {
    private static boolean[] expected(int queries, int keys, long offset, BiPredicate<Long, Integer> rule) {
        boolean[] values = new boolean[queries * keys];
        for (int q = 0; q < queries; q++) {
            for (int k = 0; k < keys; k++) {
                values[q * keys + k] = rule.test(offset + q, k);
            }
        }
        return values;
    }

    private static void assertMask(boolean[] expected, Tensor mask) {
        try (mask) {
            assertArrayEquals(expected, mask.toBooleanArray());
        }
    }

    @Test
    void windowAndSparseTransformerMasksFollowTheirDefinitions() {
        try (var c = ExecutionContext.cpu()) {
            assertMask(expected(5, 9, 4, (q, k) -> k <= q && q - k <= 2), Masks.slidingWindow(c, 5, 9, 4, 3));
            assertMask(expected(6, 6, 0, (q, k) -> Math.abs(q - k) <= 1), Masks.band(c, 6, 6, 0, 1, 1));
            int l = 3;
            // Child et al. 2019, section 4.2: strided A(1) = {j : i - j < l}, A(2) = {j : (i - j) mod l = 0}, both causal.
            for (int component = 0; component <= 2; component++) {
                int part = component;
                assertMask(expected(10, 10, 0, (q, k) -> k <= q && (part != 2 && q - k < l || part != 1 && (q - k) % l == 0)),
                        Masks.sparseTransformer(c, 10, 10, 0, Masks.SparsePattern.STRIDED, l, 0, component));
            }
            // Fixed: A(1) = {j : floor(j/l) = floor(i/l)}, A(2) = {j : j mod l in {l - c, ..., l - 1}}.
            assertMask(expected(10, 10, 0, (q, k) -> k <= q && (q / l == k / l || k % l >= l - 1)),
                    Masks.sparseTransformer(c, 10, 10, 0, Masks.SparsePattern.FIXED, l, 1, 0));
            int[] global = {0, 7};
            assertMask(expected(4, 12, 6, (q, k) -> Math.abs(q - k) <= 1 || q == 7 || k == 0 || k == 7),
                    Masks.longformer(c, 4, 12, 6, 1, 1, global));
            assertThrows(IllegalArgumentException.class, () -> Masks.slidingWindow(c, 2, 2, 0, 0));
            assertThrows(IllegalArgumentException.class, () -> Masks.sparseTransformer(c, 2, 2, 0, Masks.SparsePattern.FIXED, 2, 3, 0));
            assertEquals(0, c.liveAllocations());
        }
    }

    @Test
    void bigBirdBlocksAreWindowGlobalAndSeededRandomBlocks() {
        int block = 2, blocks = 10, tokens = block * blocks;
        try (var c = ExecutionContext.cpu();
             var mask = Masks.bigBird(c, tokens, tokens, 0, block, 3, 1, 2, 42);
             var again = Masks.bigBird(c, tokens, tokens, 0, block, 3, 1, 2, 42);
             var other = Masks.bigBird(c, tokens, tokens, 0, block, 3, 1, 2, 43)) {
            boolean[] m = mask.toBooleanArray();
            assertArrayEquals(m, again.toBooleanArray(), "the same seed gives the same mask");
            assertFalse(java.util.Arrays.equals(m, other.toBooleanArray()), "another seed draws other random blocks");
            for (int qb = 0; qb < blocks; qb++) {
                var seen = new BitSet();
                for (int kb = 0; kb < blocks; kb++) {
                    boolean allowed = m[qb * block * tokens + kb * block];
                    for (int dq = 0; dq < block; dq++) {
                        for (int dk = 0; dk < block; dk++) {
                            assertEquals(allowed, m[(qb * block + dq) * tokens + kb * block + dk], "block granularity");
                        }
                    }
                    if (allowed) {
                        seen.set(kb);
                    }
                }
                if (qb == 0) {
                    assertEquals(blocks, seen.cardinality(), "a global block sees every block");
                    continue;
                }
                assertTrue(seen.get(0), "every block sees the global block");
                for (int kb = Math.max(0, qb - 1); kb <= Math.min(blocks - 1, qb + 1); kb++) {
                    assertTrue(seen.get(kb), "window");
                }
                int window = Math.min(blocks - 1, qb + 1) - Math.max(1, qb - 1) + 1;
                assertEquals(1 + window + 2, seen.cardinality(), "global + window + two random blocks for query block " + qb);
            }
        }
    }

    @Test
    void slidingWindowAttentionDecodesLikeTheFullPass() {
        int features = 8, heads = 4, kvHeads = 2, time = 7, window = 3;
        var random = new Random(5);
        float[] input = new float[time * features];
        for (int i = 0; i < input.length; i++) input[i] = (float) random.nextGaussian();
        try (var c = ExecutionContext.cpu();
             var attention = new MultiHeadAttention(c, features, heads, kvHeads, 11);
             var x = c.tensor(input, Shape.of(1, time, features));
             var mask = Masks.slidingWindow(c, time, time, 0, window);
             var full = attention.forward(x, mask, true);
             var cache = new KvCache(c, 1, kvHeads, time, features / heads)) {
            float[] expected = full.toFloatArray();
            for (int t = 0; t < time; t++) {
                try (var step = Ops.slice(x, 1, t, t + 1);
                     var stepMask = Masks.slidingWindow(c, 1, t + 1, t, window);
                     var out = attention.decode(step, cache, stepMask)) {
                    float[] row = out.toFloatArray();
                    for (int f = 0; f < features; f++) {
                        assertEquals(expected[t * features + f], row[f], 1e-5f, "step " + t);
                    }
                }
            }
        }
    }

    private static float[] weight(org.dynamisengine.nn.nn.AbstractModule module, String name) {
        try (var value = module.namedParameters().get(name).value()) {
            return value.toFloatArray();
        }
    }

    /** y = x Wᵀ for W stored [outputs, inputs]. */
    private static double[] linear(float[] x, int offset, int inputs, float[] w, int outputs) {
        double[] y = new double[outputs];
        for (int o = 0; o < outputs; o++) {
            for (int i = 0; i < inputs; i++) y[o] += (double) x[offset + i] * w[o * inputs + i];
        }
        return y;
    }

    @Test
    void additiveAttentionMatchesBahdanauScoresAndGradients() {
        int queries = 2, keys = 3, dq = 2, dk = 3, hidden = 4, dv = 2;
        float[] q = {.3f, -.2f, .5f, .1f};
        float[] k = {.2f, .4f, -.6f, .1f, -.3f, .7f, .5f, .2f, .1f};
        float[] v = {.1f, .9f, -.3f, .7f, .4f, -.5f};
        boolean[] allowed = {true, true, false, true, true, true};
        try (var c = ExecutionContext.cpu(); var attention = new AdditiveAttention(c, dq, dk, hidden, 3)) {
            float[] wq = weight(attention, "query.weight"), wk = weight(attention, "key.weight"), ws = weight(attention, "score.weight");
            double[] expected = new double[queries * dv];
            for (int i = 0; i < queries; i++) {
                double[] pq = linear(q, i * dq, dq, wq, hidden);
                double[] e = new double[keys];
                double total = 0;
                for (int j = 0; j < keys; j++) {
                    double[] pk = linear(k, j * dk, dk, wk, hidden);
                    double s = 0;
                    for (int a = 0; a < hidden; a++) s += ws[a] * Math.tanh(pq[a] + pk[a]);
                    e[j] = allowed[i * keys + j] ? Math.exp(s) : 0;
                    total += e[j];
                }
                for (int j = 0; j < keys; j++) {
                    for (int d = 0; d < dv; d++) expected[i * dv + d] += e[j] / total * v[j * dv + d];
                }
            }
            try (var qt = c.tensor(q, Shape.of(1, queries, dq)); var kt = c.tensor(k, Shape.of(1, keys, dk));
                 var vt = c.tensor(v, Shape.of(1, keys, dv)); var mask = c.tensor(allowed, Shape.of(queries, keys));
                 var out = attention.forward(qt, kt, vt, mask)) {
                float[] actual = out.toFloatArray();
                for (int i = 0; i < expected.length; i++) assertEquals(expected[i], actual[i], 1e-6);
            }
            GradientChecks.check(c, new float[][]{q, k, v}, new Shape[]{Shape.of(1, queries, dq), Shape.of(1, keys, dk), Shape.of(1, keys, dv)},
                    args -> {
                        try (var out = attention.forward(args.get(0), args.get(1), args.get(2), null); var sq = Ops.square(out)) {
                            return Ops.sum(sq);
                        }
                    });
        }
    }

    @Test
    void multiplicativeAttentionMatchesLuongScoresAndScaledDotProduct() {
        int queries = 2, keys = 3, dq = 2, dk = 3, dv = 2;
        float[] q = {.3f, -.2f, .5f, .1f};
        float[] k = {.2f, .4f, -.6f, .1f, -.3f, .7f, .5f, .2f, .1f};
        float[] v = {.1f, .9f, -.3f, .7f, .4f, -.5f};
        try (var c = ExecutionContext.cpu();
             var general = new MultiplicativeAttention(c, MultiplicativeAttention.Score.GENERAL, dq, dk, false, 9)) {
            float[] w = weight(general, "general.weight"); // [dq, dk]
            double[] expected = new double[queries * dv];
            for (int i = 0; i < queries; i++) {
                double[] e = new double[keys];
                double total = 0;
                for (int j = 0; j < keys; j++) {
                    double[] wk = linear(k, j * dk, dk, w, dq);
                    double s = 0;
                    for (int d = 0; d < dq; d++) s += q[i * dq + d] * wk[d];
                    e[j] = Math.exp(s);
                    total += e[j];
                }
                for (int j = 0; j < keys; j++) {
                    for (int d = 0; d < dv; d++) expected[i * dv + d] += e[j] / total * v[j * dv + d];
                }
            }
            try (var qt = c.tensor(q, Shape.of(1, queries, dq)); var kt = c.tensor(k, Shape.of(1, keys, dk));
                 var vt = c.tensor(v, Shape.of(1, keys, dv)); var out = general.forward(qt, kt, vt, null)) {
                float[] actual = out.toFloatArray();
                for (int i = 0; i < expected.length; i++) assertEquals(expected[i], actual[i], 1e-6);
            }
            GradientChecks.check(c, new float[][]{q, k, v}, new Shape[]{Shape.of(1, queries, dq), Shape.of(1, keys, dk), Shape.of(1, keys, dv)},
                    args -> {
                        try (var out = general.forward(args.get(0), args.get(1), args.get(2), null); var sq = Ops.square(out)) {
                            return Ops.sum(sq);
                        }
                    });
            // Scaled DOT scoring is single-head scaled dot-product attention.
            float[] k2 = {.2f, .4f, -.6f, .1f, -.3f, .7f};
            try (var dot = new MultiplicativeAttention(c, MultiplicativeAttention.Score.DOT, 2, 2, true, 1);
                 var qt = c.tensor(q, Shape.of(1, queries, 2)); var kt = c.tensor(k2, Shape.of(1, keys, 2));
                 var vt = c.tensor(v, Shape.of(1, keys, dv)); var mine = dot.forward(qt, kt, vt, null);
                 var q4 = c.tensor(q, Shape.of(1, 1, queries, 2)); var k4 = c.tensor(k2, Shape.of(1, 1, keys, 2));
                 var v4 = c.tensor(v, Shape.of(1, 1, keys, dv)); var reference = Attention.scaledDotProduct(q4, k4, v4, null, false)) {
                assertArrayEquals(reference.toFloatArray(), mine.toFloatArray(), 1e-6f);
            }
            assertThrows(IllegalArgumentException.class, () -> new MultiplicativeAttention(c, MultiplicativeAttention.Score.DOT, 2, 3, false, 1));
        }
    }

    @Test
    void crossAttentionIsMultiHeadAttentionOverAnotherSequence() {
        int features = 8, heads = 4, kvHeads = 2, time = 3, keys = 5;
        var random = new Random(9);
        float[] x = new float[2 * time * features], memory = new float[2 * keys * features];
        for (int i = 0; i < x.length; i++) x[i] = (float) random.nextGaussian();
        for (int i = 0; i < memory.length; i++) memory[i] = (float) random.nextGaussian();
        var config = new CrossAttention.Config(features, features, heads, kvHeads, false, 0);
        try (var c = ExecutionContext.cpu(); var cross = new CrossAttention(c, config, 21);
             var self = new MultiHeadAttention(c, new MultiHeadAttention.Config(features, heads, kvHeads, false, false, 10000, 0), 21);
             var xt = c.tensor(x, Shape.of(2, time, features)); var mt = c.tensor(memory, Shape.of(2, keys, features))) {
            // With the input as its own memory, cross-attention is non-causal self-attention with the same weights.
            try (var a = cross.forward(xt, xt, null); var b = self.forward(xt, null, false)) {
                assertArrayEquals(b.toFloatArray(), a.toFloatArray(), 1e-6f);
            }
            // Projected memory is reusable, and padding hides memory positions.
            try (var lengths = c.tensor(new int[]{5, 2}, Shape.of(2)); var padding = Masks.padding(lengths, keys);
                 var projected = cross.memory(mt); var once = cross.forward(xt, mt, padding);
                 var reused = cross.forward(xt, projected, padding);
                 var shortMemory = Ops.slice(mt, 1, 0, 2); var secondRowMemory = Ops.slice(shortMemory, 0, 1, 2);
                 var secondRowInput = Ops.slice(xt, 0, 1, 2); var truncated = cross.forward(secondRowInput, secondRowMemory, null)) {
                assertArrayEquals(once.toFloatArray(), reused.toFloatArray(), 0f);
                float[] all = once.toFloatArray(), second = truncated.toFloatArray();
                for (int i = 0; i < second.length; i++) assertEquals(second[i], all[time * features + i], 1e-6f);
                assertEquals(keys, projected.length());
            }
            float[] small = java.util.Arrays.copyOf(x, time * features), smallMemory = java.util.Arrays.copyOf(memory, keys * features);
            for (int i = 0; i < small.length; i++) small[i] *= .3f;
            for (int i = 0; i < smallMemory.length; i++) smallMemory[i] *= .3f;
            GradientChecks.check(c, new float[][]{small, smallMemory}, new Shape[]{Shape.of(1, time, features), Shape.of(1, keys, features)},
                    args -> {
                        try (var out = cross.forward(args.get(0), args.get(1), null); var sq = Ops.square(out)) {
                            return Ops.sum(sq);
                        }
                    });
        }
    }

    @Test
    void latentAttentionWithoutRopeIsAttentionThroughTheLatent() {
        int features = 6, heads = 2, dh = 3, latent = 4, time = 4;
        var config = new LatentAttention.Config(features, heads, dh, 0, latent, 0, 10000, false, 0);
        var random = new Random(3);
        float[] x = new float[time * features];
        for (int i = 0; i < x.length; i++) x[i] = (float) random.nextGaussian() * .5f;
        try (var c = ExecutionContext.cpu(); var mla = new LatentAttention(c, config, 17)) {
            float[] wq = weight(mla, "queryUp.weight"), wd = weight(mla, "kvDown.weight"), wk = weight(mla, "keyUp.weight"),
                    wv = weight(mla, "valueUp.weight"), wo = weight(mla, "output.weight");
            double[][] q = new double[time][], k = new double[time][], v = new double[time][];
            for (int t = 0; t < time; t++) {
                q[t] = linear(x, t * features, features, wq, heads * dh);
                double[] compressed = linear(x, t * features, features, wd, latent);
                float[] cf = new float[latent];
                for (int i = 0; i < latent; i++) cf[i] = (float) compressed[i];
                k[t] = linear(cf, 0, latent, wk, heads * dh);
                v[t] = linear(cf, 0, latent, wv, heads * dh);
            }
            float[] merged = new float[time * heads * dh];
            for (int h = 0; h < heads; h++) {
                for (int t = 0; t < time; t++) {
                    double[] e = new double[t + 1];
                    double total = 0;
                    for (int s = 0; s <= t; s++) {
                        double dot = 0;
                        for (int d = 0; d < dh; d++) dot += q[t][h * dh + d] * k[s][h * dh + d];
                        e[s] = Math.exp(dot / Math.sqrt(dh));
                        total += e[s];
                    }
                    for (int d = 0; d < dh; d++) {
                        double sum = 0;
                        for (int s = 0; s <= t; s++) sum += e[s] / total * v[s][h * dh + d];
                        merged[t * heads * dh + h * dh + d] = (float) sum;
                    }
                }
            }
            try (var xt = c.tensor(x, Shape.of(1, time, features)); var out = mla.forward(xt)) {
                float[] actual = out.toFloatArray();
                for (int t = 0; t < time; t++) {
                    double[] expected = linear(merged, t * heads * dh, heads * dh, wo, features);
                    for (int f = 0; f < features; f++) assertEquals(expected[f], actual[t * features + f], 2e-5, "t=" + t);
                }
            }
        }
    }

    @Test
    void latentAttentionDecodesFromTheLatentCacheAlone() {
        int features = 8, heads = 2, dh = 4, rope = 2, latent = 3, queryLatent = 5, time = 6;
        var config = new LatentAttention.Config(features, heads, dh, rope, latent, queryLatent, 10000, true, 0);
        var random = new Random(4);
        float[] x = new float[2 * time * features];
        for (int i = 0; i < x.length; i++) x[i] = (float) random.nextGaussian();
        try (var c = ExecutionContext.cpu(); var mla = new LatentAttention(c, config, 23);
             var xt = c.tensor(x, Shape.of(2, time, features)); var full = mla.forward(xt);
             var cache = new LatentAttention.LatentCache()) {
            float[] expected = full.toFloatArray();
            // A prefill of two tokens, then one token at a time.
            int[] steps = {2, 1, 1, 1, 1};
            int at = 0;
            float[] decoded = new float[expected.length];
            for (int n : steps) {
                try (var chunk = Ops.slice(xt, 1, at, at + n); var out = mla.decode(chunk, cache, null)) {
                    float[] values = out.toFloatArray();
                    for (int b = 0; b < 2; b++) {
                        System.arraycopy(values, b * n * features, decoded, (b * time + at) * features, n * features);
                    }
                }
                at += n;
            }
            assertArrayEquals(expected, decoded, 2e-5f);
            assertEquals(time, cache.length());
            assertEquals(latent + rope, cache.valuesPerToken(), "only c_KV and the shared rotated key are cached");
        }
        float[] small = new float[3 * features];
        for (int i = 0; i < small.length; i++) small[i] = (float) random.nextGaussian() * .3f;
        try (var c = ExecutionContext.cpu(); var mla = new LatentAttention(c, config, 23)) {
            GradientChecks.check(c, new float[][]{small}, new Shape[]{Shape.of(1, 3, features)}, args -> {
                try (var out = mla.forward(args.get(0)); var sq = Ops.square(out)) {
                    return Ops.sum(sq);
                }
            });
        }
        assertThrows(IllegalArgumentException.class, () -> new LatentAttention.Config(8, 2, 4, 3, 3, 0, 10000, false, 0));
    }
}

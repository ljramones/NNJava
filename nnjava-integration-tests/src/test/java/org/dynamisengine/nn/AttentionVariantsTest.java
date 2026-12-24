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

    @Test
    void lshBucketsFollowReformersHashingRules() {
        int time = 6, features = 4, heads = 2;
        var random = new Random(8);
        float[] v = new float[heads * time * features];
        for (int i = 0; i < v.length; i++) v[i] = (float) random.nextGaussian();
        for (int h = 0; h < heads; h++) {
            int base = h * time * features;
            for (int f = 0; f < features; f++) {
                v[base + features + f] = -v[base + f];          // position 1 is the negation of position 0
                v[base + 3 * features + f] = v[base + f];       // position 3 repeats position 0
            }
        }
        try (var c = ExecutionContext.cpu(); var vectors = c.tensor(v, Shape.of(1, heads, time, features));
             var one = Masks.lsh(vectors, 8, 1, 5, false); var two = Masks.lsh(vectors, 8, 2, 5, false);
             var again = Masks.lsh(vectors, 8, 2, 5, false); var causal = Masks.lsh(vectors, 8, 2, 5, true)) {
            boolean[] m1 = one.toBooleanArray(), m2 = two.toBooleanArray(), mc = causal.toBooleanArray();
            assertArrayEquals(m2, again.toBooleanArray(), "seeded");
            for (int h = 0; h < heads; h++) {
                int row = h * time * time;
                assertTrue(m2[row + 3 * time] && m2[row + 3], "identical vectors share every bucket");
                assertFalse(m2[row + time] || m2[row + 1], "x and -x never share a bucket");
                assertFalse(m2[row + 3 * time + 3], "a position with other keys does not see itself");
                assertTrue(mc[row], "the first position sees only itself");
                for (int q = 0; q < time; q++) {
                    for (int k = 0; k < time; k++) {
                        int at = row + q * time + k;
                        if (q != k) {
                            assertEquals(m2[at], m2[row + k * time + q], "same-bucket attention is symmetric");
                            assertTrue(!m1[at] || m2[at], "a second round only adds keys");
                            assertEquals(k < q && m2[at], mc[at], "causal keeps the earlier same-bucket keys");
                        }
                    }
                }
            }
            assertThrows(IllegalArgumentException.class, () -> Masks.lsh(vectors, 3, 1, 0, false));
        }
    }

    @Test
    void topKSelectionAndTheLightningIndexer() {
        int batch = 2, queries = 4, keys = 6, k = 2;
        long offset = 2;
        var random = new Random(12);
        float[] s = new float[batch * queries * keys];
        for (int i = 0; i < s.length; i++) s[i] = (float) random.nextGaussian();
        s[3] = s[4]; // a tie goes to the earlier key
        try (var c = ExecutionContext.cpu(); var scores = c.tensor(s, Shape.of(batch, queries, keys));
             var mask = Masks.topK(scores, k, true, offset)) {
            boolean[] m = mask.toBooleanArray();
            for (int row = 0; row < batch * queries; row++) {
                int limit = (int) Math.min(keys - 1, offset + row % queries);
                for (int key = 0; key < keys; key++) {
                    int better = 0;
                    for (int other = 0; other <= limit; other++) {
                        float a = s[row * keys + other], b = s[row * keys + key];
                        if (a > b || a == b && other < key) better++;
                    }
                    assertEquals(key <= limit && better < k, m[row * keys + key], "row " + row + " key " + key);
                }
            }
        }
        int features = 5, heads = 3, dimension = 2, time = 3;
        float[] x = new float[time * features];
        for (int i = 0; i < x.length; i++) x[i] = (float) random.nextGaussian() * .5f;
        try (var c = ExecutionContext.cpu(); var indexer = new LightningIndexer(c, features, heads, dimension, 31)) {
            float[] wq = weight(indexer, "query.weight"), wk = weight(indexer, "key.weight"), ww = weight(indexer, "weight.weight");
            try (var xt = c.tensor(x, Shape.of(1, time, features)); var out = indexer.scores(xt, xt)) {
                float[] actual = out.toFloatArray();
                for (int t = 0; t < time; t++) {
                    double[] q = linear(x, t * features, features, wq, heads * dimension), w = linear(x, t * features, features, ww, heads);
                    for (int u = 0; u < time; u++) {
                        double[] kv = linear(x, u * features, features, wk, dimension);
                        double expected = 0;
                        for (int j = 0; j < heads; j++) {
                            double dot = 0;
                            for (int d = 0; d < dimension; d++) dot += q[j * dimension + d] * kv[d];
                            expected += w[j] * Math.max(0, dot);
                        }
                        assertEquals(expected, actual[t * time + u], 1e-6);
                    }
                }
            }
            GradientChecks.check(c, new float[][]{x}, new Shape[]{Shape.of(1, time, features)}, args -> {
                try (var out = indexer.scores(args.get(0), args.get(0)); var sq = Ops.square(out)) {
                    return Ops.sum(sq);
                }
            });
        }
        // With k at least the sequence length, top-k selection is plain causal attention.
        float[] input = new float[5 * 8];
        for (int i = 0; i < input.length; i++) input[i] = (float) random.nextGaussian();
        try (var c = ExecutionContext.cpu(); var attention = new MultiHeadAttention(c, 8, 2, 1, 3);
             var indexer = new LightningIndexer(c, 8, 2, 4, 5); var xt = c.tensor(input, Shape.of(1, 5, 8));
             var scores = indexer.scores(xt, xt); var all = Masks.topK(scores, 5, true, 0);
             var selected = attention.forward(xt, all, true); var plain = attention.forward(xt, null, true)) {
            assertArrayEquals(plain.toFloatArray(), selected.toFloatArray(), 0f);
        }
    }

    private static double elu1(double x) {
        return x > 0 ? x + 1 : Math.exp(x);
    }

    @Test
    void linearAttentionMatchesItsDefinitionAndItsRecurrentForm() {
        int heads = 2, time = 4, d = 3, dv = 2;
        var random = new Random(14);
        float[] q = new float[heads * time * d], k = new float[heads * time * d], v = new float[heads * time * dv];
        for (int i = 0; i < q.length; i++) { q[i] = (float) random.nextGaussian() * .7f; k[i] = (float) random.nextGaussian() * .7f; }
        for (int i = 0; i < v.length; i++) v[i] = (float) random.nextGaussian();
        Shape qs = Shape.of(1, heads, time, d), vs = Shape.of(1, heads, time, dv);
        var map = LinearAttention.eluPlusOne();
        for (boolean causal : new boolean[]{false, true}) {
            double[] expected = new double[heads * time * dv];
            for (int h = 0; h < heads; h++) {
                for (int i = 0; i < time; i++) {
                    double den = 0;
                    double[] num = new double[dv];
                    for (int j = 0; j < (causal ? i + 1 : time); j++) {
                        double kernel = 0;
                        for (int f = 0; f < d; f++) kernel += elu1(q[(h * time + i) * d + f]) * elu1(k[(h * time + j) * d + f]);
                        den += kernel;
                        for (int e = 0; e < dv; e++) num[e] += kernel * v[(h * time + j) * dv + e];
                    }
                    for (int e = 0; e < dv; e++) expected[(h * time + i) * dv + e] = num[e] / den;
                }
            }
            try (var c = ExecutionContext.cpu()) {
                try (var qt = c.tensor(q, qs); var kt = c.tensor(k, qs); var vt = c.tensor(v, vs);
                     var out = LinearAttention.attend(qt, kt, vt, map, causal)) {
                float[] actual = out.toFloatArray();
                for (int i = 0; i < expected.length; i++) assertEquals(expected[i], actual[i], 1e-5, (causal ? "causal " : "") + i);
                if (causal) {
                    try (var state = new LinearAttention.State(map); var first = Ops.slice(qt, 2, 0, 1); var firstK = Ops.slice(kt, 2, 0, 1);
                         var firstV = Ops.slice(vt, 2, 0, 1); var a = state.step(first, firstK, firstV);
                         var rest = Ops.slice(qt, 2, 1, time); var restK = Ops.slice(kt, 2, 1, time); var restV = Ops.slice(vt, 2, 1, time);
                         var b = state.step(rest, restK, restV); var joined = Ops.concat(2, a, b)) {
                        assertArrayEquals(actual, joined.toFloatArray(), 1e-5f, "the recurrent state reproduces causal attention");
                        assertEquals(time, state.length());
                    }
                }
                }
                assertEquals(0, c.liveAllocations(), "no tensor outlives its use");
            }
            try (var c = ExecutionContext.cpu()) {
                GradientChecks.check(c, new float[][]{q.clone(), k.clone(), v.clone()}, new Shape[]{qs, qs, vs}, args -> {
                    try (var out = LinearAttention.attend(args.get(0), args.get(1), args.get(2), map, causal); var sq = Ops.square(out)) {
                        return Ops.sum(sq);
                    }
                });
            }
        }
    }

    @Test
    void performerFeaturesApproximateSoftmaxAttention() {
        int heads = 2, time = 5, d = 4;
        var random = new Random(15);
        float[] q = new float[heads * time * d], k = new float[heads * time * d], v = new float[heads * time * d];
        for (int i = 0; i < q.length; i++) {
            q[i] = (float) random.nextGaussian() * .4f;
            k[i] = (float) random.nextGaussian() * .4f;
            v[i] = (float) random.nextGaussian();
        }
        Shape s = Shape.of(1, heads, time, d);
        try (var c = ExecutionContext.cpu(); var qt = c.tensor(q, s); var kt = c.tensor(k, s); var vt = c.tensor(v, s)) {
            for (boolean orthogonal : new boolean[]{true, false}) {
                for (boolean causal : new boolean[]{false, true}) {
                    try (var performer = new LinearAttention.Performer(c, d, 8192, orthogonal, 77);
                         var approximate = LinearAttention.attend(qt, kt, vt, performer, causal);
                         var exact = Attention.scaledDotProduct(qt, kt, vt, null, causal)) {
                        float[] a = approximate.toFloatArray(), e = exact.toFloatArray();
                        for (int i = 0; i < a.length; i++) {
                            assertEquals(e[i], a[i], 0.03, "orthogonal=" + orthogonal + " causal=" + causal + " element " + i);
                        }
                    }
                }
            }
            try (var performer = new LinearAttention.Performer(c, d, 16, true, 1); var features = performer.apply(qt)) {
                assertEquals(Shape.of(1, heads, time, 16), features.shape());
                for (float value : features.toFloatArray()) assertTrue(value > 0, "FAVOR+ features are positive");
            }
        }
    }
}

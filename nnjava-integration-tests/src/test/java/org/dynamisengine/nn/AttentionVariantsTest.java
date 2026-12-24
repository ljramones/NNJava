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

    /** A double-precision reference for every fast-weight rule, written from the papers' recurrences. */
    private static double[] fastWeightReference(FastWeightMemory.Rule rule, int heads, int time, int d, int dv, float[] q, float[] k,
            float[] v, float[] beta, float[] gate, double epsilon) {
        boolean perChannel = rule == FastWeightMemory.Rule.FALCON_2 || rule == FastWeightMemory.Rule.FALCON_2A;
        int betaWidth = perChannel ? dv : 1;
        double[] out = new double[heads * time * dv];
        for (int h = 0; h < heads; h++) {
            double[][] s = new double[d][dv];
            double[] previous = null;
            for (int t = 0; t < time; t++) {
                int row = h * time + t;
                double[] key = new double[d], value = new double[dv], b = new double[dv];
                for (int i = 0; i < d; i++) key[i] = k[row * d + i];
                for (int j = 0; j < dv; j++) {
                    value[j] = v[row * dv + j];
                    b[j] = beta == null ? 0 : beta[row * betaWidth + (perChannel ? j : 0)];
                }
                double g = gate == null || rule == FastWeightMemory.Rule.GATED_LINEAR ? 0 : gate[row];
                switch (rule) {
                    case LINEAR -> {
                        for (int i = 0; i < d; i++) for (int j = 0; j < dv; j++) s[i][j] += key[i] * value[j];
                    }
                    case GATED_LINEAR -> {
                        for (int i = 0; i < d; i++) for (int j = 0; j < dv; j++) s[i][j] = gate[row * d + i] * s[i][j] + key[i] * value[j];
                    }
                    case DELTA, GATED_DELTA -> {
                        double[] predicted = new double[dv];
                        for (int i = 0; i < d; i++) for (int j = 0; j < dv; j++) predicted[j] += s[i][j] * key[i];
                        double alpha = rule == FastWeightMemory.Rule.DELTA ? 1 : g;
                        for (int i = 0; i < d; i++) {
                            for (int j = 0; j < dv; j++) {
                                // DeltaNet: S + β k (v − Sᵀk)ᵀ;  gated: α (S − β k (Sᵀk)ᵀ) + β k vᵀ
                                s[i][j] = rule == FastWeightMemory.Rule.DELTA
                                        ? s[i][j] + b[0] * key[i] * (value[j] - predicted[j])
                                        : alpha * (s[i][j] - b[0] * key[i] * predicted[j]) + b[0] * key[i] * value[j];
                            }
                        }
                    }
                    default -> {
                        if (previous != null) {
                            double energy = 0;
                            for (double x : previous) energy += x * x;
                            double[] predicted = new double[dv];
                            for (int i = 0; i < d; i++) for (int j = 0; j < dv; j++) predicted[j] += s[i][j] * previous[i];
                            boolean residual = rule == FastWeightMemory.Rule.FALCON_1 || rule == FastWeightMemory.Rule.FALCON_2;
                            for (int j = 0; j < dv; j++) {
                                double eta = b[j] / (energy + g + epsilon);
                                double target = residual ? value[j] - predicted[j] : value[j];
                                for (int i = 0; i < d; i++) s[i][j] = (1 - eta * g) * s[i][j] + eta * previous[i] * target;
                            }
                        }
                        previous = key;
                    }
                }
                for (int j = 0; j < dv; j++) {
                    double sum = 0;
                    for (int i = 0; i < d; i++) sum += s[i][j] * q[row * d + i];
                    out[row * dv + j] = sum;
                }
            }
        }
        return out;
    }

    private static float[] uniform(Random random, int count, double low, double high) {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float) (low + (high - low) * random.nextDouble());
        return values;
    }

    @Test
    void fastWeightRulesFollowTheirRecurrences() {
        int heads = 2, time = 6, d = 3, dv = 2;
        float epsilon = 1e-3f;
        var random = new Random(16);
        for (var rule : FastWeightMemory.Rule.values()) {
            boolean perChannel = rule == FastWeightMemory.Rule.FALCON_2 || rule == FastWeightMemory.Rule.FALCON_2A;
            boolean falcon = rule.name().startsWith("FALCON");
            float[] q = uniform(random, heads * time * d, -1, 1), k = uniform(random, heads * time * d, -1, 1);
            float[] v = uniform(random, heads * time * dv, -1, 1);
            boolean gatedLinear = rule == FastWeightMemory.Rule.GATED_LINEAR;
            int gateWidth = gatedLinear ? d : 1;
            float[] beta = rule == FastWeightMemory.Rule.LINEAR || gatedLinear ? null
                    : uniform(random, heads * time * (perChannel ? dv : 1), falcon ? 0.2 : 0.1, falcon ? 1.8 : 0.9);
            float[] gate = falcon ? uniform(random, heads * time, 0, 0.5)
                    : rule == FastWeightMemory.Rule.GATED_DELTA || gatedLinear ? uniform(random, heads * time * gateWidth, 0.5, 1) : null;
            double[] expected = fastWeightReference(rule, heads, time, d, dv, q, k, v, beta, gate, epsilon);
            Shape qs = Shape.of(1, heads, time, d), vs = Shape.of(1, heads, time, dv);
            Shape bs = Shape.of(1, heads, time, perChannel ? dv : 1), gs = Shape.of(1, heads, time, gateWidth);
            try (var c = ExecutionContext.cpu()) {
                try (var qt = c.tensor(q, qs); var kt = c.tensor(k, qs); var vt = c.tensor(v, vs);
                     var bt = beta == null ? null : c.tensor(beta, bs); var gt = gate == null ? null : c.tensor(gate, gs);
                     var state = new FastWeightMemory.State(rule, epsilon); var whole = state.scan(qt, kt, vt, bt, gt)) {
                    float[] actual = whole.toFloatArray();
                    for (int i = 0; i < expected.length; i++) assertEquals(expected[i], actual[i], 1e-5, rule + " element " + i);
                    assertEquals(time, state.length());
                    // the same tokens in two calls carry the state, including Falcon's previous key, across the boundary
                    try (var chunked = new FastWeightMemory.State(rule, epsilon); var a = scanRange(chunked, qt, kt, vt, bt, gt, 0, 2);
                         var b = scanRange(chunked, qt, kt, vt, bt, gt, 2, time); var joined = Ops.concat(2, a, b)) {
                        assertArrayEquals(actual, joined.toFloatArray(), 1e-6f, rule + " in two calls");
                    }
                }
                assertEquals(0, c.liveAllocations(), rule + ": no tensor outlives its use");
            }
            if (rule == FastWeightMemory.Rule.GATED_DELTA || rule == FastWeightMemory.Rule.FALCON_1 || rule == FastWeightMemory.Rule.FALCON_2A) {
                // finite differences in float32 need a bounded step size: λ ≥ 0.3 keeps Falcon's η = β/(‖x‖² + λ + ε) moderate
                int steps = 3;
                float[][] values = {uniform(random, heads * steps * d, -1, 1), uniform(random, heads * steps * d, -1, 1),
                        uniform(random, heads * steps * dv, -1, 1), uniform(random, heads * steps * (perChannel ? dv : 1), 0.2, 1.0),
                        falcon ? uniform(random, heads * steps, 0.3, 0.5) : uniform(random, heads * steps, 0.5, 1)};
                Shape[] shapes = {Shape.of(1, heads, steps, d), Shape.of(1, heads, steps, d), Shape.of(1, heads, steps, dv),
                        Shape.of(1, heads, steps, perChannel ? dv : 1), Shape.of(1, heads, steps, 1)};
                try (var c = ExecutionContext.cpu()) {
                    GradientChecks.check(c, values, shapes, args -> {
                        try (var state = new FastWeightMemory.State(rule, epsilon);
                             var out = state.scan(args.get(0), args.get(1), args.get(2), args.get(3), args.get(4)); var sq = Ops.square(out)) {
                            return Ops.sum(sq);
                        }
                    });
                }
            }
            if (gatedLinear) {
                int steps = 3;
                float[][] values = {uniform(random, heads * steps * d, -1, 1), uniform(random, heads * steps * d, -1, 1),
                        uniform(random, heads * steps * dv, -1, 1), uniform(random, heads * steps * d, 0.5, 1)};
                Shape[] shapes = {Shape.of(1, heads, steps, d), Shape.of(1, heads, steps, d), Shape.of(1, heads, steps, dv),
                        Shape.of(1, heads, steps, d)};
                try (var c = ExecutionContext.cpu()) {
                    GradientChecks.check(c, values, shapes, args -> {
                        try (var state = new FastWeightMemory.State(rule, 0f);
                             var out = state.scan(args.get(0), args.get(1), args.get(2), null, args.get(3)); var sq = Ops.square(out)) {
                            return Ops.sum(sq);
                        }
                    });
                }
            }
        }
    }

    private static Tensor scanRange(FastWeightMemory.State state, Tensor q, Tensor k, Tensor v, Tensor beta, Tensor gate, int from, int to) {
        try (var qs = Ops.slice(q, 2, from, to); var ks = Ops.slice(k, 2, from, to); var vs = Ops.slice(v, 2, from, to);
             var bs = beta == null ? null : Ops.slice(beta, 2, from, to); var gs = gate == null ? null : Ops.slice(gate, 2, from, to)) {
            return state.scan(qs, ks, vs, bs, gs);
        }
    }

    @Test
    void falconOneWithUnitGainWritesAnExactNextLatentPrediction() {
        // NLMS with β = 1, λ = 0, ε = 0 makes S_tᵀ x_t = y_t: reading with the previous key returns the current value.
        int time = 5, d = 4, dv = 3;
        var random = new Random(17);
        float[] k = uniform(random, time * d, -1, 1), v = uniform(random, time * dv, -1, 1);
        float[] q = new float[time * d];
        for (int t = 1; t < time; t++) System.arraycopy(k, (t - 1) * d, q, t * d, d);
        float[] beta = new float[time], gate = new float[time];
        java.util.Arrays.fill(beta, 1f);
        try (var c = ExecutionContext.cpu(); var qt = c.tensor(q, Shape.of(1, 1, time, d)); var kt = c.tensor(k, Shape.of(1, 1, time, d));
             var vt = c.tensor(v, Shape.of(1, 1, time, dv)); var bt = c.tensor(beta, Shape.of(1, 1, time, 1));
             var gt = c.tensor(gate, Shape.of(1, 1, time, 1)); var state = new FastWeightMemory.State(FastWeightMemory.Rule.FALCON_1, 0f);
             var out = state.scan(qt, kt, vt, bt, gt)) {
            float[] actual = out.toFloatArray();
            for (int j = 0; j < dv; j++) assertEquals(0, actual[j], 0, "nothing is written at the first step");
            for (int t = 1; t < time; t++) {
                for (int j = 0; j < dv; j++) assertEquals(v[t * dv + j], actual[t * dv + j], 2e-5, "step " + t);
            }
        }
    }

    @Test
    void linformerAttendsOverSequenceProjectedKeysAndValues() {
        int heads = 2, n = 6, k = 3, d = 4;
        var random = new Random(18);
        float[] q = uniform(random, heads * n * d, -1, 1), key = uniform(random, heads * n * d, -1, 1), v = uniform(random, heads * n * d, -1, 1);
        Shape s = Shape.of(1, heads, n, d);
        for (boolean shared : new boolean[]{false, true}) {
            try (var c = ExecutionContext.cpu()) {
                try (var linformer = new LinformerAttention(c, n, k, shared, 31); var qt = c.tensor(q, s); var kt = c.tensor(key, s);
                     var vt = c.tensor(v, s); var out = linformer.attend(qt, kt, vt, null)) {
                    assertEquals(shared ? 1 : 2, linformer.namedParameters().size());
                    float[] e = weight(linformer, "key.weight"), f = weight(linformer, shared ? "key.weight" : "value.weight");
                    float[] actual = out.toFloatArray();
                    for (int h = 0; h < heads; h++) {
                        double[][] pk = new double[k][d], pv = new double[k][d];
                        for (int r = 0; r < k; r++) {
                            for (int t = 0; t < n; t++) {
                                for (int x = 0; x < d; x++) {
                                    pk[r][x] += e[r * n + t] * key[(h * n + t) * d + x];
                                    pv[r][x] += f[r * n + t] * v[(h * n + t) * d + x];
                                }
                            }
                        }
                        for (int t = 0; t < n; t++) {
                            double[] scores = new double[k];
                            double max = Double.NEGATIVE_INFINITY, total = 0;
                            for (int r = 0; r < k; r++) {
                                for (int x = 0; x < d; x++) scores[r] += q[(h * n + t) * d + x] * pk[r][x];
                                scores[r] /= Math.sqrt(d);
                                max = Math.max(max, scores[r]);
                            }
                            for (int r = 0; r < k; r++) total += scores[r] = Math.exp(scores[r] - max);
                            for (int x = 0; x < d; x++) {
                                double expected = 0;
                                for (int r = 0; r < k; r++) expected += scores[r] / total * pv[r][x];
                                assertEquals(expected, actual[(h * n + t) * d + x], 1e-5, "shared=" + shared);
                            }
                        }
                    }
                    try (var wrong = c.tensor(new float[heads * (n - 1) * d], Shape.of(1, heads, n - 1, d))) {
                        assertThrows(IllegalArgumentException.class, () -> linformer.attend(wrong, wrong, wrong, null));
                    }
                }
                assertEquals(0, c.liveAllocations(), "no tensor outlives its use");
            }
            try (var c = ExecutionContext.cpu(); var linformer = new LinformerAttention(c, n, k, shared, 31)) {
                GradientChecks.check(c, new float[][]{q.clone(), key.clone(), v.clone()}, new Shape[]{s, s, s}, args -> {
                    try (var out = linformer.attend(args.get(0), args.get(1), args.get(2), null); var sq = Ops.square(out)) {
                        return Ops.sum(sq);
                    }
                });
            }
        }
    }

    @Test
    void streamingMaskKeepsSinksAndARecentWindow() {
        try (var c = ExecutionContext.cpu()) {
            assertMask(expected(4, 12, 8, (q, k) -> k <= q && (k < 2 || q - k < 3)), Masks.streaming(c, 4, 12, 8, 2, 3));
            assertMask(expected(5, 5, 0, (q, k) -> k <= q), Masks.streaming(c, 5, 5, 0, 0, 5));
            assertThrows(IllegalArgumentException.class, () -> Masks.streaming(c, 2, 2, 0, 1, 0));
            assertEquals(0, c.liveAllocations());
        }
    }

    @Test
    void alibiAndSinkLogitsBiasTheSoftmaxAsDefined() {
        double[] eight = BiasedAttention.alibiSlopes(8), six = BiasedAttention.alibiSlopes(6);
        for (int h = 0; h < 8; h++) assertEquals(Math.pow(2, -(h + 1)), eight[h], 0);
        assertArrayEquals(new double[]{Math.pow(2, -2), Math.pow(2, -4), Math.pow(2, -6), Math.pow(2, -8), Math.pow(2, -1), Math.pow(2, -3)}, six, 0);

        int heads = 2, time = 5, d = 3;
        var random = new Random(19);
        float[] q = uniform(random, heads * time * d, -1, 1), k = uniform(random, heads * time * d, -1, 1), v = uniform(random, heads * time * d, -1, 1);
        float[] sinks = {0.7f, -1.2f};
        Shape s = Shape.of(1, heads, time, d);
        double[] slopes = BiasedAttention.alibiSlopes(heads);
        double[] expected = new double[heads * time * d];
        for (int h = 0; h < heads; h++) {
            for (int i = 0; i < time; i++) {
                double[] w = new double[i + 1];
                double total = Math.exp(sinks[h]);
                for (int j = 0; j <= i; j++) {
                    double score = 0;
                    for (int x = 0; x < d; x++) score += q[(h * time + i) * d + x] * k[(h * time + j) * d + x];
                    w[j] = Math.exp(score / Math.sqrt(d) - slopes[h] * (i - j));
                    total += w[j];
                }
                for (int x = 0; x < d; x++) {
                    double sum = 0;
                    for (int j = 0; j <= i; j++) sum += w[j] / total * v[(h * time + j) * d + x];
                    expected[(h * time + i) * d + x] = sum;
                }
            }
        }
        try (var c = ExecutionContext.cpu()) {
            try (var qt = c.tensor(q, s); var kt = c.tensor(k, s); var vt = c.tensor(v, s); var st = c.tensor(sinks, Shape.of(heads));
                 var causal = Masks.causal(c, time, time, 0); var bias = BiasedAttention.alibi(c, heads, time, time, 0);
                 var out = BiasedAttention.attend(qt, kt, vt, bias, causal, st);
                 var plain = BiasedAttention.attend(qt, kt, vt, null, causal, null);
                 var reference = Attention.scaledDotProduct(qt, kt, vt, null, true)) {
                float[] actual = out.toFloatArray();
                for (int i = 0; i < expected.length; i++) assertEquals(expected[i], actual[i], 1e-5, "element " + i);
                assertArrayEquals(reference.toFloatArray(), plain.toFloatArray(), 1e-6f, "no bias and no sinks is ordinary attention");
                try (var shifted = BiasedAttention.alibi(c, heads, 2, time, 3)) {
                    float[] values = shifted.toFloatArray();
                    assertEquals((float) (-slopes[1] * (4 - 1)), values[(1 * 2 + 1) * time + 1], 1e-7f, "query offsets shift ALiBi distances");
                }
            }
            assertEquals(0, c.liveAllocations(), "no tensor outlives its use");
        }
        try (var c = ExecutionContext.cpu()) {
            GradientChecks.check(c, new float[][]{q.clone(), k.clone(), v.clone(), sinks.clone()}, new Shape[]{s, s, s, Shape.of(heads)}, args -> {
                try (var causal = Masks.causal(c, time, time, 0); var bias = BiasedAttention.alibi(c, heads, time, time, 0);
                     var out = BiasedAttention.attend(args.get(0), args.get(1), args.get(2), bias, causal, args.get(3)); var sq = Ops.square(out)) {
                    return Ops.sum(sq);
                }
            });
        }
    }

    private static double sigmoid(double x) {
        return 1 / (1 + Math.exp(-x));
    }

    @Test
    void squeezeExcitationRescalesChannelsByTheirGatedMeans() {
        int batch = 2, channels = 3, hidden = 2, positions = 4;
        var random = new Random(20);
        float[] x = uniform(random, batch * channels * positions, -1, 1);
        Shape s = Shape.of(batch, channels, 2, 2);
        try (var c = ExecutionContext.cpu()) {
            try (var se = new SqueezeExcitation(c, channels, hidden, 41); var input = c.tensor(x, s); var out = se.forward(input)) {
                float[] w1 = weight(se, "reduce.weight"), b1 = weight(se, "reduce.bias"), w2 = weight(se, "expand.weight"), b2 = weight(se, "expand.bias");
                float[] actual = out.toFloatArray();
                for (int b = 0; b < batch; b++) {
                    double[] z = new double[channels];
                    for (int ch = 0; ch < channels; ch++) {
                        for (int p = 0; p < positions; p++) z[ch] += x[(b * channels + ch) * positions + p] / positions;
                    }
                    double[] h = new double[hidden];
                    for (int o = 0; o < hidden; o++) {
                        h[o] = b1[o];
                        for (int ch = 0; ch < channels; ch++) h[o] += w1[o * channels + ch] * z[ch];
                        h[o] = Math.max(0, h[o]);
                    }
                    for (int ch = 0; ch < channels; ch++) {
                        double logit = b2[ch];
                        for (int o = 0; o < hidden; o++) logit += w2[ch * hidden + o] * h[o];
                        for (int p = 0; p < positions; p++) {
                            int i = (b * channels + ch) * positions + p;
                            assertEquals(x[i] * sigmoid(logit), actual[i], 1e-6, "element " + i);
                        }
                    }
                }
            }
            assertEquals(0, c.liveAllocations(), "no tensor outlives its use");
        }
        try (var c = ExecutionContext.cpu(); var se = new SqueezeExcitation(c, channels, hidden, 41)) {
            GradientChecks.check(c, new float[][]{x.clone()}, new Shape[]{s}, args -> {
                try (var out = se.forward(args.get(0)); var sq = Ops.square(out)) {
                    return Ops.sum(sq);
                }
            });
        }
    }

    @Test
    void graphAttentionFollowsTheGatEquations() {
        int nodes = 4, features = 3, heads = 2, outputs = 2;
        var random = new Random(21);
        float[] h = uniform(random, nodes * features, -1, 1);
        boolean[] adjacency = new boolean[nodes * nodes];
        for (int i = 0; i < nodes; i++) {
            adjacency[i * nodes + i] = true;
            adjacency[i * nodes + (i + 1) % nodes] = true;
            adjacency[((i + 1) % nodes) * nodes + i] = true;
        }
        adjacency[0 * nodes + 2] = true; // one directed extra edge
        for (boolean concatenate : new boolean[]{true, false}) {
            try (var c = ExecutionContext.cpu()) {
                try (var gat = new GraphAttention(c, features, outputs, heads, concatenate, 43); var input = c.tensor(h, Shape.of(1, nodes, features));
                     var adj = c.tensor(adjacency, Shape.of(1, 1, nodes, nodes)); var out = gat.forward(input, adj)) {
                    float[] w = weight(gat, "weight.weight"), a = weight(gat, "source"), b = weight(gat, "target");
                    double[][][] wh = new double[heads][nodes][outputs];
                    for (int hd = 0; hd < heads; hd++) {
                        for (int i = 0; i < nodes; i++) {
                            for (int f = 0; f < outputs; f++) {
                                for (int x = 0; x < features; x++) wh[hd][i][f] += w[(hd * outputs + f) * features + x] * h[i * features + x];
                            }
                        }
                    }
                    double[][][] result = new double[nodes][heads][outputs];
                    for (int hd = 0; hd < heads; hd++) {
                        for (int i = 0; i < nodes; i++) {
                            double[] e = new double[nodes];
                            double max = Double.NEGATIVE_INFINITY, total = 0;
                            for (int j = 0; j < nodes; j++) {
                                if (!adjacency[i * nodes + j]) continue;
                                double score = 0;
                                for (int f = 0; f < outputs; f++) score += a[hd * outputs + f] * wh[hd][i][f] + b[hd * outputs + f] * wh[hd][j][f];
                                e[j] = score > 0 ? score : 0.2 * score;
                                max = Math.max(max, e[j]);
                            }
                            for (int j = 0; j < nodes; j++) if (adjacency[i * nodes + j]) total += e[j] = Math.exp(e[j] - max);
                            for (int j = 0; j < nodes; j++) {
                                if (!adjacency[i * nodes + j]) continue;
                                for (int f = 0; f < outputs; f++) result[i][hd][f] += e[j] / total * wh[hd][j][f];
                            }
                        }
                    }
                    float[] actual = out.toFloatArray();
                    assertEquals(Shape.of(1, nodes, concatenate ? heads * outputs : outputs), out.shape());
                    for (int i = 0; i < nodes; i++) {
                        for (int f = 0; f < outputs; f++) {
                            if (concatenate) {
                                for (int hd = 0; hd < heads; hd++) {
                                    assertEquals(result[i][hd][f], actual[(i * heads + hd) * outputs + f], 1e-6, "node " + i);
                                }
                            } else {
                                double mean = 0;
                                for (int hd = 0; hd < heads; hd++) mean += result[i][hd][f] / heads;
                                assertEquals(mean, actual[i * outputs + f], 1e-6, "node " + i);
                            }
                        }
                    }
                }
                assertEquals(0, c.liveAllocations(), "no tensor outlives its use");
            }
        }
        try (var c = ExecutionContext.cpu(); var gat = new GraphAttention(c, features, outputs, heads, true, 43);
             var adj = c.tensor(adjacency, Shape.of(1, 1, nodes, nodes))) {
            GradientChecks.check(c, new float[][]{h.clone()}, new Shape[]{Shape.of(1, nodes, features)}, args -> {
                try (var out = gat.forward(args.get(0), adj); var sq = Ops.square(out)) {
                    return Ops.sum(sq);
                }
            });
        }
    }

    @Test
    void axialAttentionIsRowThenColumnMaskedSelfAttention() {
        int height = 2, width = 3, features = 4;
        var random = new Random(22);
        float[] x = uniform(random, height * width * features, -1, 1);
        var config = new MultiHeadAttention.Config(features, 2, 2, false, false, 10_000, 0f);
        boolean[] sameRow = new boolean[height * width * height * width], sameColumn = new boolean[sameRow.length];
        for (int p = 0; p < height * width; p++) {
            for (int q = 0; q < height * width; q++) {
                sameRow[p * height * width + q] = p / width == q / width;
                sameColumn[p * height * width + q] = p % width == q % width;
            }
        }
        try (var c = ExecutionContext.cpu()) {
            try (var axial = new AxialAttention(c, config, 51); var rowReference = new MultiHeadAttention(c, config, 51);
                 var columnReference = new MultiHeadAttention(c, config, 56); var grid = c.tensor(x, Shape.of(1, height, width, features));
                 var flat = c.tensor(x, Shape.of(1, height * width, features));
                 var rowMask = c.tensor(sameRow, Shape.of(1, 1, height * width, height * width));
                 var columnMask = c.tensor(sameColumn, Shape.of(1, 1, height * width, height * width));
                 var rows = axial.rows(grid); var expectedRows = rowReference.forward(flat, rowMask, false);
                 var both = axial.forward(grid); var expectedBoth = columnReference.forward(expectedRows, columnMask, false)) {
                assertArrayEquals(expectedRows.toFloatArray(), rows.toFloatArray(), 1e-6f, "rows");
                assertArrayEquals(expectedBoth.toFloatArray(), both.toFloatArray(), 1e-6f, "rows then columns");
                assertEquals(Shape.of(1, height, width, features), both.shape());
            }
            assertEquals(0, c.liveAllocations(), "no tensor outlives its use");
        }
        try (var c = ExecutionContext.cpu(); var axial = new AxialAttention(c, config, 51)) {
            GradientChecks.check(c, new float[][]{x.clone()}, new Shape[]{Shape.of(1, height, width, features)}, args -> {
                try (var out = axial.forward(args.get(0)); var sq = Ops.square(out)) {
                    return Ops.sum(sq);
                }
            });
        }
    }

    @Test
    void tiledFlashAndRingAttentionAreExactAttention() {
        int heads = 2, time = 7, d = 3;
        var random = new Random(23);
        float[] q = uniform(random, heads * time * d, -2, 2), k = uniform(random, heads * time * d, -2, 2), v = uniform(random, heads * time * d, -1, 1);
        Shape s = Shape.of(1, heads, time, d);
        try (var c = ExecutionContext.cpu()) {
            try (var qt = c.tensor(q, s); var kt = c.tensor(k, s); var vt = c.tensor(v, s)) {
                for (boolean causal : new boolean[]{false, true}) {
                    try (var exact = Attention.scaledDotProduct(qt, kt, vt, null, causal)) {
                        float[] expected = exact.toFloatArray();
                        // aligned, misaligned (rows with no key in a tile), single-row and whole-sequence tilings
                        for (int[] blocks : new int[][]{{2, 2}, {4, 3}, {3, 5}, {1, 1}, {7, 7}, {16, 2}}) {
                            try (var tiled = TiledAttention.flash(qt, kt, vt, causal, blocks[0], blocks[1])) {
                                assertArrayEquals(expected, tiled.toFloatArray(), 1e-6f, "causal=" + causal + " blocks " + blocks[0] + "x" + blocks[1]);
                            }
                        }
                    }
                }
            }
            assertEquals(0, c.liveAllocations(), "no tensor outlives its use");

            int devices = 3, shard = 2, length = devices * shard;
            float[] rq = uniform(random, heads * length * d, -2, 2), rk = uniform(random, heads * length * d, -2, 2), rv = uniform(random, heads * length * d, -1, 1);
            Shape full = Shape.of(1, heads, length, d);
            try (var qt = c.tensor(rq, full); var kt = c.tensor(rk, full); var vt = c.tensor(rv, full)) {
                for (boolean causal : new boolean[]{false, true}) {
                    var qs = new java.util.ArrayList<Tensor>();
                    var ks = new java.util.ArrayList<Tensor>();
                    var vs = new java.util.ArrayList<Tensor>();
                    for (int i = 0; i < devices; i++) {
                        qs.add(Ops.slice(qt, 2, i * shard, (i + 1) * shard));
                        ks.add(Ops.slice(kt, 2, i * shard, (i + 1) * shard));
                        vs.add(Ops.slice(vt, 2, i * shard, (i + 1) * shard));
                    }
                    Tensor[] outputs = TiledAttention.ring(qs, ks, vs, causal);
                    try (var exact = Attention.scaledDotProduct(qt, kt, vt, null, causal); var joined = Ops.concat(2, outputs)) {
                        assertArrayEquals(exact.toFloatArray(), joined.toFloatArray(), 1e-6f, "ring, causal=" + causal);
                    } finally {
                        for (Tensor output : outputs) output.close();
                        for (var list : java.util.List.of(qs, ks, vs)) for (Tensor shardTensor : list) shardTensor.close();
                    }
                }
            }
            assertEquals(0, c.liveAllocations(), "no tensor outlives its use");
        }
        try (var c = ExecutionContext.cpu()) {
            for (boolean causal : new boolean[]{false, true}) {
                GradientChecks.check(c, new float[][]{q.clone(), k.clone(), v.clone()}, new Shape[]{s, s, s}, args -> {
                    try (var out = TiledAttention.flash(args.get(0), args.get(1), args.get(2), causal, 4, 3); var sq = Ops.square(out)) {
                        return Ops.sum(sq);
                    }
                });
            }
        }
    }

    /** y_t = x_t Wᵀ (+ b) for every token, W stored [outputs, inputs]. */
    private static double[][] project(float[] x, int time, int inputs, float[] w, float[] bias, int outputs) {
        double[][] y = new double[time][];
        for (int t = 0; t < time; t++) {
            y[t] = linear(x, t * inputs, inputs, w, outputs);
            if (bias != null) for (int o = 0; o < outputs; o++) y[t][o] += bias[o];
        }
        return y;
    }

    /** softmax(q·k/√d) v over the listed key positions; zero when none. */
    private static double[] attendTo(double[] q, int qOffset, double[][] keys, double[][] values, int kvOffset, int d, java.util.List<Integer> positions) {
        double[] out = new double[d];
        if (positions.isEmpty()) return out;
        double[] w = new double[positions.size()];
        double max = Double.NEGATIVE_INFINITY, total = 0;
        for (int n = 0; n < w.length; n++) {
            for (int x = 0; x < d; x++) w[n] += q[qOffset + x] * keys[positions.get(n)][kvOffset + x];
            w[n] /= Math.sqrt(d);
            max = Math.max(max, w[n]);
        }
        for (int n = 0; n < w.length; n++) total += w[n] = Math.exp(w[n] - max);
        for (int n = 0; n < w.length; n++) for (int x = 0; x < d; x++) out[x] += w[n] / total * values[positions.get(n)][kvOffset + x];
        return out;
    }

    @Test
    void nativeSparseAttentionCombinesItsThreeGatedBranches() {
        int time = 10, features = 6, heads = 4, groups = 2, dk = 3, block = 2, selected = 4, window = 3;
        var config = new NativeSparseAttention.Config(features, heads, groups, dk, block, selected, window);
        var random = new Random(24);
        float[] x = uniform(random, time * features, -1, 1);
        try (var c = ExecutionContext.cpu()) {
            try (var nsa = new NativeSparseAttention(c, config, 61); var input = c.tensor(x, Shape.of(1, time, features));
                 var out = nsa.forward(input)) {
                double[][] q = project(x, time, features, weight(nsa, "query.weight"), null, heads * dk);
                double[][] kc = project(x, time, features, weight(nsa, "keyCompress.weight"), null, groups * dk);
                double[][] vc = project(x, time, features, weight(nsa, "valueCompress.weight"), null, groups * dk);
                double[][] ks = project(x, time, features, weight(nsa, "keySelect.weight"), null, groups * dk);
                double[][] vs = project(x, time, features, weight(nsa, "valueSelect.weight"), null, groups * dk);
                double[][] kw = project(x, time, features, weight(nsa, "keyWindow.weight"), null, groups * dk);
                double[][] vw = project(x, time, features, weight(nsa, "valueWindow.weight"), null, groups * dk);
                double[][] gates = project(x, time, features, weight(nsa, "gate.weight"), weight(nsa, "gate.bias"), heads * 3);
                float[] phiK = weight(nsa, "compressKeys.weight"), phiV = weight(nsa, "compressValues.weight");
                float[] posK = weight(nsa, "keyPosition"), posV = weight(nsa, "valuePosition");
                int blocks = time / block;
                // compressed keys and values per block, laid out [block][group*dk] like the token projections
                double[][] ck = new double[blocks][groups * dk], cv = new double[blocks][groups * dk];
                for (int j = 0; j < blocks; j++) {
                    for (int g = 0; g < groups; g++) {
                        float[] fk = new float[block * dk], fv = new float[block * dk];
                        for (int r = 0; r < block; r++) {
                            for (int e = 0; e < dk; e++) {
                                fk[r * dk + e] = (float) (kc[j * block + r][g * dk + e] + posK[r * dk + e]);
                                fv[r * dk + e] = (float) (vc[j * block + r][g * dk + e] + posV[r * dk + e]);
                            }
                        }
                        double[] a = linear(fk, 0, block * dk, phiK, dk), b = linear(fv, 0, block * dk, phiV, dk);
                        System.arraycopy(a, 0, ck[j], g * dk, dk);
                        System.arraycopy(b, 0, cv[j], g * dk, dk);
                    }
                }
                int[][][][] chosen = nsa.selectedBlocks(input);
                double[] merged = new double[time * heads * dk];
                for (int i = 0; i < time; i++) {
                    int current = i / block;
                    for (int g = 0; g < groups; g++) {
                        // independent ranking: group-summed compression probabilities over complete blocks
                        var visibleBlocks = new java.util.ArrayList<Integer>();
                        for (int j = 0; j < blocks && (j + 1) * block - 1 <= i; j++) visibleBlocks.add(j);
                        double[] importance = new double[visibleBlocks.size()];
                        for (int h = g * (heads / groups); h < (g + 1) * (heads / groups); h++) {
                            double[] s = new double[importance.length];
                            double max = Double.NEGATIVE_INFINITY, total = 0;
                            for (int j = 0; j < s.length; j++) {
                                for (int e = 0; e < dk; e++) s[j] += q[i][h * dk + e] * ck[j][g * dk + e];
                                s[j] /= Math.sqrt(dk);
                                max = Math.max(max, s[j]);
                            }
                            for (int j = 0; j < s.length; j++) total += s[j] = Math.exp(s[j] - max);
                            for (int j = 0; j < s.length; j++) importance[j] += s[j] / total;
                        }
                        var expectedBlocks = new java.util.TreeSet<Integer>(java.util.List.of(0, current));
                        if (current > 0) expectedBlocks.add(current - 1);
                        var ranked = new java.util.ArrayList<>(visibleBlocks);
                        ranked.sort((a, b) -> Double.compare(importance[b], importance[a]));
                        for (int j : ranked) if (expectedBlocks.size() < selected) expectedBlocks.add(j);
                        var actualBlocks = new java.util.TreeSet<Integer>();
                        for (int j : chosen[0][g][i]) actualBlocks.add(j);
                        assertEquals(expectedBlocks, actualBlocks, "query " + i + " group " + g);
                        assertTrue(actualBlocks.size() <= selected);
                    }
                    for (int h = 0; h < heads; h++) {
                        int g = h / (heads / groups);
                        var compressedPositions = new java.util.ArrayList<Integer>();
                        for (int j = 0; j < blocks && (j + 1) * block - 1 <= i; j++) compressedPositions.add(j);
                        var selectedPositions = new java.util.ArrayList<Integer>();
                        for (int j : chosen[0][g][i]) for (int s = j * block; s < (j + 1) * block && s <= i; s++) selectedPositions.add(s);
                        java.util.Collections.sort(selectedPositions);
                        var windowPositions = new java.util.ArrayList<Integer>();
                        for (int s = Math.max(0, i - window + 1); s <= i; s++) windowPositions.add(s);
                        double[] a = attendTo(q[i], h * dk, ck, cv, g * dk, dk, compressedPositions);
                        double[] b = attendTo(q[i], h * dk, ks, vs, g * dk, dk, selectedPositions);
                        double[] w = attendTo(q[i], h * dk, kw, vw, g * dk, dk, windowPositions);
                        for (int e = 0; e < dk; e++) {
                            merged[i * heads * dk + h * dk + e] = sigmoid(gates[i][h * 3]) * a[e] + sigmoid(gates[i][h * 3 + 1]) * b[e]
                                    + sigmoid(gates[i][h * 3 + 2]) * w[e];
                        }
                    }
                }
                float[] wo = weight(nsa, "output.weight"), mergedFloat = new float[merged.length];
                for (int i = 0; i < merged.length; i++) mergedFloat[i] = (float) merged[i];
                float[] actual = out.toFloatArray();
                for (int i = 0; i < time; i++) {
                    double[] expected = linear(mergedFloat, i * heads * dk, heads * dk, wo, features);
                    for (int f = 0; f < features; f++) assertEquals(expected[f], actual[i * features + f], 2e-5, "token " + i);
                }
            }
            assertEquals(0, c.liveAllocations(), "no tensor outlives its use");
        }
        // with as many blocks selected as the fixed three cover, selection cannot change under perturbation
        var smooth = new NativeSparseAttention.Config(features, heads, groups, dk, 2, 3, 2);
        float[] shortInput = java.util.Arrays.copyOf(x, 6 * features);
        try (var c = ExecutionContext.cpu(); var nsa = new NativeSparseAttention(c, smooth, 62)) {
            GradientChecks.check(c, new float[][]{shortInput}, new Shape[]{Shape.of(1, 6, features)}, args -> {
                try (var out = nsa.forward(args.get(0)); var sq = Ops.square(out)) {
                    return Ops.sum(sq);
                }
            });
        }
    }

    @Test
    void swinWindowAttentionFollowsShiftedWindowsAndRelativeBias() {
        int height = 4, width = 6, features = 4, heads = 2, m = 2, d = features / heads;
        var random = new Random(25);
        float[] x = uniform(random, height * width * features, -1, 1);
        Shape s = Shape.of(1, height, width, features);
        for (int shift : new int[]{0, 1}) {
            try (var c = ExecutionContext.cpu()) {
                try (var swin = new SwinWindowAttention(c, features, heads, m, shift, 71); var grid = c.tensor(x, s); var out = swin.forward(grid)) {
                    double[][] q = project(x, height * width, features, weight(swin, "query.weight"), weight(swin, "query.bias"), features);
                    double[][] k = project(x, height * width, features, weight(swin, "key.weight"), weight(swin, "key.bias"), features);
                    double[][] v = project(x, height * width, features, weight(swin, "value.weight"), weight(swin, "value.bias"), features);
                    float[] wo = weight(swin, "output.weight"), bo = weight(swin, "output.bias"), table = weight(swin, "relativeBias");
                    float[] actual = out.toFloatArray();
                    final int sh = shift;
                    // region of a shifted coordinate along an axis of the given size, as in the reference code
                    java.util.function.BiFunction<Integer, Integer, Integer> region = (pos, size) -> sh == 0 ? 0 : pos < size - m ? 0 : pos < size - sh ? 1 : 2;
                    for (int yq = 0; yq < height; yq++) {
                        for (int xq = 0; xq < width; xq++) {
                            // the token at shifted position (yq, xq) came from (yq + shift, xq + shift) and returns there
                            int origin = Math.floorMod(yq + shift, height) * width + Math.floorMod(xq + shift, width);
                            float[] concatenated = new float[features];
                            for (int h = 0; h < heads; h++) {
                                var weights = new java.util.ArrayList<double[]>();
                                double max = Double.NEGATIVE_INFINITY;
                                for (int yk = (yq / m) * m; yk < (yq / m + 1) * m; yk++) {
                                    for (int xk = (xq / m) * m; xk < (xq / m + 1) * m; xk++) {
                                        if (!region.apply(yq, height).equals(region.apply(yk, height)) || !region.apply(xq, width).equals(region.apply(xk, width))) continue;
                                        int keyOrigin = Math.floorMod(yk + shift, height) * width + Math.floorMod(xk + shift, width);
                                        double score = 0;
                                        for (int e = 0; e < d; e++) score += q[origin][h * d + e] * k[keyOrigin][h * d + e];
                                        int index = (yq % m - yk % m + m - 1) * (2 * m - 1) + (xq % m - xk % m + m - 1);
                                        score = score / Math.sqrt(d) + table[index * heads + h];
                                        weights.add(new double[]{score, keyOrigin});
                                        max = Math.max(max, score);
                                    }
                                }
                                double total = 0;
                                for (double[] w : weights) total += w[0] = Math.exp(w[0] - max);
                                for (double[] w : weights) for (int e = 0; e < d; e++) concatenated[h * d + e] += (float) (w[0] / total * v[(int) w[1]][h * d + e]);
                            }
                            double[] expected = linear(concatenated, 0, features, wo, features);
                            for (int f = 0; f < features; f++) {
                                assertEquals(expected[f] + bo[f], actual[origin * features + f], 1e-5, "shift " + shift + " token " + origin);
                            }
                        }
                    }
                }
                assertEquals(0, c.liveAllocations(), "no tensor outlives its use");
            }
        }
        try (var c = ExecutionContext.cpu(); var swin = new SwinWindowAttention(c, features, heads, m, 1, 72)) {
            GradientChecks.check(c, new float[][]{x.clone()}, new Shape[]{s}, args -> {
                try (var out = swin.forward(args.get(0)); var sq = Ops.square(out)) {
                    return Ops.sum(sq);
                }
            });
        }
    }

    @Test
    void blockRecursiveTransformerFollowsThePapersScheduleAndSizes() {
        var attention = new MultiHeadAttention.Config(8, 2, 2, false, true, 10_000, 0f);
        var block = new TransformerBlock.Config(attention, 16, FeedForwardKind.SWIGLU, org.dynamisengine.nn.nn.NormalizationKind.RMS, 1e-5f, 0f);
        try (var c = ExecutionContext.cpu()) {
            // the paper's Table 5 configurations for SmolLM-135M (L = 30, E = 2, S = 2)
            try (var r2 = new BlockRecursiveTransformer(c, block, 30, 2, 2, 2, 1); var r4 = new BlockRecursiveTransformer(c, block, 30, 2, 4, 2, 1)) {
                assertEquals(30, r2.schedule().length);
                assertEquals(16, r2.uniqueLayers());
                assertEquals(7, r2.layersPerBlock());
                assertEquals(26, r4.schedule().length);
                assertEquals(8, r4.uniqueLayers());
                assertEquals(3, r4.layersPerBlock());
            }
            try (var brt = new BlockRecursiveTransformer(c, block, 10, 2, 2, 2, 5);
                 var cycle = new BlockRecursiveTransformer(c, block, 6, 0, 2, 1, 5)) {
                assertArrayEquals(new int[]{0, 1, 2, 1, 2, 3, 4, 3, 4, 5}, brt.schedule(), "each block R times, then the next");
                assertArrayEquals(new int[]{0, 1, 2, 0, 1, 2}, cycle.schedule(), "S = 1, E = 0 is a global cycle");
                int perBlockParameters;
                try (var single = new TransformerBlock(c, block, 0)) {
                    perBlockParameters = single.namedParameters().size();
                }
                assertEquals(6 * perBlockParameters, brt.namedParameters().size(), "only unique layers hold parameters");

                var random = new Random(26);
                int time = 5;
                float[] x = uniform(random, time * 8, -1, 1);
                try (var input = c.tensor(x, Shape.of(1, time, 8)); var out = brt.forward(input)) {
                    Tensor state = input.retain();
                    for (int u : new int[]{0, 1, 2, 1, 2, 3, 4, 3, 4, 5}) {
                        Tensor next = brt.block(u).forward(state);
                        state.close();
                        state = next;
                    }
                    try (Tensor manual = state) {
                        assertArrayEquals(manual.toFloatArray(), out.toFloatArray(), 0f, "the forward pass is the schedule");
                    }
                    brt.training(false);
                    var caches = new KvCache[brt.schedule().length];
                    for (int i = 0; i < caches.length; i++) caches[i] = new KvCache(c, 1, 2, time, 4);
                    var steps = new Tensor[time];
                    try {
                        for (int t = 0; t < time; t++) {
                            try (var token = Ops.slice(input, 1, t, t + 1)) {
                                steps[t] = brt.decode(token, caches, null);
                            }
                        }
                        try (var decoded = Ops.concat(1, steps)) {
                            assertArrayEquals(out.toFloatArray(), decoded.toFloatArray(), 1e-5f, "one cache per executed layer reproduces the full pass");
                        }
                    } finally {
                        for (Tensor step : steps) if (step != null) step.close();
                        for (KvCache cache : caches) cache.close();
                    }
                }
            }
            assertEquals(0, c.liveAllocations(), "no tensor outlives its use");
        }
    }

    private static float[] runBlock(ExecutionContext c, TransformerBlock block, float[] state, int time, int width) {
        try (var input = c.tensor(state, Shape.of(1, time, width)); var out = block.forward(input)) {
            return out.toFloatArray();
        }
    }

    @Test
    void loopbackTransformerReadsItsDepthHistoryAsDefined() {
        int width = 8, time = 4, k = 2, r = 2;
        var attention = new MultiHeadAttention.Config(width, 2, 2, false, true, 10_000, 0f);
        var block = new TransformerBlock.Config(attention, 16, FeedForwardKind.SWIGLU, org.dynamisengine.nn.nn.NormalizationKind.RMS, 1e-5f, 0f);
        var random = new Random(27);
        float[] x = uniform(random, time * width, -1, 1);
        try (var c = ExecutionContext.cpu()) {
            // λ = 1 with zero queries is the ordinary residual stream through prefix, K·R shared applications and coda
            try (var plain = new LoopbackTransformer(c, block, 1, k, r, 1, 1.0, 81); var input = c.tensor(x, Shape.of(1, time, width));
                 var out = plain.forward(input)) {
                float[] h = x;
                for (String name : new String[]{"prefix0", "shared0", "shared1", "shared0", "shared1", "coda0"}) h = runBlock(c, plain.block(name), h, time, width);
                assertArrayEquals(h, out.toFloatArray(), 1e-5f, "λ = 1, q = 0 is the plain looped stack");
                assertEquals(6, plain.executedBlocks());
            }
            // the decay-only prior: λ at the end of each iteration, compounding per iteration
            try (var prior = new LoopbackTransformer(c, block, 0, k, r, 0, 0.25, 82)) {
                assertEquals(0.25, prior.prior(1, 0), 1e-12);
                assertEquals(0.25, prior.prior(1, 1), 1e-12);
                assertEquals(1.0, prior.prior(2, 2), 1e-12);
                assertEquals(0.25, prior.prior(2, 0), 1e-12); // λ^(⌊3/2⌋ − ⌊0/2⌋): the decay at the end of iteration 0 persists
                assertEquals(0.0625, prior.prior(3, 0), 1e-12);
                assertEquals(0.25, prior.prior(3, 3), 1e-12);
            }
            // learned queries reweight the history: an independent recurrence in double precision
            try (var loop = new LoopbackTransformer(c, block, 1, k, r, 1, 0.25, 0.7f, 83, org.dynamisengine.nn.nn.ParameterInitialization.DEFAULT);
                 var input = c.tensor(x, Shape.of(1, time, width)); var out = loop.forward(input)) {
                float[] queries = weight(loop, "queries");
                assertEquals((k * r - 1) * width, queries.length);
                float[] h0 = runBlock(c, loop.block("prefix0"), x, time, width);
                float[] state = h0.clone();
                var deltas = new java.util.ArrayList<double[]>();
                var keys = new java.util.ArrayList<double[]>();
                for (int s = 0; s < k * r; s++) {
                    float[] applied = runBlock(c, loop.block("shared" + (s % k)), state, time, width);
                    double[] delta = new double[applied.length], key = new double[applied.length];
                    for (int i = 0; i < applied.length; i++) delta[i] = (double) applied[i] - state[i];
                    for (int tk = 0; tk < time; tk++) {
                        double ms = 0;
                        for (int e = 0; e < width; e++) ms += delta[tk * width + e] * delta[tk * width + e] / width;
                        for (int e = 0; e < width; e++) key[tk * width + e] = delta[tk * width + e] / Math.sqrt(ms + 1e-6);
                    }
                    deltas.add(delta);
                    keys.add(key);
                    double mass = 0;
                    for (int i = 0; i <= s; i++) mass += loop.prior(s, i);
                    float[] next = new float[state.length];
                    for (int tk = 0; tk < time; tk++) {
                        double[] c0 = new double[s + 1];
                        double max = Double.NEGATIVE_INFINITY, total = 0;
                        for (int i = 0; i <= s; i++) {
                            double z = 0;
                            if (s > 0) for (int e = 0; e < width; e++) z += queries[(s - 1) * width + e] * keys.get(i)[tk * width + e];
                            c0[i] = z / Math.sqrt(width) + Math.log(loop.prior(s, i));
                            max = Math.max(max, c0[i]);
                        }
                        for (int i = 0; i <= s; i++) total += c0[i] = Math.exp(c0[i] - max);
                        for (int e = 0; e < width; e++) {
                            double v = h0[tk * width + e];
                            for (int i = 0; i <= s; i++) v += mass * c0[i] / total * deltas.get(i)[tk * width + e];
                            next[tk * width + e] = (float) v;
                        }
                    }
                    state = next;
                }
                float[] expected = runBlock(c, loop.block("coda0"), state, time, width);
                assertArrayEquals(expected, out.toFloatArray(), 1e-4f, "depth attention with learned queries");

                loop.training(false);
                var caches = new KvCache[loop.executedBlocks()];
                for (int i = 0; i < caches.length; i++) caches[i] = new KvCache(c, 1, 2, time, width / 2);
                var steps = new Tensor[time];
                try {
                    for (int tk = 0; tk < time; tk++) {
                        try (var token = Ops.slice(input, 1, tk, tk + 1)) {
                            steps[tk] = loop.decode(token, caches);
                        }
                    }
                    try (var decoded = Ops.concat(1, steps)) {
                        assertArrayEquals(out.toFloatArray(), decoded.toFloatArray(), 1e-5f, "per-block caches reproduce the full pass");
                    }
                } finally {
                    for (Tensor step : steps) if (step != null) step.close();
                    for (KvCache cache : caches) cache.close();
                }
            }
            assertEquals(0, c.liveAllocations(), "no tensor outlives its use");
        }
        try (var c = ExecutionContext.cpu();
             var loop = new LoopbackTransformer(c, block, 1, k, r, 1, 0.25, 0.7f, 83, org.dynamisengine.nn.nn.ParameterInitialization.DEFAULT)) {
            GradientChecks.check(c, new float[][]{x.clone()}, new Shape[]{Shape.of(1, time, width)}, args -> {
                try (var out = loop.forward(args.get(0)); var sq = Ops.square(out)) {
                    return Ops.sum(sq);
                }
            });
        }
    }

    /** T5's bucket function, re-derived independently in floating point for the test. */
    private static int t5Bucket(long relative, boolean bidirectional, int buckets, int maxDistance) {
        int n = bidirectional ? buckets / 2 : buckets, offset = bidirectional && relative > 0 ? n : 0;
        long distance = bidirectional ? Math.abs(relative) : Math.max(0, -relative);
        int exact = n / 2;
        if (distance < exact) return offset + (int) distance;
        double scaled = exact + Math.log(distance / (double) exact) / Math.log(maxDistance / (double) exact) * (n - exact);
        return offset + (int) Math.min(Math.floor(scaled), n - 1);
    }

    @Test
    void t5RelativeBucketsAndHierarchicalAttentionPooling() {
        // spot values of the reference bucket function (32 buckets, max distance 128)
        assertEquals(0, RelativePositionBias.bucket(0, true, 32, 128));
        assertEquals(16 + 3, RelativePositionBias.bucket(3, true, 32, 128));
        assertEquals(7, RelativePositionBias.bucket(-7, true, 32, 128));
        assertEquals(15, RelativePositionBias.bucket(-1000, true, 32, 128));
        assertEquals(0, RelativePositionBias.bucket(5, false, 32, 128), "decoders ignore keys after the query");
        assertEquals(31, RelativePositionBias.bucket(-500, false, 32, 128));
        for (long r = -300; r <= 300; r++) {
            assertEquals(t5Bucket(r, true, 32, 128), RelativePositionBias.bucket(r, true, 32, 128), "bidirectional " + r);
            assertEquals(t5Bucket(r, false, 32, 128), RelativePositionBias.bucket(r, false, 32, 128), "unidirectional " + r);
        }
        try (var c = ExecutionContext.cpu()) {
            try (var rpb = new RelativePositionBias(c, 2, 8, 20, true, 91); var bias = rpb.bias(3, 5, 1)) {
                float[] table = weight(rpb, "table"), values = bias.toFloatArray();
                for (int h = 0; h < 2; h++) {
                    for (int i = 0; i < 3; i++) {
                        for (int j = 0; j < 5; j++) {
                            assertEquals(table[t5Bucket(j - (1 + i), true, 8, 20) * 2 + h], values[(h * 3 + i) * 5 + j], 0f);
                        }
                    }
                }
            }

            int batch = 2, time = 4, features = 3, hidden = 5;
            var random = new Random(28);
            float[] x = uniform(random, batch * time * features, -1, 1);
            boolean[] mask = {true, true, true, true, true, true, false, false};
            try (var pool = new AttentionPooling(c, features, hidden, 93); var input = c.tensor(x, Shape.of(batch, time, features));
                 var allowed = c.tensor(mask, Shape.of(batch, time)); var out = pool.forward(input, allowed)) {
                float[] w = weight(pool, "projection.weight"), b = weight(pool, "projection.bias"), u = weight(pool, "context");
                float[] actual = out.toFloatArray();
                for (int bt = 0; bt < batch; bt++) {
                    double[] score = new double[time];
                    double max = Double.NEGATIVE_INFINITY, total = 0;
                    for (int tk = 0; tk < time; tk++) {
                        if (!mask[bt * time + tk]) continue;
                        double[] h = linear(x, (bt * time + tk) * features, features, w, hidden);
                        for (int o = 0; o < hidden; o++) score[tk] += Math.tanh(h[o] + b[o]) * u[o];
                        max = Math.max(max, score[tk]);
                    }
                    for (int tk = 0; tk < time; tk++) if (mask[bt * time + tk]) total += score[tk] = Math.exp(score[tk] - max);
                    for (int f = 0; f < features; f++) {
                        double expected = 0;
                        for (int tk = 0; tk < time; tk++) if (mask[bt * time + tk]) expected += score[tk] / total * x[(bt * time + tk) * features + f];
                        assertEquals(expected, actual[bt * features + f], 1e-6, "batch " + bt);
                    }
                }
            }
            assertEquals(0, c.liveAllocations(), "no tensor outlives its use");
        }
        try (var c = ExecutionContext.cpu(); var pool = new AttentionPooling(c, 3, 5, 93)) {
            GradientChecks.check(c, new float[][]{uniform(new Random(29), 2 * 4 * 3, -1, 1)}, new Shape[]{Shape.of(2, 4, 3)}, args -> {
                try (var out = pool.forward(args.get(0), null); var sq = Ops.square(out)) {
                    return Ops.sum(sq);
                }
            });
        }
    }
}

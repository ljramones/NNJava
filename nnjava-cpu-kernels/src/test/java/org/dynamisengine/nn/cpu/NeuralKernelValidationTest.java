/*
 * The MIT License
 *
 * Copyright (c) 2026 Vectrix
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */
package org.dynamisengine.nn.cpu;

import java.util.Arrays;
import java.util.SplittableRandom;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class NeuralKernelValidationTest {
    // ---- nn ----

    @Test
    void attentionRejectsShortInputsUpFront() {
        int d = 4, dv = 3, t = 5;
        float[] q = new float[d], k = new float[t * d], v = new float[t * dv];
        float[] p = new float[t], out = new float[dv], scr = new float[2 * t];
        Attention.forward(q, 0, d, k, 0, d, v, 0, dv, dv, t, 1f, null, 0, p, 0, out, 0, scr, 0);
        Arrays.fill(p, 9);
        assertThrows(IllegalArgumentException.class, () -> Attention.forward(q, 0, d, new float[t * d - 1], 0, d, v,
                0, dv, dv, t, 1f, null, 0, p, 0, out, 0, scr, 0)); // short keys: p was half written
        assertThrows(IllegalArgumentException.class, () -> Attention.forward(new float[d - 1], 0, d, k, 0, d, v, 0,
                dv, dv, t, 1f, null, 0, p, 0, out, 0, scr, 0));
        assertThrows(IllegalArgumentException.class, () -> Attention.forward(q, 0, d, k, 0, d - 1, v, 0, dv, dv, t,
                1f, null, 0, p, 0, out, 0, scr, 0)); // stride below the row length
        assertArrayEquals(new float[] {9, 9, 9, 9, 9}, p);

        float[] dq = new float[d], dk = new float[t * d], dV = new float[t * dv], dOut = {1, 1, 1};
        Attention.backward(q, 0, d, k, 0, d, v, 0, dv, dv, t, 1f, p, 0, dOut, 0, dq, 0, dk, 0, dV, 0, scr, 0);
        float[] dVBefore = dV.clone();
        assertThrows(IllegalArgumentException.class, () -> Attention.backward(q, 0, d, k, 0, d, v, 0, dv, dv, t, 1f,
                p, 0, dOut, 0, dq, 0, new float[t * d - 1], 0, dV, 0, scr, 0)); // short dk: dV had accumulated
        assertThrows(IllegalArgumentException.class, () -> Attention.backward(q, 0, d, k, 0, d, v, 0, dv, dv, t, 1f,
                new float[t - 1], 0, dOut, 0, dq, 0, dk, 0, dV, 0, scr, 0));
        assertArrayEquals(dVBefore, dV);

        // grouped: a short output used to fail after the first heads were written
        int heads = 4, kvHeads = 2;
        float[] gq = new float[heads * d], kc = new float[t * kvHeads * d], vc = new float[t * kvHeads * dv];
        float[] gp = new float[heads * t], gout = new float[heads * dv - 1];
        Arrays.fill(gp, 9);
        assertThrows(IllegalArgumentException.class, () -> Attention.groupedQuery(gq, 0, heads, d, kc, 0, vc, 0,
                kvHeads, dv, t, 1f, null, 0, gp, 0, gout, 0, scr, 0));
        float[] gdq = new float[heads * d];
        assertThrows(IllegalArgumentException.class, () -> Attention.groupedQueryBackward(gq, 0, heads, d, kc, 0, vc,
                0, kvHeads, dv, t, 1f, gp, 0, new float[heads * dv], 0, gdq, 0, new float[t * kvHeads * d - 1], 0,
                new float[t * kvHeads * dv], 0, scr, 0));
        for (float x : gp) {
            assertEquals(9f, x);
        }
    }

    @Test
    void quantizeInt8RejectsNonFiniteValues() {
        float[] x = new float[64];
        for (int i = 0; i < 64; i++) {
            x[i] = i - 30;
        }
        byte[] q = new byte[64];
        float[] s = new float[2];
        for (float bad : new float[] {Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY}) {
            float[] xb = x.clone();
            xb[40] = bad;
            assertThrows(IllegalArgumentException.class, () -> Formats.quantizeInt8(xb, 0, 64, q, 0, s, 0));
        }
        assertArrayEquals(new byte[64], q); // a NaN block used to get a NaN scale and zero codes
        assertArrayEquals(new float[2], s);
        Formats.quantizeInt8(x, 0, 64, q, 0, s, 0);
        assertEquals(30f / 127f, s[0]);
        assertEquals(-127, q[0]);

        float[] y = {5, 5};
        assertThrows(IllegalArgumentException.class, () -> Formats.gemvInt8(2, 32, new byte[63], 0, new float[2], 0,
                new float[32], 0, y, 0)); // short codes: y[0] was written first
        assertThrows(IllegalArgumentException.class, () -> Formats.gemvInt8(2, 32, new byte[64], 0, new float[1], 0,
                new float[32], 0, y, 0));
        assertThrows(IllegalArgumentException.class, () -> Formats.gemvInt8(2, 31, new byte[64], 0, new float[2], 0,
                new float[32], 0, y, 0));
        assertThrows(IllegalArgumentException.class, () -> Formats.gemvInt8(-1, 32, new byte[64], 0, new float[2], 0,
                new float[32], 0, y, 0));
        assertArrayEquals(new float[] {5, 5}, y);
    }

    @Test
    void normsCheckTheirStatistics() {
        float[] x = {1, 2, 3, 4};
        float[] y = {9, 9, 9, 9};
        assertThrows(IllegalArgumentException.class, () -> Norms.layerNorm(x, 0, null, 0, null, 0, 1e-5f, y, 0, 4,
                new float[1], 0)); // y used to be written before stats threw
        assertThrows(IllegalArgumentException.class, () -> Norms.rmsNorm(x, 0, null, 0, 1e-5f, y, 0, 4,
                new float[1], 1));
        assertArrayEquals(new float[] {9, 9, 9, 9}, y);
        float[] scratch = new float[8];
        float[] dGamma = {3, 3, 3, 3};
        assertThrows(IllegalArgumentException.class, () -> Norms.layerNormBackward(x, 0, null, 0, new float[1], 0, x,
                0, y, 0, dGamma, 0, null, 0, 4, scratch, 0));
        assertThrows(IllegalArgumentException.class, () -> Norms.rmsNormBackward(x, 0, null, 0, null, 0, x, 0, y, 0,
                dGamma, 0, 4, scratch, 0));
        assertArrayEquals(new float[] {3, 3, 3, 3}, dGamma);
        assertArrayEquals(new float[] {9, 9, 9, 9}, y);
    }

    @Test
    void convAndPoolCheckBiasGradientsAndIndices() {
        Conv2d conv = Conv2d.of(2, 3, 5, 5, 3, 3, 1, 1, 1, 1);
        float[] in = new float[2 * 25], w = new float[conv.weightCount()], scr = new float[conv.scratchSize()];
        float[] out = new float[3 * 25];
        Arrays.fill(out, 9);
        assertThrows(IllegalArgumentException.class, () -> conv.forward(in, 0, w, 0, new float[2], 0, out, 0, scr,
                0)); // short bias: out was fully computed first
        for (float o : out) {
            assertEquals(9f, o);
        }
        float[] dW = new float[conv.weightCount()];
        Arrays.fill(dW, 1);
        float[] dIn = new float[2 * 25];
        Arrays.fill(dIn, 2);
        assertThrows(IllegalArgumentException.class, () -> conv.backward(in, 0, w, 0, out, 0, dIn, 0, dW, 0,
                new float[2], 0, scr, 0));
        assertThrows(IllegalArgumentException.class, () -> conv.backward(in, 0, w, 0, out, 0, new float[49], 0, dW,
                0, null, 0, scr, 0));
        assertThrows(IllegalArgumentException.class, () -> conv.backward(in, 0, w, 0, out, 0, dIn, 0,
                new float[conv.weightCount() - 1], 0, null, 0, scr, 0));
        for (float g : dW) {
            assertEquals(1f, g);
        }
        for (float g : dIn) {
            assertEquals(2f, g);
        }
        // a kernel one cell larger than the input looked like one output under a truncating division
        assertThrows(IllegalArgumentException.class, () -> Conv2d.of(1, 1, 1, 1, 2, 2, 2, 0, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> Pool2d.of(1, 1, 1, 2, 2, 0));
        assertThrows(IllegalArgumentException.class, () -> Conv2d.of(65536, 65536, 1, 1, 1, 1, 1, 0, 1, 1));

        Pool2d pool = Pool2d.of(1, 4, 4, 2, 2, 0);
        float[] dOut = {1, 1, 1, 1};
        float[] pdIn = new float[16];
        Arrays.fill(pdIn, 5);
        assertThrows(IllegalArgumentException.class, () -> pool.maxBackward(new int[] {0, 1, 16, 2}, 0, dOut, 0,
                pdIn, 0)); // was an ArrayIndexOutOfBoundsException after dIn was cleared
        assertThrows(IllegalArgumentException.class, () -> pool.maxBackward(new int[] {0, -1, 2, 3}, 0, dOut, 0,
                pdIn, 0));
        for (float g : pdIn) {
            assertEquals(5f, g);
        }
    }

    @Test
    void samplerArgmaxTreatsNanLikePoolMax() {
        float nan = Float.NaN;
        float[][] rows = {{1, nan, 3, nan}, {nan, 5, 2, 1}, {1, 3, 2, 3}, {-1, -3, nan, 9}, {2, 2, 2, 2}};
        Pool2d pool = Pool2d.of(1, 2, 2, 2, 1, 0); // one window over the four values, row-major
        for (float[] row : rows) {
            float[] out = new float[1];
            int[] arg = new int[1];
            pool.max(row, 0, out, 0, arg, 0);
            assertEquals(arg[0], Sampler.argmax(row, 0, 4), Arrays.toString(row)); // {1, NaN, 3, NaN} gave 2
        }
        assertEquals(1, Sampler.argmax(new float[] {0, nan}, 0, 2));
        assertEquals(-1, Sampler.argmax(new float[0], 0, 0));
        assertEquals(1, Sampler.argmax(new float[] {7, 0, 9}, 1, 2));
        assertThrows(IllegalArgumentException.class, () -> Sampler.argmax(new float[3], 1, 3));
        assertThrows(IllegalArgumentException.class, () -> Sampler.argmax(new float[3], -1, 1));
        assertThrows(IllegalArgumentException.class, () -> Sampler.argmax(new float[3], 0, -1));
        assertThrows(IllegalArgumentException.class, () -> Sampler.argmax(null, 0, 0));
    }

    // ---- nn.Formats.quantizeInt8: tiny blocks

    @Test
    void tinyInt8BlocksKeepMeaningfulCodes() {
        float[] x = new float[64];
        for (int j = 0; j < 32; j++) {
            x[j] = (j - 16) * Float.MIN_VALUE;   // subnormals -16..15 ulps: before 3.0 the scale underflowed to 0
        }
        x[32] = 190 * Float.MIN_VALUE;          // 190/127 rounded to nearest is 1 ulp: 190 would clamp to 127
        x[33] = -95 * Float.MIN_VALUE;
        x[34] = 3 * Float.MIN_VALUE;
        byte[] q = new byte[64];
        float[] scales = new float[2];
        Formats.quantizeInt8(x, 0, 64, q, 0, scales, 0);
        assertEquals(Float.MIN_VALUE, scales[0]);
        float[] back = new float[64];
        Formats.dequantizeInt8(q, 0, scales, 0, back, 0, 64);
        for (int j = 0; j < 32; j++) {
            assertEquals(j - 16, q[j]);
            assertEquals(x[j], back[j], "subnormal values are encoded exactly");
        }
        assertEquals(2 * Float.MIN_VALUE, scales[1]);
        assertEquals(95, q[32]);
        assertEquals(-48, q[33]); // -47.5 rounds to even
        assertEquals(2, q[34]);
        for (int j = 32; j < 64; j++) {
            assertTrue(Math.abs(back[j] - x[j]) <= scales[1] / 2, "error within half a scale");
        }

        // random tiny blocks: codes within ±127, error within half a scale, scale never below max|x| / 127
        SplittableRandom r = new SplittableRandom(34);
        float[] blk = new float[32];
        byte[] qb = new byte[32];
        float[] sb = new float[1];
        float[] bb = new float[32];
        for (int i = 0; i < 2000; i++) {
            double mag = Math.scalb(1.0, -149 + r.nextInt(30));
            double amax = 0;
            for (int j = 0; j < 32; j++) {
                blk[j] = (float) (r.nextDouble(-1, 1) * mag);
                amax = Math.max(amax, Math.abs(blk[j]));
            }
            Formats.quantizeInt8(blk, 0, 32, qb, 0, sb, 0);
            Formats.dequantizeInt8(qb, 0, sb, 0, bb, 0, 32);
            if (amax == 0) {
                assertEquals(0f, sb[0]);
                continue;
            }
            assertTrue(sb[0] >= amax / 127, "case " + i);
            int largest = 0;
            for (int j = 0; j < 32; j++) {
                assertTrue(Math.abs(qb[j]) <= 127);
                largest = Math.max(largest, Math.abs(qb[j]));
                assertTrue(Math.abs((double) bb[j] - blk[j]) <= sb[0] * 0.5000001 + Math.ulp(blk[j]),
                        "case " + i + " element " + j);
            }
            assertTrue(largest >= Math.min(63, Math.round(amax / Float.MIN_VALUE)), "case " + i + ": " + largest);
        }

        // normal blocks are unchanged: the scale is max|x| / 127 rounded to nearest, and the largest maps to 127
        float[] normal = new float[32];
        normal[5] = -3.5f;
        normal[9] = 1e-3f;
        Formats.quantizeInt8(normal, 0, 32, qb, 0, sb, 0);
        assertEquals(3.5f / 127f, sb[0]);
        assertEquals(-127, qb[5]);
    }

}

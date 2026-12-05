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

import java.lang.reflect.Method;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NeuralKernelAllocationTest {
    private static final Object THREADS;
    private static final Method ALLOCATED;

    static {
        try {
            // Through reflection: the library module does not require java.management, and reflection implies
            // readability.
            THREADS = Class.forName("java.lang.management.ManagementFactory").getMethod("getThreadMXBean").invoke(null);
            ALLOCATED = Class.forName("com.sun.management.ThreadMXBean").getMethod("getCurrentThreadAllocatedBytes");
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    /**
     * Bytes allocated per call once the JIT has settled: the lowest of up to six rounds of 20,000 calls. Code that
     * only C2's escape analysis keeps allocation-free (the Vector API kernels) allocates while it still runs in C1,
     * and a kernel called a few times per measured call can reach C2 only after several rounds. A real per-call
     * allocation never drops, so taking the minimum does not hide it.
     */
    private static double bytesPerCall(Runnable r) {
        try {
            for (int i = 0; i < 2000; i++) {
                r.run();
            }
            int n = 20000;
            double best = Double.MAX_VALUE;
            for (int round = 0; round < 6 && best >= 1.0; round++) {
                long before = (Long) ALLOCATED.invoke(THREADS);
                for (int i = 0; i < n; i++) {
                    r.run();
                }
                long after = (Long) ALLOCATED.invoke(THREADS);
                best = java.lang.Math.min(best, (double) (after - before) / n);
            }
            return best;
        } catch (ReflectiveOperationException e) {
            throw new AssertionError(e);
        }
    }

    private static void assertNoAllocation(String what, Runnable r) {
        double b = bytesPerCall(r);
        assertTrue(b < 1.0, what + " allocates " + b + " bytes per call");
    }

    @Test
    void neuralKernelsDoNotAllocate() {
        // neural-network kernels
        float[] nx = new float[1024];
        float[] ny = new float[1024];
        float[] nscratch = new float[2048];
        float[] nstats = new float[2];
        assertNoAllocation("Softmax.softmax", () -> org.dynamisengine.nn.cpu.Softmax.softmax(nx, 0, ny, 0, 1024));
        assertNoAllocation("Activations.silu", () -> org.dynamisengine.nn.cpu.Activations.silu(nx, 0, ny, 0, 1024));
        assertNoAllocation("Activations.gelu", () -> org.dynamisengine.nn.cpu.Activations.gelu(nx, 0, ny, 0, 1024));
        assertNoAllocation("Norms.layerNorm", () -> org.dynamisengine.nn.cpu.Norms.layerNorm(nx, 0, null, 0, null, 0,
            1e-5f, ny, 0, 1024, nstats, 0));
        assertNoAllocation("Norms.rmsNormBackward", () -> org.dynamisengine.nn.cpu.Norms.rmsNormBackward(nx, 0,
            null, 0, nstats, 0, nx, 0, ny, 0, null, 0, 1024, nscratch, 0));
        org.dynamisengine.nn.cpu.Rope rope = org.dynamisengine.nn.cpu.Rope.plan(128, 10000,
            org.dynamisengine.nn.cpu.Rope.Layout.HALF);
        assertNoAllocation("Rope.apply", () -> rope.apply(nx, 0, 123_456L));
        int[] sorder = new int[1024];
        assertNoAllocation("Sampler.sample", () -> org.dynamisengine.nn.cpu.Sampler.sample(nx, 0, 1024, 0.7f, 40,
            0.9f, 0.5f, ny, 0, sorder, 0));
        assertNoAllocation("Loss.crossEntropy", () -> org.dynamisengine.nn.cpu.Loss.crossEntropy(nx, 0, 1024, 3,
            nscratch, 0));
        float[] ak = new float[64 * 32];
        float[] ap = new float[64];
        float[] aout = new float[32];
        float[] ascr = new float[128];
        assertNoAllocation("Attention.forward", () -> org.dynamisengine.nn.cpu.Attention.forward(nx, 0, 32, ak, 0,
            32, ak, 0, 32, 32, 64, 0.17f, null, 0, ap, 0, aout, 0, ascr, 0));
        byte[] q8 = new byte[8 * 256];
        float[] q8s = new float[8 * 256 / 32];
        assertNoAllocation("Formats.gemvInt8", () -> org.dynamisengine.nn.cpu.Formats.gemvInt8(8, 256, q8, 0, q8s, 0,
            nx, 0, ny, 0));
        float[] om = new float[1024];
        float[] ov = new float[1024];
        assertNoAllocation("Optim.adamW", () -> org.dynamisengine.nn.cpu.Optim.adamW(ny, 0, nx, 0, om, 0, ov, 0,
            1024, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 5));
        org.dynamisengine.nn.cpu.Conv2d conv = org.dynamisengine.nn.cpu.Conv2d.of(4, 8, 16, 16, 3, 3, 1, 1, 1, 1);
        float[] cin = new float[4 * 16 * 16];
        float[] cw = new float[conv.weightCount()];
        float[] convOut = new float[8 * 16 * 16];
        float[] convScr = new float[conv.scratchSize()];
        assertNoAllocation("Conv2d.forward", () -> conv.forward(cin, 0, cw, 0, null, 0, convOut, 0, convScr, 0));
        assertNoAllocation("Conv2d.backward", () -> conv.backward(cin, 0, cw, 0, convOut, 0, cin, 0, cw, 0, null, 0, convScr, 0));
        org.dynamisengine.nn.cpu.Pool2d pool = org.dynamisengine.nn.cpu.Pool2d.of(8, 16, 16, 2, 2, 0);
        int[] parg = new int[8 * 8 * 8];
        assertNoAllocation("Pool2d.max", () -> pool.max(convOut, 0, cin, 0, parg, 0));
    }

    @Test
    void quantizationAndBackwardPassesDoNotAllocate() {
        // 4.0.0: block quantization
        int[] bqCodes = new int[256];
        short[] bqParams = new short[2];
        int[] bqScales = new int[16];
        int[] bqMins = new int[16];
        float[] bqx = new float[256];
        for (int i = 0; i < 256; i++) {
            bqx[i] = (i % 17) * 0.25f - 2f;
        }
        assertNoAllocation("BlockQuant.encodeBlock", () -> BlockQuant.encodeBlock(
                BlockQuant.Format.Q4M, bqx, 0, 128, bqCodes, 0, bqParams, 0));
        assertNoAllocation("BlockQuant.encodeSuperBlock", () -> BlockQuant.encodeSuperBlock(
                BlockQuant.Format.Q5K, bqx, 0, bqCodes, 0, bqParams, 0, bqScales, 0, bqMins, 0));
        assertNoAllocation("BlockQuant.encodeSuperBlock Q6K", () -> BlockQuant.encodeSuperBlock(
                BlockQuant.Format.Q6K, bqx, 0, bqCodes, 0, bqParams, 0, bqScales, 0, bqMins, 0));

        float[] logits = new float[1024];
        assertNoAllocation("Sampler.argmax", () -> Sampler.argmax(logits, 0, 1024));
        byte[] q8 = new byte[1024];
        float[] q8s = new float[32];
        assertNoAllocation("Formats.quantizeInt8", () -> Formats.quantizeInt8(logits, 0, 1024,
                q8, 0, q8s, 0));
        Pool2d pool = Pool2d.of(4, 16, 16, 2, 2, 0);
        int[] parg = new int[4 * 8 * 8];
        float[] pin = new float[4 * 16 * 16];
        float[] pout = new float[4 * 8 * 8];
        pool.max(pin, 0, pout, 0, parg, 0);
        assertNoAllocation("Pool2d.maxBackward", () -> pool.maxBackward(parg, 0, pout, 0, pin, 0));
        float[] ak = new float[64 * 32];
        float[] aq = new float[32];
        float[] ap = new float[64];
        float[] ad = new float[32];
        float[] ascr = new float[128];
        float[] agrad = new float[64 * 32];
        assertNoAllocation("Attention.backward", () -> Attention.backward(aq, 0, 32, ak, 0,
                32, ak, 0, 32, 32, 64, 0.17f, ap, 0, ad, 0, aq, 0, agrad, 0, agrad, 0, ascr, 0));
        float[] stats = new float[1];
        assertNoAllocation("Norms.rmsNorm", () -> Norms.rmsNorm(logits, 0, null, 0, 1e-6f,
                logits, 0, 1024, stats, 0));
    }
}

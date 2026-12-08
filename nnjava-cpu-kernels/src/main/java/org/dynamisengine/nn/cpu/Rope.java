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

import org.dynamisengine.vectrix.core.ReproducibleMath;
/**
 * Rotary position embeddings (RoPE): each pair of features of a head vector is rotated by the angle
 * {@code position·θ_i}, {@code θ_i = base^(-2i/dim)}.
 * <p>
 * Pairs are {@code (x[2i], x[2i + 1])} in the {@link Layout#INTERLEAVED} layout (the original paper, GPT-J) and
 * {@code (x[i], x[i + dim/2])} in the {@link Layout#HALF} layout (GPT-NeoX, LLaMA in Hugging Face form). Angles grow to
 * millions of radians at long contexts, where float sine and cosine are useless; here the angle is formed in double
 * and its sine and cosine come from {@link org.dynamisengine.vectrix.core.ReproducibleMath}'s reproducible double
 * routine (exact argument reduction), and the rotation is computed in double and rounded once. Results are the same
 * bits everywhere. A plan is immutable and shareable; nothing allocates.
 *
 * @since 2.5.0
 */
public final class Rope {

    /** Which features form a rotated pair. */
    public enum Layout {
        /** {@code (x[2i], x[2i + 1])}. */
        INTERLEAVED,
        /** {@code (x[i], x[i + dim/2])}. */
        HALF
    }

    private final int dim;
    private final double[] invFreq;
    private final Layout layout;

    private Rope(int dim, double[] invFreq, Layout layout) {
        this.dim = dim;
        this.invFreq = invFreq;
        this.layout = layout;
    }

    /**
     * Creates a plan with the standard frequencies {@code θ_i = base^(-2i/dim)}.
     *
     * @param dim the head dimension, even and positive
     * @param base the frequency base (10000 in most models), {@code > 1}
     * @param layout which features form a rotated pair
     * @return the plan
     * @throws IllegalArgumentException if {@code dim} is odd or below 2, {@code base} is not above 1 (or NaN), or
     *         {@code layout} is null
     */
    public static Rope plan(int dim, double base, Layout layout) {
        if (dim < 2 || (dim & 1) != 0 || !(base > 1) || layout == null) {
            throw new IllegalArgumentException("need an even dim >= 2, base > 1 and a layout");
        }
        double[] f = new double[dim / 2];
        for (int i = 0; i < f.length; i++) {
            f[i] = ReproducibleMath.pow(base, -2.0 * i / dim);
        }
        return new Rope(dim, f, layout);
    }

    /**
     * Creates a plan whose standard frequencies are divided by per-pair factors, {@code θ_i = base^(-2i/dim) / factors[i]}:
     * the frequency-factor form of Llama 3.1 rotary scaling ({@code rope_freqs} in GGUF).
     *
     * @param dim the head dimension, even and positive
     * @param base the frequency base, {@code > 1}
     * @param factors the {@code dim/2} positive finite divisors, or {@code null} for the standard frequencies
     * @param layout which features form a rotated pair
     * @return the plan; with {@code null} factors, identical to {@link #plan(int, double, Layout)}
     * @throws IllegalArgumentException for the conditions of {@link #plan(int, double, Layout)}, or if a factor is not
     *         positive and finite or their count differs from {@code dim/2}
     */
    public static Rope plan(int dim, double base, double[] factors, Layout layout) {
        Rope standard = plan(dim, base, layout);
        if (factors == null) {
            return standard;
        }
        if (factors.length != dim / 2) {
            throw new IllegalArgumentException("need dim/2 frequency factors");
        }
        double[] f = new double[factors.length];
        for (int i = 0; i < f.length; i++) {
            if (!(factors[i] > 0) || !Double.isFinite(factors[i])) {
                throw new IllegalArgumentException("frequency factors must be positive and finite");
            }
            f[i] = standard.invFreq[i] / factors[i];
        }
        return new Rope(dim, f, layout);
    }

    /**
     * Creates a plan with caller-chosen frequencies (for scaled variants such as NTK-aware or YaRN), copied.
     *
     * @param invFreq the {@code dim/2} angular frequencies in radians per position; the head dimension is
     *        {@code 2·invFreq.length}
     * @param layout which features form a rotated pair
     * @return the plan
     * @throws IllegalArgumentException if {@code invFreq} is null or empty, or {@code layout} is null
     */
    public static Rope plan(double[] invFreq, Layout layout) {
        if (invFreq == null || invFreq.length == 0 || layout == null) {
            throw new IllegalArgumentException("need frequencies and a layout");
        }
        return new Rope(2 * invFreq.length, invFreq.clone(), layout);
    }

    /**
     * Returns the inverse frequencies: the angle of pair {@code i} at position {@code p} is {@code p·f[i]}.
     *
     * @return a copy of the {@code dim / 2} inverse frequencies
     * @since 4.1.0
     */
    public double[] inverseFrequencies() {
        return invFreq.clone();
    }

    /**
     * Returns which elements form a pair.
     *
     * @return the layout
     * @since 4.1.0
     */
    public Layout layout() {
        return layout;
    }

    /**
     * Returns the head dimension.
     *
     * @return the head dimension, even and at least 2
     */
    public int dim() {
        return dim;
    }

    /**
     * Rotates the head vector {@code x[off .. off + dim)} in place for {@code position}.
     *
     * @param x the head vector, rotated in place
     * @param off the offset of the head vector in {@code x}
     * @param position the token position; negative values rotate the other way
     * @throws IllegalArgumentException if {@code x} does not hold {@code dim} values from {@code off}
     */
    public void apply(float[] x, int off, long position) {
        rotate(x, off, position, 1.0);
    }

    /**
     * The backward pass, which is also the inverse rotation: rotates {@code dy[off .. off + dim)} in place by the
     * opposite angle.
     *
     * @param dy the gradient of the head vector, rotated in place
     * @param off the offset of the head vector in {@code dy}
     * @param position the token position used in the forward pass
     * @throws IllegalArgumentException if {@code dy} does not hold {@code dim} values from {@code off}
     */
    public void applyBackward(float[] dy, int off, long position) {
        rotate(dy, off, position, -1.0);
    }

    private void rotate(float[] x, int off, long position, double sign) {
        if (x == null || off < 0 || off > x.length - dim) {
            throw new IllegalArgumentException("x must hold " + dim + " values from offset " + off);
        }
        int half = dim / 2;
        double pos = position;
        for (int i = 0; i < half; i++) {
            double a = pos * invFreq[i];
            // ReproducibleMath.sin/cos expanded inline, sharing one argument reduction (RopeTest checks they agree
            // bitwise)
            double s;
            double c;
            {
                double kf = (a * NnConstants.TWO_OVER_PI_D + NnConstants.ROUND_D) - NnConstants.ROUND_D;
                double r = Math.fma(kf, -NnConstants.PIO2_1, a);
                r = Math.fma(kf, -NnConstants.PIO2_2, r);
                r = Math.fma(kf, -NnConstants.PIO2_3, r);
                r = Math.fma(kf, -NnConstants.PIO2_3T, r);
                double z = r * r;
                double ps = NnConstants.SIN_D[NnConstants.SIN_D.length - 1];
                for (int n = NnConstants.SIN_D.length - 2; n >= 0; n--) {
                    ps = Math.fma(ps, z, NnConstants.SIN_D[n]);
                }
                double pc = NnConstants.COS_D[NnConstants.COS_D.length - 1];
                for (int n = NnConstants.COS_D.length - 2; n >= 0; n--) {
                    pc = Math.fma(pc, z, NnConstants.COS_D[n]);
                }
                double sn = Math.fma(r * z, ps, r);
                double cs = Math.fma(z, pc, 1.0);
                int q = (int) ((long) kf & 3);
                s = q == 0 ? sn : q == 1 ? cs : q == 2 ? -sn : -cs;
                c = q == 0 ? cs : q == 1 ? -sn : q == 2 ? -cs : sn;
            }
            s *= sign;
            int i0 = layout == Layout.INTERLEAVED ? off + 2 * i : off + i;
            int i1 = layout == Layout.INTERLEAVED ? i0 + 1 : i0 + half;
            double x0 = x[i0];
            double x1 = x[i1];
            x[i0] = (float) (x0 * c - x1 * s);
            x[i1] = (float) (x0 * s + x1 * c);
        }
    }
}

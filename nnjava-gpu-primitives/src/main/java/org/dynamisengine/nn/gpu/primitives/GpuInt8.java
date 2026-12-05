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
package org.dynamisengine.nn.gpu.primitives;

import org.dynamisengine.gpu.api.compute.kit.KernelDispatch;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.dynamisengine.gpu.api.compute.Access;
import org.dynamisengine.gpu.api.compute.Dimensions;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuComputePipeline;
import org.dynamisengine.gpu.api.compute.GpuDevice;

/** Block int8 quantization, dequantization and matrix-vector products. */
public final class GpuInt8 implements AutoCloseable {

    /** The parameter block of the int8 quantizer (checked against the compiled kernel). */
    static final String[] PARAMS_QUANTIZE = {"xOff", "n", "qOff", "sOff", "gridX"};

    /** The parameter block of the int8 dequantizer (checked against the compiled kernel). */
    static final String[] PARAMS_DEQUANTIZE = {"qOff", "sOff", "xOff", "n", "gridX"};

    /** The parameter block of the int8 matrix-vector product (checked against the compiled kernel). */
    static final String[] PARAMS_GEMV = {"m", "n", "qOff", "sOff", "xOff", "yOff", "gridX"};

    /** The int8 quantization block length, Vectrix {@code Formats.QBLOCK}: each block of 32 shares one scale. */
    public static final int QBLOCK = 32;

    private static final int GROUP = 64;

    private static final int QUANTIZE_GROUP = 256;

    /** Rows per group of the matrix-vector kernel: 8 threads (lanes) per row. */
    private static final int GEMV_ROWS = 8;

    private static final Set<String> TYPES = Set.of("INT32", "FP32");

    private final GpuDevice device;

    private final List<GpuComputePipeline> pipelines = new ArrayList<>();

    private final GpuComputePipeline quantize;

    private final GpuComputePipeline dequantize;

    private final GpuComputePipeline gemv;

    /**
     * Compiles the kernels on {@code device}.
     *
     * @param device the device to run on
     * @throws IllegalArgumentException if {@code device} is null
     * @throws org.dynamisengine.gpu.api.compute.ComputeException if the device cannot create the pipelines
     */
    public GpuInt8(GpuDevice device) {
        KernelDispatch.notNull(device, "device");
        try {
            quantize = add(device, "quantize_int8", QUANTIZE_GROUP, PARAMS_QUANTIZE, Access.READ, Access.READ_WRITE,
                    Access.WRITE);
            dequantize = add(device, "dequantize_int8", GROUP, PARAMS_DEQUANTIZE, Access.READ, Access.READ,
                    Access.WRITE);
            gemv = add(device, "gemv_int8", GEMV_ROWS * 8, PARAMS_GEMV, Access.READ, Access.READ, Access.READ,
                    Access.WRITE);
        } catch (RuntimeException e) {
            close();
            throw e;
        }
        this.device = device;
    }

    private GpuComputePipeline add(GpuDevice d, String name, int group, String[] params, Access... slots) {
        GpuComputePipeline p = KernelDispatch.pipeline(GemmF16.KERNELS, d, name, new Dimensions(group, 1, 1), params, TYPES, slots);
        pipelines.add(p);
        return p;
    }

    /**
     * Records {@code Formats.quantizeInt8}: {@code n} floats from {@code x[xOff]}, by blocks of {@link #QBLOCK},
     * become int8 codes {@code q[qOff ..]} (four per word) and one scale per block {@code scales[sOff ..]}. Each
     * block's scale is {@code max|x| / 127} (rounded up to a float when below {@code 2^-126}), and each code is
     * {@code rint(x / scale)} within ±127; an all-zero block gets scale 0 and codes 0. A block holding a NaN or an
     * infinity gets the scale NaN and codes 0 (the CPU method throws instead; see the class comment). Nothing is
     * recorded when {@code n} is 0.
     *
     * @param encoder the encoder to record into
     * @param x the floats
     * @param xOff the element index of the first float
     * @param n the number of values, a non-negative multiple of 32
     * @param q receives {@code n} codes, packed four per word
     * @param qOff the code index of the first code (any value; a partly covered word keeps its other codes)
     * @param scales receives {@code n / 32} scales
     * @param sOff the element index of the first scale
     * @return {@code encoder}
     * @throws IllegalArgumentException if {@code n} is not a non-negative multiple of 32, an offset is negative, a
     *         buffer is too small, two of the buffers are the same, or an argument is null
     * @throws org.dynamisengine.gpu.api.compute.ComputeException if the dispatch exceeds the device's limits
     */
    public GpuCommandEncoder quantizeInt8(GpuCommandEncoder encoder, GpuBuffer x, long xOff, int n, GpuBuffer q,
            long qOff, GpuBuffer scales, long sOff) {
        KernelDispatch.notNull(encoder, "encoder");
        blockCount(n);
        KernelDispatch.range(x, xOff, n, "x");
        packed(q, qOff, n, 4, "q");
        KernelDispatch.range(scales, sOff, n / QBLOCK, "scales");
        distinct(q, "q", x, "x");
        distinct(scales, "scales", x, "x");
        distinct(scales, "scales", q, "q");
        if (n == 0) {
            return encoder;
        }
        Dimensions groups = KernelDispatch.grid(device.capabilities(), groups(words(qOff, n, 4), QUANTIZE_GROUP));
        byte[] params = new KernelDispatch.Params(PARAMS_QUANTIZE).u32(xOff).u32(n).u32(qOff).u32(sOff)
                .u32(groups.x()).bytes();
        return KernelDispatch.dispatch(encoder, quantize, Map.of(0, x, 1, q, 2, scales), params, groups);
    }

    /**
     * Records {@code Formats.dequantizeInt8}: {@code x[xOff + i] = q[qOff + i]·scales[sOff + i / 32]} for {@code i}
     * in {@code [0, n)}, {@code q} packed four codes per word. Nothing is recorded when {@code n} is 0.
     *
     * @param encoder the encoder to record into
     * @param q the codes, packed four per word
     * @param qOff the code index of the first code
     * @param scales the {@code n / 32} block scales
     * @param sOff the element index of the first scale
     * @param x receives {@code n} floats
     * @param xOff the element index of the first result
     * @param n the number of values, a non-negative multiple of 32
     * @return {@code encoder}
     * @throws IllegalArgumentException if {@code n} is not a non-negative multiple of 32, an offset is negative, a
     *         buffer is too small, {@code x} is {@code q} or {@code scales}, or an argument is null
     * @throws org.dynamisengine.gpu.api.compute.ComputeException if the dispatch exceeds the device's limits
     */
    public GpuCommandEncoder dequantizeInt8(GpuCommandEncoder encoder, GpuBuffer q, long qOff, GpuBuffer scales,
            long sOff, GpuBuffer x, long xOff, int n) {
        KernelDispatch.notNull(encoder, "encoder");
        blockCount(n);
        packed(q, qOff, n, 4, "q");
        KernelDispatch.range(scales, sOff, n / QBLOCK, "scales");
        KernelDispatch.range(x, xOff, n, "x");
        distinct(x, "x", q, "q");
        distinct(x, "x", scales, "scales");
        if (n == 0) {
            return encoder;
        }
        Dimensions groups = KernelDispatch.grid(device.capabilities(), groups(n, GROUP));
        byte[] params = new KernelDispatch.Params(PARAMS_DEQUANTIZE).u32(qOff).u32(sOff).u32(xOff).u32(n)
                .u32(groups.x()).bytes();
        return KernelDispatch.dispatch(encoder, dequantize, Map.of(0, q, 1, scales, 2, x), params, groups);
    }

    /**
     * Records {@code dest[destOff] = Formats.dotInt8(q, qOff, scales, sOff, x, xOff, n)}: the dot product of
     * {@code n} int8 block-quantized weights (codes packed four per word) with floats, without dequantizing, in
     * Vectrix's order (eight lanes, fused multiply-adds, {@code Blasf}'s lane combine). For {@code n == 0} it writes
     * 0. This is {@link #gemvInt8} with one row.
     *
     * @param encoder the encoder to record into
     * @param q the codes, packed four per word
     * @param qOff the code index of the first code
     * @param scales the {@code n / 32} block scales
     * @param sOff the element index of the first scale
     * @param x the floats
     * @param xOff the element index of the first float
     * @param n the number of elements, a non-negative multiple of 32
     * @param dest receives the dot product
     * @param destOff the element index of the result
     * @return {@code encoder}
     * @throws IllegalArgumentException if {@code n} is not a non-negative multiple of 32, an offset is negative, a
     *         buffer is too small, {@code dest} is one of the inputs, or an argument is null
     * @throws org.dynamisengine.gpu.api.compute.ComputeException if the dispatch exceeds the device's limits
     */
    public GpuCommandEncoder dotInt8(GpuCommandEncoder encoder, GpuBuffer q, long qOff, GpuBuffer scales, long sOff,
            GpuBuffer x, long xOff, int n, GpuBuffer dest, long destOff) {
        KernelDispatch.notNull(encoder, "encoder");
        blockCount(n);
        return gemv(encoder, 1, n, q, qOff, scales, sOff, x, xOff, dest, destOff, "dest");
    }

    /**
     * Records {@code Formats.gemvInt8}: {@code y = W·x} for an {@code m×n} int8 block-quantized row-major {@code W}
     * (row {@code r} at codes {@code q[qOff + r·n ..]}, packed four per word, and scales
     * {@code scales[sOff + r·n/32 ..]}); each {@code y[yOff + r]} is {@link #dotInt8} of the row and {@code x}.
     * Nothing is recorded when {@code m} is 0; for {@code n == 0} the rows are 0.
     *
     * @param encoder the encoder to record into
     * @param m the number of rows, {@code >= 0}
     * @param n the number of columns, a non-negative multiple of 32
     * @param q the codes of {@code W}, row-major, packed four per word
     * @param qOff the code index of row 0
     * @param scales the block scales of {@code W}, {@code n / 32} per row
     * @param sOff the element index of row 0's scales
     * @param x the vector, {@code n} floats
     * @param xOff the element index of the first float
     * @param y receives {@code m} floats
     * @param yOff the element index of the first result
     * @return {@code encoder}
     * @throws IllegalArgumentException if {@code m < 0}, {@code n} is not a non-negative multiple of 32, an offset is
     *         negative, a buffer is too small, {@code y} is one of the inputs, or an argument is null
     * @throws org.dynamisengine.gpu.api.compute.ComputeException if the dispatch exceeds the device's limits
     */
    public GpuCommandEncoder gemvInt8(GpuCommandEncoder encoder, int m, int n, GpuBuffer q, long qOff,
            GpuBuffer scales, long sOff, GpuBuffer x, long xOff, GpuBuffer y, long yOff) {
        KernelDispatch.notNull(encoder, "encoder");
        if (m < 0) {
            throw new IllegalArgumentException("m must not be negative: " + m);
        }
        blockCount(n);
        return gemv(encoder, m, n, q, qOff, scales, sOff, x, xOff, y, yOff, "y");
    }

    private GpuCommandEncoder gemv(GpuCommandEncoder encoder, int m, int n, GpuBuffer q, long qOff, GpuBuffer scales,
            long sOff, GpuBuffer x, long xOff, GpuBuffer y, long yOff, String yName) {
        packed(q, qOff, (long) m * n, 4, "q");
        KernelDispatch.range(scales, sOff, (long) m * (n / QBLOCK), "scales");
        KernelDispatch.range(x, xOff, n, "x");
        KernelDispatch.range(y, yOff, m, yName);
        distinct(y, yName, q, "q");
        distinct(y, yName, scales, "scales");
        distinct(y, yName, x, "x");
        if (m == 0) {
            return encoder;
        }
        Dimensions groups = KernelDispatch.grid(device.capabilities(), groups(m, GEMV_ROWS));
        byte[] params = new KernelDispatch.Params(PARAMS_GEMV).u32(m).u32(n).u32(qOff).u32(sOff).u32(xOff).u32(yOff)
                .u32(groups.x()).bytes();
        return KernelDispatch.dispatch(encoder, gemv, Map.of(0, q, 1, scales, 2, x, 3, y), params, groups);
    }

    /** Releases the pipelines; work already recorded keeps them alive until it completes. Idempotent. */
    @Override
    public void close() {
        RuntimeException first = null;
        for (GpuComputePipeline p : pipelines) {
            try {
                p.close();
            } catch (RuntimeException e) {
                if (first == null) {
                    first = e;
                }
            }
        }
        if (first != null) {
            throw first;
        }
    }

    private static void blockCount(int n) {
        if (n < 0 || n % QBLOCK != 0) {
            throw new IllegalArgumentException("n must be a multiple of " + QBLOCK + ": " + n);
        }
    }

    /**
     * Checks that {@code n} packed elements, {@code perWord} to a 32-bit word, fit {@code buffer} from element
     * {@code off}, with 32-bit element indices.
     */
    private static void packed(GpuBuffer buffer, long off, long n, int perWord, String name) {
        KernelDispatch.notNull(buffer, name);
        long capacity = KernelDispatch.elements(buffer) * perWord;
        if (n < 0 || off < 0 || off > capacity - n || off + n - 1 > org.dynamisengine.gpu.api.compute.kit.Checks.MAX_INDEX) {
            throw new IllegalArgumentException(name + " must hold " + n + " packed values from offset " + off
                    + " (has " + capacity + ", " + perWord + " per word)");
        }
    }

    private static void distinct(GpuBuffer out, String outName, GpuBuffer in, String inName) {
        if (out == in) {
            throw new IllegalArgumentException(outName + " must be a different buffer from " + inName);
        }
    }

    /** The number of words holding packed elements {@code [off, off + n)}, {@code perWord} to a word; n >= 1. */
    private static long words(long off, long n, int perWord) {
        return (off + n - 1) / perWord - off / perWord + 1;
    }

    private static long groups(long work, int perGroup) {
        return (work + perGroup - 1) / perGroup;
    }
}

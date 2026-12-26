package org.dynamisengine.nn.step10;

import org.dynamisengine.gpu.primitives.QuantizedMatrix;

/** CPU regression for nonfinite or potentially overflowing GGML block parameters at the end of multi-row weights. */
public final class ReconstructionRangeCheck {
    public static void main(String[] args) {
        for (var format : new QuantizedMatrix.Format[]{QuantizedMatrix.Format.Q4K, QuantizedMatrix.Format.Q6K}) {
            var w = new QuantizedMatrix(format,256,2,512);
            var data = new byte[Math.toIntExact(w.bytes())];
            require(ReconstructionRange.withinFiniteHalf(w,data));
            int stride = format == QuantizedMatrix.Format.Q4K ? 16 : 20;
            int last = Math.toIntExact(w.parameterOffset() + w.parameterBytes()) - stride;
            for (float valid : new float[]{Float.float16ToFloat((short)1), -0.01f, 1f}) {
                set(data,last,valid);
                require(ReconstructionRange.withinFiniteHalf(w,data));
            }
            for (float invalid : new float[]{-65504f,Float.NaN,Float.POSITIVE_INFINITY,Float.NEGATIVE_INFINITY}) {
                set(data,last,invalid);
                require(!ReconstructionRange.withinFiniteHalf(w,data));
            }
            if (format == QuantizedMatrix.Format.Q4K) {
                set(data,last,0);
                set(data,last+2,-65504f);
                require(!ReconstructionRange.withinFiniteHalf(w,data));
            }
        }
        System.out.println("Finite FP16 reconstruction block-range checks passed");
    }

    private static void set(byte[] data, int at, float value) {
        short v = Float.floatToFloat16(value);
        data[at]=(byte)v;
        data[at+1]=(byte)(v>>>8);
    }

    private static void require(boolean result) {
        if (!result) throw new AssertionError("Incorrect finite-range classification");
    }
}

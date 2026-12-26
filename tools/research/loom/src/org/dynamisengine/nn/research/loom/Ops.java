package org.dynamisengine.nn.research.loom;

/** The native side implements tensor operations independently of checkpoint architecture. */
final class Ops {
    static { System.loadLibrary("loomprimitives"); }
    private Ops() {}
    static native void trackStorage();
    static native void tagCache(long handle);
    static native long[] peaks();
    static native void sync();
    static native long allocated(boolean driver);
    static native void threads(int count);
    static native long weight(long address,long[] dimensions,boolean mps);
    static native long tokens(int[] ids,boolean mps);
    static native long linear(long input,long weight,long bias);
    static native long layerNorm(long input,long weight,long bias,double epsilon);
    static native long rms(long x,double epsilon,int axes);
    static native long gelu(long x,boolean approximate);
    static native long view(long x,long... shape);
    static native long sigmoid(long x);
    static native long cast(long x,boolean fp32);
    static native long add(long x,long y);
    static native long multiply(long x,long y);
    static native long scale(long x,double scalar);
    static native long divide(long x,double scalar);
    static native long complement(long x);
    static native long cat(long a,long b,int axis);
    static native long selectRows(long x,long tokens);
    static native long slice(long x,int axis,int start,int end);
    static native long own(long x,boolean copy);
    static native long contract(long x,long y,int kind);
    static native long rope(long x,int past,int width,double maxTimescale);
    static native long attention(long q,long k,long v,int past);
    static native float[] floats(long x);
    static native void free(long h);
}

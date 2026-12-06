package org.dynamisengine.nn.gpu.primitives;

import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.StridedView;
import org.dynamisengine.gpu.kernels.Cast;
import org.dynamisengine.gpu.kernels.GpuFp8;

/** The format operations exercised together by the parity corpus. */
final class FormatFixture implements AutoCloseable {
    final GpuFp8 fp8;
    final GpuInt8 int8;
    final Cast cast;

    FormatFixture(GpuDevice device) {
        fp8 = new GpuFp8(device);
        int8 = new GpuInt8(device);
        cast = Cast.create(device);
    }

    void toBf16(GpuCommandEncoder encoder, GpuBuffer x, long xOff, GpuBuffer h, long hOff, int n) {
        cast.cast(encoder, Cast.Type.FP32, Cast.Type.BF16, x, StridedView.contiguous(xOff, n),
                h, StridedView.contiguous(hOff, n));
    }

    void fromBf16(GpuCommandEncoder encoder, GpuBuffer h, long hOff, GpuBuffer x, long xOff, int n) {
        cast.cast(encoder, Cast.Type.BF16, Cast.Type.FP32, h, StridedView.contiguous(hOff, n),
                x, StridedView.contiguous(xOff, n));
    }

    public void close() {
        cast.close();
        int8.close();
        fp8.close();
    }
}

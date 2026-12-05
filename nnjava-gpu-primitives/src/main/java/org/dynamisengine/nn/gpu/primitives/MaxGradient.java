package org.dynamisengine.nn.gpu.primitives;

import java.util.List;
import java.util.Map;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.Access;
import org.dynamisengine.gpu.api.compute.GpuBuffer;
import org.dynamisengine.gpu.api.compute.GpuCapabilities;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.kit.Checks;
import org.dynamisengine.gpu.api.compute.kit.Grid;
import org.dynamisengine.gpu.api.compute.kit.ParameterLayout;
import org.dynamisengine.gpu.api.compute.kit.PipelineSet;
import org.dynamisengine.gpu.api.compute.kit.StridedView;
import org.dynamisengine.gpu.kernels.DebugChecks;
import org.dynamisengine.gpu.kernels.Reduce;
import org.dynamisengine.gpu.kernels.Views;

/** Distributes an upstream gradient through the indices selected by argmax. */
public final class MaxGradient implements AutoCloseable {
    private final GpuDevice device;
    private final DebugChecks debug;
    private final ParameterLayout maxBackwardLayout = ParameterLayout.of(GemmF16.KERNELS, "reduce_max_backward");
    private PipelineSet maxBackward;
    private boolean closed;

    public MaxGradient(GpuDevice device) {
        this.device = Checks.notNull(device, "device");
        this.debug = new DebugChecks(device);
    }

    /**
     * Records the gradient of a max along dimension {@code axis} (1.14.0): {@code dx = dy} at the index {@code indices}
     * holds for its row ({@link Reduce#argmaxAxis}'s output: the first largest element, or the first NaN) and 0 elsewhere.
     * dx has the input's shape; indices (uint32) and dy have it without the axis. Overwrites dx.
     */
    public GpuCommandEncoder maxBackward(GpuCommandEncoder encoder, GpuBuffer indices, StridedView iv, GpuBuffer dy, StridedView dyv,
            int axis, GpuBuffer dx, StridedView dxv) {
        if (closed) throw new IllegalStateException("closed");
        var dxp = Views.moveToLast(dxv, axis);
        var dx4 = dxp.withRank(4);
        var i4 = Views.rows(dxp, dx4, iv, "indices");
        var g4 = Views.rows(dxp, dx4, dyv, "dy");
        iv.check(indices, 4, "indices");
        dyv.check(dy, 4, "dy");
        dxv.checkWritable(dx, 4, "dx");
        long count = Checks.u32(dx4.elements(), "element count");
        if (count == 0) return encoder;
        if (maxBackward == null) {
            maxBackward = PipelineSet.compile(device, List.of(GemmF16.KERNELS.pipeline("reduce_max_backward",
                    List.of(Access.READ, Access.READ, Access.WRITE, Access.READ_WRITE), Set.of(GpuCapabilities.FP32), Set.of(), debug.constants(Map.of()))));
        }
        var grid = Grid.forThreads(device.capabilities(), count, GemmF16.KERNELS.localSize("reduce_max_backward").x());
        var block = maxBackwardLayout.block().u32("count", count).u32("gridX", grid.gridX()).u32("iLength", DebugChecks.length(indices))
                .u32("dyLength", DebugChecks.length(dy)).u32("dxLength", DebugChecks.length(dx));
        Views.broadcastStrides(block, "i", i4);
        Views.broadcastStrides(block, "dy", g4);
        byte[] params = block.view("dx", dx4).bytes();
        debug.before(encoder);
        encoder.dispatch(maxBackward.get(0), Map.of(0, indices, 1, dy, 2, dx, 3, debug.buffer()), params, grid.groups(), "reduce.max.backward");
        debug.after(encoder);
        return encoder;
    }

    /** {@link #maxBackward} on the CPU: dx over x's shape (with the axis moved last), from argmax's indices and dy. */
    public static void referenceMaxBackward(int[] indices, StridedView iv, float[] dy, StridedView dyv, int axis, float[] dx, StridedView dxv) {
        var dxp = Views.moveToLast(dxv, axis);
        var dx4 = dxp.withRank(4);
        var i4 = Views.rows(dxp, dx4, iv, "indices");
        var g4 = Views.rows(dxp, dx4, dyv, "dy");
        long rowCount = Views.rowCount(dx4), n = dx4.extent(3);
        for (long row = 0; row < rowCount; row++) {
            int idx = indices[(int) Views.at(i4, row, 0)];
            float g = dy[(int) Views.at(g4, row, 0)];
            for (long j = 0; j < n; j++) dx[(int) Views.at(dx4, row, j)] = j == idx ? g : 0f;
        }
    }

    @Override public void close() {
        if (!closed) {
            closed = true;
            PipelineSet.closeAll(maxBackward, debug);
        }
    }
}

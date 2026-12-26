package org.dynamisengine.nn.inference.llama31metal;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.dynamisengine.gpu.api.compute.*;

public final class Step16Down implements AutoCloseable {
    private static final int K=14336, N=4096;
    private static final byte[] NO_PARAMETERS = new byte[0];
    private final GpuDevice device;
    private final Map<Integer,GpuComputePipeline> kernels = new HashMap<>();

    public Step16Down(GpuDevice device) {
        if (device.adapter().backend()!=Backend.METAL || !device.adapter().name().equals("Apple M4 Max") ||
                device.capabilities().minSubgroupSize()!=32 || device.capabilities().maxSubgroupSize()!=32)
            throw new IllegalArgumentException("Native M4 Max Metal and SIMD width 32 required");
        this.device=device;
    }
    private GpuComputePipeline compile(boolean q6,int rows) {
        String name="step16_down_q"+(q6?"6":"4")+"_r"+rows;
        byte[] msl;
        try (var stream=Step16Down.class.getResourceAsStream("/"+name+".metal")) {
            if (stream==null) throw new IllegalStateException("Missing shader "+name);
            msl=stream.readAllBytes();
        } catch (IOException ex) { throw new UncheckedIOException(ex); }
        var bundle=new KernelBundle(name,"1",Map.of(Backend.METAL,new KernelBundle.Executable(KernelBundle.Format.MSL_SOURCE,msl)));
        var layout=new BindingLayout(List.of(new BindingLayout.BufferBinding(0,Access.READ,2L*K),
                new BindingLayout.BufferBinding(1,Access.READ,weightBytes(q6)),new BindingLayout.BufferBinding(2,Access.READ,weightBytes(q6)),new BindingLayout.BufferBinding(3,Access.READ,2L*N),
                new BindingLayout.BufferBinding(4,Access.WRITE,2L*N)),0);
        return device.pipeline(new PipelineDescriptor(bundle,name,layout,new Dimensions(64,1,1),Map.of(),
                Set.of(GpuCapabilities.FP16,GpuCapabilities.FP32),Set.of(GpuCapabilities.SUBGROUP_SHUFFLE)));
    }
    private static long weightBytes(boolean q6) {return (long)N*K/256*(q6?212:144);}
    public void encode(GpuCommandEncoder e, GpuBuffer input,GpuBuffer weights,GpuBuffer output,GpuBuffer residual,boolean q6,int rowsPerSimd) {
        if (rowsPerSimd!=1 && rowsPerSimd!=2 && rowsPerSimd!=4) throw new IllegalArgumentException("rows per SIMD group");
        if (input.offset()%16!=0 || weights.offset()%16!=0 || residual.offset()%2!=0 || output.offset()%2!=0)
            throw new IllegalArgumentException("Unaligned down input or output");
        int key=(q6?8:0)+rowsPerSimd;
        var pipeline=kernels.get(key);
        if (pipeline==null) {
            pipeline=compile(q6,rowsPerSimd);
            kernels.put(key,pipeline);
        }
        e.dispatch(pipeline,Map.of(0,input,1,weights,2,weights,3,residual,4,output),NO_PARAMETERS,
                new Dimensions(N/(2*rowsPerSimd),1,1),pipeline.descriptor().entryPoint());
    }
    @Override public void close() {kernels.values().forEach(GpuComputePipeline::close);kernels.clear();}
}

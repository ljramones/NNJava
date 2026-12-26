package org.dynamisengine.nn.inference.llama31metal;

import java.lang.reflect.*;
import java.nio.*;
import java.util.*;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.primitives.*;

/** CPU-only dispatch receipt. Inspect stock and shuffled public encoder calls without opening a GPU. */
public final class CheckSquare {
    interface Call { Object apply(String name, Object[] args); }
    static <T> T proxy(Class<T> type, Call handler) {
        return type.cast(Proxy.newProxyInstance(type.getClassLoader(), new Class<?>[]{type}, (p, m, a) -> {
            if (m.getName().equals("hashCode")) return System.identityHashCode(p);
            if (m.getName().equals("equals")) return p==a[0];
            return handler.apply(m.getName(),a);
        }));
    }
    static void need(boolean condition) { if(!condition) throw new AssertionError(); }
    static GpuBuffer buffer(long n) {
        return proxy(GpuBuffer.class, (m,a)->switch(m) {case "bytes"-> n;case "offset" -> 0L;case "close" ->null;default->throw new IllegalStateException(m);});
    }
    public static void main(String[] ignored) {
        var descriptors=new ArrayList<PipelineDescriptor>();
        var parameters=new ArrayList<byte[]>();
        var groups=new ArrayList<Dimensions>();
        var maps=new ArrayList<Map<?,?>>();
        var max=new Dimensions(1024,1024,1024);
        var caps=new GpuCapabilities(1L<<34,1L<<34,4,31,4096,max,1024,max,Set.of("FP16","FP32"),Set.of(),true,32,32,65536);
        var adapter=proxy(GpuAdapter.class,(m,a)-> switch(m) {case "name"->"Apple M4 Max";case "backend"->Backend.METAL;case "capabilities" -> caps;default->throw new IllegalStateException(m);});
        var device=proxy(GpuDevice.class,(m,a)->switch(m){
            case "adapter" -> adapter;case "capabilities"->caps;case "allocate"->buffer(4);
            case "pipeline" -> {descriptors.add((PipelineDescriptor)a[0]);yield proxy(GpuComputePipeline.class,(name,args)->null);}
            default -> throw new IllegalStateException(m);
        });
        var encoder=proxy(GpuCommandEncoder.class,(m,a)->{
            if(!m.equals("dispatch"))throw new IllegalStateException(m);
            maps.add((Map<?,?>)a[1]); parameters.add((byte[])a[2]); groups.add((Dimensions)a[3]); return null;
        });
        var qm=new QuantizedMatrix(QuantizedMatrix.Format.Q4K,256,4096,4096);
        var in=buffer(8192);var w=buffer(qm.bytes());var out=buffer(8192);var residual=buffer(8192);
        try(var stock=QuantizedGemm.create(device,GemmF16.Input.FP16,Precision.FP16);var candidate=new Step16Square(device)){
            var shape=GemmF16.Shape.ofTransposedB(1,4096,4096,1,0);
            for(var role:List.of("Q","O")){
                var ep=role.equals("O")?GemmF16.Epilogue.NONE.withResidual():GemmF16.Epilogue.NONE;
                var r=role.equals("O")?residual:null;
                stock.encode(encoder,in,qm,w,out,shape,ep,null,null,r);
                candidate.encode(encoder,in,w,out,r);
            }
        }
        need(descriptors.size()==2);
        var a=descriptors.getFirst();var b=descriptors.getLast();
        need(a.entryPoint().equals(b.entryPoint()) && a.localSize().equals(b.localSize()) && a.layout().equals(b.layout()) && a.specialization().equals(b.specialization()));
        need(a.kernel().executable(Backend.METAL).identity().endsWith("df512280eb9e815bbbd42f0dbc24c05d7ad18d34eb443973b7dfa323a565bf31"));
        need(b.kernel().executable(Backend.METAL).identity().endsWith("0f61abf433d362667fadcb32978a164aedb74a8f6a197b459b035dc2ba0cac1c"));
        for(int i=0;i<4;i++){
            need(groups.get(i).equals(new Dimensions(256,1,1)));
            need(maps.get(i).get(0)==in && maps.get(i).get(1)==w && maps.get(i).get(2)==out);
            need(maps.get(i).get(3)==maps.get(i).get(4));
            need(i<2 ? maps.get(i).get(5)==maps.get(i).get(4) : maps.get(i).get(5)==residual);
            need(ByteBuffer.wrap(parameters.get(i)).order(ByteOrder.LITTLE_ENDIAN).getInt(64)==(i<2?0:1));
        }
        need(Arrays.equals(parameters.get(0),parameters.get(1)) && Arrays.equals(parameters.get(2),parameters.get(3)));
        System.out.println("PASS: stock/Q/O candidate ABI, specialization, all parameter bytes, group dimensions, tensor bindings, shader hashes.");
    }
}

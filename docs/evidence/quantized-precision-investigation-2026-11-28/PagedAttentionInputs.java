package org.dynamisengine.nn.bench;
import java.nio.*; import java.nio.file.*; import java.lang.reflect.*; import java.util.*;
import org.dynamisengine.nn.backend.*; import org.dynamisengine.nn.runtime.*; import org.dynamisengine.nn.pretrained.*; import org.dynamisengine.nn.tensor.*;
import org.dynamisengine.nn.transformer.*;
public final class PagedAttentionInputs {
 static Backend delegate; static Path directory;
 static void dump(KernelTensor tensor,String name) throws Exception {
  float[] values=new float[Math.toIntExact(tensor.layout().shape().elements())]; delegate.download(tensor,values).await();
  var bytes=ByteBuffer.allocate(values.length*4).order(ByteOrder.LITTLE_ENDIAN); for(float v:values)bytes.putFloat(v); Files.write(directory.resolve(name+".f32"),bytes.array());
 }
 public static void main(String[] args) throws Exception {
  directory=Path.of(args[3]);Files.createDirectories(directory);
  var reference=new BenchmarkReference(Path.of(args[0]),Path.of(args[2]),Path.of(args[1]));
  var provider=ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get).filter(p->p.id().equals("dynamis-gpu-throughput")).findFirst().orElseThrow();
  delegate=BackendProviders.open(provider.id(),provider.devices().stream().filter(d->d.id().startsWith("METAL:")).findFirst().orElseThrow().id());
  Backend watched=(Backend)Proxy.newProxyInstance(Backend.class.getClassLoader(),new Class<?>[]{Backend.class},(p,m,a)->{
   try {
    Object result=m.invoke(delegate,a);
    if(m.getName().equals("createPagedAttention")) {
     var state=(PagedAttentionState)result;
     return Proxy.newProxyInstance(PagedAttentionState.class.getClassLoader(),new Class<?>[]{PagedAttentionState.class},(p2,m2,a2)->{
      try {
       boolean capture=m2.getName().equals("attend") && ((Integer)a2[0])==0 && ((Integer)a2[1])==0;
       if(capture){dump((KernelTensor)a2[2],"query");dump((KernelTensor)a2[3],"key");dump((KernelTensor)a2[4],"value");}
       Object out=m2.invoke(state,a2);
       if(capture){((Completion)out).await();dump((KernelTensor)a2[5],"output");}
       return out;
      } catch(InvocationTargetException e){throw e.getCause();}
     });
    }
    return result;
   }catch(InvocationTargetException e){throw e.getCause();}
  });
  try(var context=ExecutionContext.create(watched);var model=GgufLlamaCheckpoint.open(Path.of(args[1])).load(context,reference.capacity);
      var session=model.newSession(1,InferenceOptions.pagedFp16());var prompt=context.tensor(reference.cases.getFirst().prompt(),Shape.of(1,512));var output=session.prefill(prompt)) { context.synchronize(); }
 }
}

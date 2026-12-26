package org.dynamisengine.nn.step10;

import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.util.*;
import org.dynamisengine.gpu.metal.MetalProvider;

/** Synchronous stock inference at a fixed occupied context, reusing the verified prefix between trials. */
public final class ContextProbe {
    private static final Set<Integer> OFFSETS = Set.of(0,63,64,127);
    private static final int STEPS = 128;
    public static void main(String[] args) throws Exception {
        Path out = Path.of(args[2]);
        int prefix = Integer.parseInt(args[3]);
        if (prefix != 4096 && prefix != 32768) throw new IllegalArgumentException("Unsupported context");
        var lines = Files.readAllLines(Path.of(args[1]));
        if (lines.size()!=prefix+STEPS+1 || !lines.getFirst().equals("position,input_token"))
            throw new IllegalArgumentException("Invalid inventory");
        int[] ids = new int[prefix+STEPS];
        for (int i=0; i<ids.length; i++) {
            String[] row = lines.get(i+1).split(",");
            ids[i]=Integer.parseInt(row[1]);
            if (Integer.parseInt(row[0])!=i || ids[i]<0 || ids[i]>=LlamaMetal.VOCAB) throw new IllegalArgumentException("ID "+i);
        }
        if (ids[0]!=128000) throw new IllegalArgumentException("Initial BOS");
        var adapter = new MetalProvider().adapters().stream().filter(a->a.name().contains("M4 Max")).findFirst().orElseThrow();
        try(var file=Gguf.open(Path.of(args[0])); var device=adapter.open(); var model=new LlamaMetal(device,file,ids.length);
            var input=new BufferedReader(new InputStreamReader(System.in)); var seq=model.sequence()) {
            if (model.prefillReconstruction(true)!=224) throw new IllegalStateException("ineligible prefill");
            float[] host = new float[LlamaMetal.VOCAB];
            long startPrefix=System.nanoTime();
            for(int p=0; p<prefix; p+=512) {
                int end=p+511;
                var batch=model.append(seq,ids,p,512,new int[]{end},false);
                consume(batch.logits()[0],host);
                if(end==prefix-1) Files.write(out.resolve("logits-"+end+".f32"),batch.logits()[0]);
            }
            System.err.println("context-prefix-ns "+(System.nanoTime()-startPrefix));
            System.out.println("ready");
            for(String request; (request=input.readLine())!=null && !request.equals("quit");) {
                if(!Set.of("capture","warm","bench","trace").contains(request)) throw new IllegalArgumentException(request);
                model.rewind(seq,prefix);
                if(seq.tokens()!=prefix) throw new IllegalStateException("Invalid prefix");
                var times=new long[STEPS];
                var gpu=new long[STEPS];
                var stageRows=new ArrayList<String>();
                long begin=System.nanoTime();
                for(int i=0;i<STEPS;i++) {
                    int p=prefix+i;
                    boolean trace=request.equals("trace") && OFFSETS.contains(i);
                    long start=System.nanoTime();
                    var result=model.append(seq,ids,p,1,new int[]{p},trace);
                    consume(result.logits()[0],host);
                    times[i]=System.nanoTime()-start;
                    gpu[i]=result.gpuNs();
                    if(request.equals("capture") && OFFSETS.contains(i)) Files.write(out.resolve("logits-"+p+".f32"),result.logits()[0]);
                    if(trace) result.stages().forEach((label,ns)->stageRows.add(p+","+label+","+result.dispatchCounts().get(label)+","+ns));
                }
                long elapsed=System.nanoTime()-begin;
                if (seq.tokens()!=ids.length) throw new IllegalStateException("Invalid suffix");
                if(request.equals("trace")) {
                    stageRows.addFirst("position,stage,calls,dispatch_sum_ns");
                    Files.write(out.resolve("trace.csv"),stageRows);
                }
                var reply=new StringBuilder("result ").append(request).append(' ').append(elapsed);
                for(long t:times) reply.append(' ').append(t);
                for(long t:gpu) reply.append(' ').append(t);
                System.out.println(reply);
            }
        }
    }
    private static void consume(byte[] bytes,float[] host) {
        if(bytes.length!=host.length*Float.BYTES) throw new IllegalStateException("Missing vocabulary rows");
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(host);
        if(!Float.isFinite(host[0])) throw new IllegalStateException("Nonfinite first value");
    }
}

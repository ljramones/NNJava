import java.io.*;
import java.lang.management.ManagementFactory;
import java.nio.*;
import java.nio.file.*;
import java.util.*;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.Phase14;

public class Resident14 {
    static final int DEPTH=4096, COUNT=128, VOCAB=128256;
    static byte[] raw(float[] y) {
        var buf=ByteBuffer.allocate(y.length*4).order(ByteOrder.LITTLE_ENDIAN);
        buf.asFloatBuffer().put(y); return buf.array();
    }
    public static void main(String[] args) throws Exception {
        Path out=Path.of(args[2]);
        var csv=Files.readAllLines(Path.of(args[1]));
        if (csv.size()!=DEPTH+COUNT+1 || !csv.getFirst().equals("position,input_token")) throw new IllegalArgumentException("IDs");
        int[] ids=new int[csv.size()-1];
        for (int i=0;i<ids.length;i++) {
            String[] fields=csv.get(i+1).split(",");
            if(Integer.parseInt(fields[0])!=i) throw new IllegalArgumentException("Position");
            ids[i]=Integer.parseInt(fields[1]);
        }
        var vm=ManagementFactory.getRuntimeMXBean();
        var metadata=new ArrayList<String>();
        metadata.add("trial,request,uptime_ms,monotonic_ns,truncate_ns,trajectory_start_ns,trajectory_end_ns");
        var phase=new ArrayList<String>();
        phase.add("trial,offset,call_start_ns,call_end_ns,append_ns,encoder_ns,reserve_end_ns,submit_start_ns,submit_end_ns,await_end_ns,copy_end_ns,close_end_ns,gpu_ns");
        try (var model=LlamaModel.open(Path.of(args[0]),ids.length,LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512);
             var session=model.session(); var input=new BufferedReader(new InputStreamReader(System.in))) {
            if(model.reconstructionWeightCount()!=224) throw new IllegalStateException("Weights");
            float[] prefix=session.prefill(Arrays.copyOf(ids,DEPTH));
            Files.write(out.resolve("logits-4095.f32"),raw(prefix));
            System.out.println("ready");
            int trial=0;
            for(String request; (request=input.readLine())!=null && !request.equals("quit");) {
                if(request.equals("activate")) { Phase14.activate(Path.of(args[3]));System.out.println("result activate");continue; }
                if(!Set.of("capture","warm","bench","diagnostic").contains(request)) throw new IllegalArgumentException(request);
                long uptime=vm.getUptime(), anchor=System.nanoTime();
                session.truncate(DEPTH);
                long reset=System.nanoTime()-anchor;
                if(session.position()!=DEPTH) throw new IllegalStateException("Prefix");
                long[] wall=new long[COUNT],ticks=new long[COUNT];long[][] obs=new long[COUNT][9];
                boolean capture=request.equals("capture"), diagnostic=request.equals("diagnostic");
                long start=System.nanoTime();
                for(int i=0;i<COUNT;i++) {
                    long tick=System.nanoTime();
                    float[] y=session.decode(ids[DEPTH+i]);
                    if(y.length!=VOCAB || !Float.isFinite(y[0])) throw new IllegalStateException("Full vocabulary");
                    long stop=System.nanoTime();
                    ticks[i]=tick;wall[i]=stop-tick;
                    if(capture) Files.write(out.resolve("logits-"+(DEPTH+i)+".f32"),raw(y));
                    if(diagnostic) {
                        Phase14.snapshot(obs[i]);
                        if((i==0 || i==63 || i==64 || i==127) && !Arrays.equals(raw(y),Files.readAllBytes(out.resolve("logits-"+(DEPTH+i)+".f32")))) throw new IllegalStateException("Phase output mismatch");
                    }
                }
                long end=System.nanoTime();
                if(session.position()!=DEPTH+COUNT) throw new IllegalStateException("Suffix");
                trial++;
                metadata.add(trial+","+request+","+uptime+","+anchor+","+reset+","+start+","+end);
                for(int i=0;i<COUNT;i++) {
                    StringBuilder line=new StringBuilder().append(trial).append(',').append(i).append(',').append(ticks[i]).append(',').append(ticks[i]+wall[i]);
                    if(diagnostic) for(long t:obs[i]) line.append(',').append(t);
                    phase.add(line.toString());
                }
                StringBuilder reply=new StringBuilder("result ").append(request).append(' ').append(end-start);
                for(long ns:wall) reply.append(' ').append(ns);
                System.out.println(reply);
            }
        } finally {
            Files.write(out.resolve("java-trials.csv"),metadata);
            Files.write(out.resolve("java-timestamps.csv"),phase);
        }
    }
}

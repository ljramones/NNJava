import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Set;

import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.ContextTrace;

/** Public caller for one resident prefix. The agent changes the trace implementation only after all ordinary rounds. */
public class ContextClient {
    private static final int STEPS = 128;
    private static final Set<Integer> OFFSETS = Set.of(0,63,64,127);

    static byte[] serialize(float[] words) {
        ByteBuffer bytes=ByteBuffer.allocate(words.length*4).order(ByteOrder.LITTLE_ENDIAN);
        bytes.asFloatBuffer().put(words);
        return bytes.array();
    }
    public static void main(String[] args) throws Exception {
        int depth=Integer.parseInt(args[3]);
        Path out=Path.of(args[2]);
        var lines=Files.readAllLines(Path.of(args[1]));
        if (lines.size()!=depth+STEPS+1 || !lines.getFirst().equals("position,input_token"))
            throw new IllegalArgumentException("Invalid position and ID ledger");
        int[] ids=new int[depth+STEPS];
        for (int i=0;i<ids.length;i++) {
            String[] pair=lines.get(i+1).split(",");
            if(Integer.parseInt(pair[0])!=i) throw new IllegalArgumentException("Position "+i);
            ids[i]=Integer.parseInt(pair[1]);
        }
        try (var model=LlamaModel.open(Path.of(args[0]),ids.length,LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512);
             var session=model.session();
             var input=new BufferedReader(new InputStreamReader(System.in))) {
            if (model.reconstructionWeightCount()!=224) throw new IllegalStateException("Expected 224 eligible weights");
            long startPrefix=System.nanoTime();
            float[] last=session.prefill(Arrays.copyOf(ids,depth));
            System.err.println("public-prefix-ns "+(System.nanoTime()-startPrefix));
            Files.write(out.resolve("logits-"+(depth-1)+".f32"),serialize(last));
            System.out.println("ready");
            int traceCount=0;
            for (String req; (req=input.readLine())!=null && !req.equals("quit");) {
                if (req.equals("activate")) {
                    ContextTrace.activate(Path.of(args[4]));
                    System.out.println("result activate");
                    continue;
                }
                if (!Set.of("warm","bench","capture","trace","control").contains(req)) throw new IllegalArgumentException(req);
                session.truncate(depth);
                if (session.position()!=depth) throw new IllegalStateException("Retained prefix");
                long[] wall=new long[STEPS];
                boolean trace=req.equals("trace");
                if (trace) traceCount++;
                long start=System.nanoTime();
                for (int i=0;i<STEPS;i++) {
                    boolean capture=(trace || req.equals("capture")) && OFFSETS.contains(i);
                    if (trace && capture) ContextTrace.begin(out,traceCount,depth+i);
                    long tick=System.nanoTime();
                    float[] result=session.decode(ids[depth+i]);
                    if (result.length!=128256 || !Float.isFinite(result[0])) throw new IllegalStateException("Full logits absent");
                    wall[i]=System.nanoTime()-tick;
                    if (capture) {
                        Path file=out.resolve("logits-"+(depth+i)+".f32");
                        if (trace) {
                            ContextTrace.finish();
                            if (!Arrays.equals(serialize(result),Files.readAllBytes(file))) throw new IllegalStateException("Profile changed logits");
                        } else Files.write(file,serialize(result));
                    }
                }
                long elapsed=System.nanoTime()-start;
                if (session.position()!=depth+STEPS) throw new IllegalStateException("Advancing position");
                StringBuilder reply=new StringBuilder("result ").append(req).append(' ').append(elapsed);
                for (long ns:wall) reply.append(' ').append(ns);
                System.out.println(reply);
            }
        }
    }
}

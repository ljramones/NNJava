import java.io.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/** Offline, greedy pilot with two independent sessions over the same resident weights. */
public final class Step26 {
    static final int LIMIT = 8;
    static Path capture;
    static final LlamaModel.PrefillPrecision PRECISION = LlamaModel.PrefillPrecision.PACKED;
    static String quote(String s) {
        var b = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            if (c == '"' || c == '\\') b.append('\\').append(c);
            else if (c < 32) b.append(String.format(Locale.ROOT,"\\u%04x",(int)c));
            else b.append(c);
        }
        return b.append('"').toString();
    }
    static MessageDigest sha() {
        try {return MessageDigest.getInstance("SHA-256");}
        catch (Exception e) {throw new AssertionError(e);}
    }
    static String hex(byte[] bytes) {return HexFormat.of().formatHex(sha().digest(bytes));}
    static String prefix(int[] seq, int len) {
        var buf=ByteBuffer.allocate(4*len);
        for(int i=0;i<len;i++) buf.putInt(seq[i]);
        return hex(buf.array());
    }
    static double coin(String arm, String id, int pos) {
        long seed=26001+Integer.parseInt(arm.substring("random".length()));
        byte[] bytes=sha().digest(("step26|"+seed+"|"+id+"|"+pos).getBytes(StandardCharsets.UTF_8));
        return (ByteBuffer.wrap(bytes).getLong() >>> 11)*0x1.0p-53;
    }
    static int[] parse(String column) {
        if (column.isEmpty()) return null;
        return Arrays.stream(column.split(",")).mapToInt(Integer::parseInt).toArray();
    }
    record Distribution(int top, double[] p, String hash) {
        static Distribution from(float[] x) {
            if(x==null) return null;
            int top=0;
            var raw=ByteBuffer.allocate(4*x.length).order(ByteOrder.LITTLE_ENDIAN);
            for(int i=0;i<x.length;i++){
                if(!Float.isFinite(x[i])) throw new ArithmeticException("nonfinite logit");
                if(x[i]>x[top]) top=i;
                raw.putFloat(x[i]);
            }
            var p=new double[x.length]; double sum=0;
            for(int i=0;i<x.length;i++){p[i]=Math.exp((double)x[i]-x[top]); sum+=p[i];}
            for(int i=0;i<x.length;i++) p[i]/=sum;
            return new Distribution(top,p,hex(raw.array()));
        }
    }
    static double divergence(Distribution s, Distribution t) {
        double sum=0;
        for(int i=0;i<s.p.length;i++){
            double a=s.p[i], b=t.p[i], m=0.5*(a+b);
            if(a!=0) sum+=0.5*a*Math.log(a/m);
            if(b!=0) sum+=0.5*b*Math.log(b/m);
        }
        if(!Double.isFinite(sum) || sum< -1e-10 || sum>Math.log(2)+1e-10)throw new AssertionError("invalid JSD "+sum);
        return Math.max(0,sum);
    }
    static void raw(Path path,float[] scores) throws IOException {
        ByteBuffer out=ByteBuffer.allocate(scores.length*4).order(ByteOrder.LITTLE_ENDIAN);
        for(float x:scores)out.putFloat(x);
        Files.write(path,out.array(),StandardOpenOption.CREATE_NEW);
    }
    static String number(double x){return Double.isNaN(x)?"null":Double.toString(x);}
    static void answer(LlamaModel model, PrintWriter out, PrintWriter positions, String[] job,
            double threshold, double randomRate) throws Exception {
        String id=job[0], arm=job[1];
        int[] student=parse(job[2]), teacher=parse(job[3]);
        int[] emitted=new int[LIMIT]; int n=0,teacherSelected=0;
        boolean isDual=student!=null && teacher!=null;
        boolean selecting=arm.equals("jsd") || arm.equals("firstonly") || arm.startsWith("random");
        if(selecting && !isDual) throw new IllegalArgumentException("switch needs two contexts");
        String stop="limit";
        long preS=0,preT=0,decS=0,decT=0, ds,dt; int callsS=0,callsT=0;
        long start=System.nanoTime();
        try(var s=student==null?null:model.openSession(PRECISION);
            var t=teacher==null?null:model.openSession(PRECISION)){
            long clock=System.nanoTime();
            float[] sv=s==null?null:s.prefill(student);
            if(s!=null)preS=System.nanoTime()-clock;
            clock=System.nanoTime();
            float[] tv=t==null?null:t.prefill(teacher);
            if(t!=null)preT=System.nanoTime()-clock;
            var tok=model.tokenizer();
            for(int i=0;i<LIMIT;i++){
                if(s!=null && s.position()!=student.length+i || t!=null && t.position()!=teacher.length+i)
                    throw new AssertionError("prefix positions disagree");
                long analyze=System.nanoTime();
                Distribution sp=Distribution.from(sv),tp=Distribution.from(tv);
                double jsd=isDual?divergence(sp,tp):Double.NaN;
                if(capture!=null && arm.equals("jsd") && i==0){
                    raw(capture.resolve("audit-student.f32"),sv);
                    raw(capture.resolve("audit-source.f32"),tv);
                    Files.writeString(capture.resolve("audit-vectors.json"),"{\"id\":"+quote(id)+",\"pos\":0,\"dtype\":\"float32-little-endian\",\"student_sha256\":"+quote(sp.hash)+",\"source_sha256\":"+quote(tp.hash)+",\"jsd_nats\":"+jsd+"}");
                    capture=null;
                }
                double draw=arm.startsWith("random")?coin(arm,id,i):Double.NaN;
                boolean choose=student==null || arm.equals("dual_source") || arm.equals("firstonly") && i==0 || arm.equals("jsd")&&jsd>=threshold || arm.startsWith("random")&&draw<randomRate;
                Distribution chosen=choose?tp:sp; int token=chosen.top;
                if(choose) teacherSelected++;
                emitted[n++]=token;
                boolean eog=tok.isEndOfGeneration(token);
                boolean terminal=eog||n==LIMIT;
                if(eog) stop="eog";
                long hostNs=System.nanoTime()-analyze;
                ds=0;dt=0;
                // The emitted token is the identical logical suffix appended to both contexts.
                // Only request the next logits if a following position will be observed.
                if(!terminal && s!=null){clock=System.nanoTime();sv=s.decode(token);ds=System.nanoTime()-clock;decS+=ds;callsS++;}
                if(!terminal && t!=null){clock=System.nanoTime();tv=t.decode(token);dt=System.nanoTime()-clock;decT+=dt;callsT++;}
                positions.println("{\"id\":"+quote(id)+",\"arm\":"+quote(arm)+",\"pos\":"+i+
                    ",\"prefix_sha256\":"+quote(prefix(emitted,i))+",\"after_prefix_sha256\":"+quote(prefix(emitted,n))+
                    ",\"token\":"+token+",\"teacher\":"+choose+",\"eog\":"+eog+",\"stop\":"+terminal+
                    ",\"jsd\":"+number(jsd)+",\"random_uniform\":"+number(draw)+",\"student_top\":"+(sp==null?"null":sp.top)+
                    ",\"source_top\":"+(tp==null?"null":tp.top)+",\"student_logits_sha256\":"+(sp==null?"null":quote(sp.hash))+
                    ",\"source_logits_sha256\":"+(tp==null?"null":quote(tp.hash))+",\"chosen_prob\":"+chosen.p[token]+
                    ",\"student_p\":"+(sp==null?"null":sp.p[token])+",\"source_p\":"+(tp==null?"null":tp.p[token])+
                    ",\"analysis_ns\":"+hostNs+",\"decode_ns_s\":"+ds+",\"decode_ns_t\":"+dt+"}");
                if(terminal)break;
            }
        }
        long elapsed=System.nanoTime()-start;
        int[] ids=Arrays.copyOf(emitted,n);
        String generated=model.tokenizer().decode(ids,false);
        out.println("{\"id\":"+quote(id)+",\"arm\":"+quote(arm)+",\"generated\":"+quote(generated)+
            ",\"emitted_ids\":"+Arrays.toString(ids)+",\"stop\":"+quote(stop)+",\"position_count\":"+n+
            ",\"teacher_calls_selected\":"+teacherSelected+",\"elapsed_ns\":"+elapsed+
            ",\"work\":{\"student_prefill_tokens\":"+(student==null?0:student.length)+",\"source_prefill_tokens\":"+(teacher==null?0:teacher.length)+
            ",\"student_prefill_ns\":"+preS+",\"source_prefill_ns\":"+preT+",\"student_decode_calls\":"+callsS+
            ",\"source_decode_calls\":"+callsT+",\"student_decode_ns\":"+decS+",\"source_decode_ns\":"+decT+"}}");
        out.flush();positions.flush();
        if(out.checkError() || positions.checkError()) throw new IOException("ledger write failed");
    }
    public static void main(String[] args)throws Exception{
        if(args.length==1 && args[0].equals("test")){
            Distribution a=Distribution.from(new float[]{3,-1,0}),b=Distribution.from(new float[]{-1,2,3});
            double j=divergence(a,b);
            if(divergence(a,a)!=0||j<=0||j>=Math.log(2)||Math.abs(j-divergence(b,a))>1e-14) throw new AssertionError();
            if(Distribution.from(new float[]{3,3,3}).top!=0)throw new AssertionError();
            Distribution x=Distribution.from(new float[]{100,-100}),y=Distribution.from(new float[]{-100,100});
            if(Math.abs(divergence(x,y)-Math.log(2))>1e-10)throw new AssertionError();
            System.out.println("JSD, natural log, symmetry, saturated distributions and greedy tie checks passed");return;
        }
        Path dir=Path.of(args[2]);double threshold=Double.parseDouble(args[3]),rand=Double.parseDouble(args[4]);
        if(dir.getFileName().toString().startsWith("devswitch.attempt-")) capture=dir;
        long open=System.nanoTime();
        try(var model=LlamaModel.open(Path.of(args[0]),512,PRECISION);
            var out=new PrintWriter(Files.newBufferedWriter(dir.resolve("answers.jsonl"),StandardOpenOption.CREATE_NEW));
            var steps=new PrintWriter(Files.newBufferedWriter(dir.resolve("positions.jsonl"),StandardOpenOption.CREATE_NEW))){
            model.tokenizer();
            long ready=System.nanoTime()-open;
            if(model.vocabularySize()!=128256)throw new AssertionError();
            Files.writeString(dir.resolve("model.json"),"{\"vocabulary\":128256,\"open_and_tokenizer_ns\":"+ready+
                ",\"backend\":\"Metal M4 Max\",\"prefill\":\"PACKED\",\"max_new_tokens\":8,\"internal_capacity\":512}");
            int count=0;
            for(String line:Files.readAllLines(Path.of(args[1]))){
                String[] job=line.split("\t",-1);
                if(job.length!=4)throw new IllegalArgumentException();
                answer(model,out,steps,job,threshold,rand);
                if(++count%20==0)System.out.println("Completed "+count+" rollouts");
            }
        }
    }
}

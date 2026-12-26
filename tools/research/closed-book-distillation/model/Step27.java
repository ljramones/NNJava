import java.io.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.*;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

public final class Step27 {
    private static final int WIDTH=4096, VOCAB=128256, RANK=8;
    private static final long SEED=27001;
    private static final LlamaModel.PrefillPrecision PREC = LlamaModel.PrefillPrecision.PACKED;
    private static Path capture;

    private static Object field(Object owner,String name) throws ReflectiveOperationException {
        var f=owner.getClass().getDeclaredField(name);
        f.setAccessible(true);
        return f.get(owner);
    }
    /** The qualified model reuses its scratch. Capture before any other session runs. */
    static final class HiddenTap {
        final GpuBuffer norm;
        HiddenTap(LlamaModel model) throws ReflectiveOperationException {
            norm=(GpuBuffer)field(field(model,"graph"),"norm");
        }
        float[] read() {
            try(var encoder=norm.device().encoder();var row=norm.slice(0,2*WIDTH)) {
                var readback=encoder.download(row);
                try(var submission=norm.device().queue().submit(encoder)) {
                    if(!submission.await(Duration.ofSeconds(60))) throw new IllegalStateException("Hidden readback timeout");
                    submission.failure().ifPresent(e->{throw e;});
                    var in=ByteBuffer.wrap(readback.bytes()).order(ByteOrder.LITTLE_ENDIAN);
                    if(in.remaining()!=2*WIDTH)throw new IllegalStateException("Wrong hidden width");
                    float[] hidden=new float[WIDTH];
                    for(int i=0;i<hidden.length;i++) {
                        hidden[i]=Float.float16ToFloat(in.getShort());
                        if(!Float.isFinite(hidden[i]))throw new ArithmeticException("nonfinite hidden");
                    }
                    return hidden;
                }
            }
        }
    }

    record Dist(double[] p,int top,double logZ) {
        static Dist of(float[] x) {
            int top=0;
            for(int i=0;i<x.length;i++){
                if(!Float.isFinite(x[i]))throw new ArithmeticException("nonfinite logit");
                if(x[i]>x[top])top=i;
            }
            double[] p=new double[x.length]; double sum=0;
            for(int i=0;i<x.length;i++){p[i]=Math.exp((double)x[i]-x[top]);sum+=p[i];}
            for(int i=0;i<x.length;i++)p[i]/=sum;
            return new Dist(p,top,Math.log(sum)+x[top]);
        }
    }

    record Loss(double kl,double jsd) {
        static Loss from(Dist student,Dist teacher,float[] s,float[] t) {
            double kl=0,jsd=0,offset=student.logZ-teacher.logZ;
            for(int i=0;i<s.length;i++){
                double a=student.p[i],b=teacher.p[i],both=a+b;
                kl+=b*((double)t[i]-s[i]+offset);
                if(b>0)jsd+=b*Math.log(2*b/both);
                if(a>0)jsd+=a*Math.log(2*a/both);
            }
            jsd*=0.5;
            if(!Double.isFinite(jsd) || !Double.isFinite(kl) || jsd < -1e-10 || jsd>Math.log(2)+1e-10 || kl< -1e-10) throw new ArithmeticException("invalid distribution distance");
            return new Loss(Math.max(kl,0),Math.max(jsd,0));
        }
    }

    static String quote(String s) {
        var b=new StringBuilder("\"");
        for (char c:s.toCharArray()) {
            if(c=='"' || c=='\\')b.append('\\').append(c);
            else if(c<32)b.append(String.format(Locale.ROOT,"\\u%04x",(int)c));
            else b.append(c);
        }
        return b.append('"').toString();
    }
    static String hashFloats(float[] x) throws Exception {
        var b=ByteBuffer.allocate(4*x.length).order(ByteOrder.LITTLE_ENDIAN);
        b.asFloatBuffer().put(x);
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(b.array()));
    }
    static void writeRaw(Path path,float[] values) throws IOException {
        ByteBuffer buf=ByteBuffer.allocate(values.length*4).order(ByteOrder.LITTLE_ENDIAN);
        buf.asFloatBuffer().put(values);
        Files.write(path,buf.array(),StandardOpenOption.CREATE_NEW);
    }
    record Job(String id,String format,int[] student,int[] source) {}
    record Config(String mode,String arm,int epochs,int shortQuota,int longQuota,int cap,double tau,double lr) {}
    static boolean choose(String arm,int pos,double jsd,double tau) {
        return arm.equals("adaptive") && jsd>=tau || arm.equals("first") && pos==0;
    }
    static String asText(String base64){return new String(Base64.getDecoder().decode(base64),StandardCharsets.UTF_8);}
    static Job job(String line,LlamaTokenizer tok) {
        String[] t=line.split("\t",-1);
        if(t.length!=4)throw new IllegalArgumentException("Expected four TSV columns");
        int[] s=t[2].isEmpty()?null:tok.encode(asText(t[2]),false,true);
        int[] v=t[3].isEmpty()?null:tok.encode(asText(t[3]),false,true);
        return new Job(t[0],t[1],s,v);
    }
    static void runRow(LlamaModel model, HiddenTap tap, Adapter adapter, Config c, Job job,int epoch,
                       PrintWriter steps, PrintWriter ans) throws Exception {
        boolean train=c.mode.equals("train"),sourceOnly=c.mode.equals("source");
        final int limit=train ? (job.format.equals("short")?c.shortQuota:c.longQuota) : c.cap;
        long began=System.nanoTime(),studentNs=0,sourceNs=0,featureNs=0,optimizerNs=0;
        int sourceSelections=0, n=0, rollout=0, sourceDecode=0,studentDecode=0, preS=0,preT=0;
        double lossSum=0;
        var all=new ArrayList<Integer>();
        String finalStop="cap";
        var tok=model.tokenizer();
        int before=adapter==null?0:adapter.updates;
        while(n<limit){
            try(var student=sourceOnly?null:model.openSession(PREC);
                var teacher=sourceOnly||train?model.openSession(PREC):null){
                long clock=System.nanoTime();
                float[] s=student==null?null:student.prefill(job.student);
                if(student!=null){studentNs+=System.nanoTime()-clock;preS++;}
                float[] h=null;
                if(student!=null && adapter!=null){clock=System.nanoTime();h=tap.read();featureNs+=System.nanoTime()-clock;}
                clock=System.nanoTime();
                float[] t=teacher==null?null:teacher.prefill(job.source);
                if(teacher!=null){sourceNs+=System.nanoTime()-clock;preT++;}
                for(int pos=0;pos<c.cap && n<limit;pos++){
                    if(student!=null && student.position()!=job.student.length+pos || teacher!=null && teacher.position()!=job.source.length+pos)throw new AssertionError("prefix mismatch");
                    String baseHash=s==null?null:hashFloats(s);
                    String teacherHash=t==null?null:hashFloats(t);
                    float[] z=adapter==null || s==null?null:adapter.apply(s,h);
                    Dist ps=s==null?null:Dist.of(s),pt=t==null?null:Dist.of(t);
                    Loss loss=train?Loss.from(ps,pt,s,t):null;
                    if(capture!=null && train) {
                        writeRaw(capture.resolve("audit-hidden.f32"),h);
                        writeRaw(capture.resolve("audit-base.f32"),s);
                        writeRaw(capture.resolve("audit-source.f32"),t);
                        Files.writeString(capture.resolve("audit-row.txt"),job.id+"\n");
                        capture=null;
                    }
                    boolean fromTeacher=sourceOnly || train && choose(c.arm,pos,loss.jsd,c.tau);
                    int token=fromTeacher?pt.top:ps.top;
                    if(fromTeacher)sourceSelections++;
                    if(train) {
                        lossSum+=loss.kl;
                        adapter.accumulate(h,z,ps.p,pt.p);
                    }
                    boolean eog=tok.isEndOfGeneration(token);
                    steps.println("{\"id\":"+quote(job.id)+",\"arm\":"+quote(c.arm)+",\"epoch\":"+epoch+
                        ",\"update_before\":"+before+",\"rollout\":"+rollout+",\"pos\":"+pos+",\"loss_position\":"+n+
                        ",\"token\":"+token+",\"piece\":"+quote(tok.decode(new int[]{token},false))+
                        ",\"teacher\":"+fromTeacher+",\"student_top\":"+(ps==null?"null":ps.top)+",\"source_top\":"+(pt==null?"null":pt.top)+
                        ",\"jsd\":"+(loss==null?"null":loss.jsd)+",\"kl\":"+(loss==null?"null":loss.kl)+",\"eog\":"+eog+
                        ",\"base_logits_sha256\":"+(s==null?"null":quote(baseHash))+",\"source_logits_sha256\":"+(t==null?"null":quote(teacherHash))+
                        ",\"student_logits_sha256\":"+(ps==null?"null":quote(adapter==null?baseHash:hashFloats(s)))+"}");
                    all.add(token);n++;
                    if(eog || n==limit || pos+1==c.cap){
                        finalStop=eog?"eog":pos+1==c.cap?"cap":"quota";
                        break;
                    }
                    if(student!=null) {
                        clock=System.nanoTime();s=student.decode(token);studentNs+=System.nanoTime()-clock;studentDecode++;
                        if(adapter!=null){clock=System.nanoTime();h=tap.read();featureNs+=System.nanoTime()-clock;}
                    }
                    if(teacher!=null) {clock=System.nanoTime();t=teacher.decode(token);sourceNs+=System.nanoTime()-clock;sourceDecode++;}
                }
            }
            rollout++;
            if(!train) break;
        }
        if(train) {long clock=System.nanoTime();adapter.finish(n,c.lr);optimizerNs=System.nanoTime()-clock;}
        int[] ids=all.stream().mapToInt(x->x).toArray();
        ans.println("{\"id\":"+quote(job.id)+",\"arm\":"+quote(c.arm)+",\"epoch\":"+epoch+",\"format\":"+quote(job.format)+",\"generated\":"+quote(tok.decode(ids,false))+
            ",\"emitted_ids\":"+Arrays.toString(ids)+",\"stop\":"+quote(finalStop)+",\"positions\":"+n+",\"loss_positions\":"+(train?n:0)+
            ",\"update_before\":"+before+",\"update_after\":"+(adapter==null?0:adapter.updates)+",\"rollouts\":"+rollout+",\"teacher_selections\":"+sourceSelections+
            ",\"kl_sum\":"+lossSum+",\"student_prefills\":"+preS+",\"source_prefills\":"+preT+",\"student_prefill_tokens\":"+(studentLen(job)*preS)+
            ",\"source_prefill_tokens\":"+(sourceLen(job)*preT)+",\"student_decode_calls\":"+studentDecode+",\"source_decode_calls\":"+sourceDecode+
            ",\"student_model_ns\":"+studentNs+",\"source_model_ns\":"+sourceNs+",\"hidden_readback_ns\":"+featureNs+
            ",\"optimizer_ns\":"+optimizerNs+",\"elapsed_ns\":"+(System.nanoTime()-began)+"}");
        steps.flush();ans.flush();
        if(steps.checkError() || ans.checkError())throw new IOException("Output error");
    }
    static int studentLen(Job j){return j.student==null?0:j.student.length;}
    static int sourceLen(Job j){return j.source==null?0:j.source.length;}

    public static void main(String[] args) throws Exception {
        if(args.length==1 && args[0].equals("test")){selftest();return;}
        Path out=Path.of(args[2]);
        Config cfg=new Config(args[3],args[4],Integer.parseInt(args[5]),Integer.parseInt(args[6]),Integer.parseInt(args[7]),Integer.parseInt(args[8]),Double.parseDouble(args[9]),Double.parseDouble(args[10]));
        boolean train=cfg.mode.equals("train");
        if(cfg.cap<=0 || cfg.cap>64 || cfg.epochs<=0 || cfg.longQuota<=0 || cfg.shortQuota<=0 || (!train && cfg.epochs!=1))throw new IllegalArgumentException("Invalid quotas");
        if(train && !args[11].equals("-"))throw new IllegalArgumentException("Training requires fresh optimizer and weights");
        if(cfg.mode.equals("source") && !args[11].equals("-"))throw new IllegalArgumentException("Teacher must remain frozen");
        Adapter adapter=train?new Adapter(WIDTH,VOCAB,RANK,SEED):args[11].equals("-")?null:Adapter.load(Path.of(args[11]));
        boolean probe=Boolean.parseBoolean(args[12]);
        if (probe && !train)throw new IllegalArgumentException("Probe is a one-row training development control");
        if(probe)capture=out;
        long open=System.nanoTime();
        try(var model=LlamaModel.open(Path.of(args[0]),512,PREC);
            var output=new PrintWriter(Files.newBufferedWriter(out.resolve("answers.jsonl"),StandardOpenOption.CREATE_NEW));
            var steps=new PrintWriter(Files.newBufferedWriter(out.resolve("positions.jsonl"),StandardOpenOption.CREATE_NEW))){
            var tok=model.tokenizer();
            var tap=new HiddenTap(model);
            String initial=adapter==null?"null":quote(hashFloats(adapter.a))+","+quote("initial_b_sha256")+":"+quote(hashFloats(adapter.b));
            Files.writeString(out.resolve("model.json"),"{\"open_ns\":"+(System.nanoTime()-open)+",\"pid\":"+ProcessHandle.current().pid()+",\"width\":4096,\"vocab\":128256,\"rank\":8,\"seed\":27001,\"initial_a_sha256\":"+initial+"}");
            int count=0;var jobs=new ArrayList<Job>();
            for(String line:Files.readAllLines(Path.of(args[1]))) {
                Job j=job(line,tok);
                if(cfg.mode.equals("student") && j.source!=null || cfg.mode.equals("source") && j.student!=null || train && (j.student==null || j.source==null))throw new IllegalArgumentException("Incorrect input isolation");
                jobs.add(j);
            }
            for(int epoch=0;epoch<cfg.epochs;epoch++) {
                for(Job j:jobs){
                    runRow(model,tap,adapter,cfg,j,epoch,steps,output);
                    if(++count%16==0)System.out.println("Completed "+count+" exposures");
                }
            }
            if(train)adapter.save(out.resolve("adapter.bin"));
            if(probe) {
                if(jobs.size()!=1)throw new IllegalArgumentException("Only the designated repeated example may be probed");
                try(var a=new PrintWriter(Files.newBufferedWriter(out.resolve("inprocess-answers.jsonl")));
                    var p=new PrintWriter(Files.newBufferedWriter(out.resolve("inprocess-positions.jsonl")))){
                    Config cold=new Config("student","student",1,1,1,cfg.cap,cfg.tau,cfg.lr);
                    runRow(model,tap,adapter,cold,jobs.get(0),0,p,a);
                }
            }
        }
    }

    static void selftest() throws Exception {
        float[] s0={1,0,-2},t={0,1,-2},h={1,-1,.5f,2};
        var adapter=new Adapter(4,3,2,SEED);
        var zero=s0.clone();adapter.apply(zero,h);
        if(!Arrays.equals(zero,s0))throw new AssertionError("nonzero initialization");
        var ps=Dist.of(zero);var pt=Dist.of(t);
        if(Math.abs(Loss.from(ps,ps,zero,zero).jsd)>1e-12)throw new AssertionError("self divergence");
        for(int k=0;k<32;k++) {
            float[] s=s0.clone();float[] z=adapter.apply(s,h);
            adapter.accumulate(h,z,Dist.of(s).p,pt.p);adapter.finish(1,.03);
        }
        float[] learned=s0.clone();adapter.apply(learned,h);
        if(Dist.of(learned).top!=1 || Loss.from(Dist.of(learned),pt,learned,t).kl>=.01)throw new AssertionError("tiny fitting failure");
        Path path=Files.createTempFile("adapter-step27-test-",".bin");
        Files.delete(path);
        try{adapter.save(path);var again=Adapter.load(path);float[] verify=s0.clone();again.apply(verify,h);if(!Arrays.equals(learned,verify))throw new AssertionError("reload mismatch");}
        finally{Files.delete(path);}
        if(!choose("first",0,0,1) || choose("first",1,1,0) || !choose("adaptive",1,0.3,0.3) || choose("ordinary",0,1,0))throw new AssertionError();
        System.out.println("Full KL, selection semantics, zero initialization, adapter learning and bit-identical reload passed");
    }
}

import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.List;
import java.nio.charset.StandardCharsets;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

public final class Cold34 {
    static final int CAP = 32;
    static final int VOCAB = 128256;
    static final String ASSISTANT = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    static final String MISSING = "\nReference: (none provided)\nQuestion: ";
    static final LlamaModel.PrefillPrecision PREC = LlamaModel.PrefillPrecision.PACKED;
    record Head(String arm, String order, int step, String digest, Adapter adapter) {}
    record Job(String id, String side, String template, String text, String other) {}
    record Forward(float[] logits, String baseHash, String headHash) {}
    static String q(String text) { return Step28.quote(text); }
    static String decode(String encoded) {
        return new String(Base64.getDecoder().decode(encoded), StandardCharsets.UTF_8);
    }
    static void require(boolean ok, String message) { if (!ok) throw new IllegalStateException(message); }
    static void write(BufferedWriter out, String fields) throws Exception {
        out.write("{" + fields + "}"); out.newLine();
    }
    static Forward read(float[] raw, Step28.HiddenTap tap, Adapter head) throws Exception {
        require(raw.length == VOCAB,"bad vocabulary size");
        String baseHash = Step28.hashFloats(raw);
        if (head == null) return new Forward(raw,baseHash,baseHash);
        float[] logits = raw.clone();
        head.apply(logits,tap.read());
        return new Forward(logits,baseHash,Step28.hashFloats(logits));
    }
    static float[] combine(float[] target, float[] sibling) {
        float[] z = new float[VOCAB];
        for (int k=0; k<VOCAB; k++) z[k]=(float)(3.0*(double)target[k]-2.0*(double)sibling[k]);
        return z;
    }
    static int argmax(float[] values) {
        int best=0;
        for (int i=0;i<values.length;i++) {
            require(Float.isFinite(values[i]),"nonfinite vocabulary score");
            if (values[i]>values[best]) best=i;
        }
        return best;
    }
    static void generate(LlamaModel model, Step28.HiddenTap tap, Head head, String doc, Job job,
                         BufferedWriter answers, BufferedWriter positions) throws Exception {
        boolean source=head.arm.equals("source"), paired=head.arm.equals("teacher5");
        require(job.text.endsWith(ASSISTANT) && job.text.contains(MISSING)!=source, "source or opening in wrong arm");
        require(!paired || (job.other!=null && job.other.contains(MISSING) && job.other.endsWith(ASSISTANT)), "teacher comparison missing");
        var tokenizer=model.tokenizer();
        int[] ids=tokenizer.encode(job.text,false,true);
        int[] peer=paired ? tokenizer.encode(job.other,false,true) : new int[0];
        require(ids.length>0 && Math.max(ids.length,peer.length)+CAP<=512, "unexpected prompt length");
        String label="\"doc\":"+q(doc)+",\"id\":"+q(job.id)+",\"arm\":"+q(head.arm)+",\"order\":"+q(head.order)
            +",\"step\":"+head.step+",\"side\":"+q(job.side)+",\"template\":"+q(job.template)+",\"head_sha256\":"+q(head.digest);
        long start=System.nanoTime();
        int prefills=0, forwards=0, decodes=0, otherPrefills=0, otherDecodes=0;
        var chosen=new ArrayList<Integer>();
        var targetHistory=new ArrayList<Integer>();
        var peerHistory=new ArrayList<Integer>();
        boolean stop=false;
        try (var target=model.openSession(PREC); var other=paired ? model.openSession(PREC) : null) {
            for (int i=0;i<CAP;i++) {
                float[] raw;
                if(i==0) {raw=target.prefill(ids);prefills++;}
                else {
                    int previous=chosen.getLast(); raw=target.decode(previous);
                    targetHistory.add(previous); decodes++;
                }
                Forward primary=read(raw,tap,head.adapter);
                float[] z=primary.logits;
                String peerHash="";
                if(other!=null) {
                    float[] sibling;
                    if(i==0) {sibling=other.prefill(peer);otherPrefills++;}
                    else {
                        int previous=chosen.getLast(); sibling=other.decode(previous);
                        peerHistory.add(previous); otherDecodes++;
                    }
                    Forward rival=read(sibling,tap,head.adapter);
                    require(targetHistory.equals(peerHistory),"incomparable answer prefixes");
                    z=combine(z,rival.logits); peerHash=rival.headHash;
                }
                forwards++;
                int v=argmax(z); stop=tokenizer.isEndOfGeneration(v);
                write(positions,label+",\"pos\":"+i+",\"token\":"+v+",\"piece\":"+q(tokenizer.decode(new int[]{v},false))
                    +",\"target_prefix\":"+targetHistory+",\"other_prefix\":"+(paired?peerHistory:"null")
                    +",\"base_sha256\":"+q(primary.baseHash)+",\"adapted_sha256\":"+q(primary.headHash)
                    +",\"sibling_sha256\":"+(paired?q(peerHash):"null")+",\"final_sha256\":"+q(paired?Step28.hashFloats(z):primary.headHash));
                chosen.add(v);
                if(stop) break;
            }
        }
        int[] emitted=chosen.stream().mapToInt(Integer::intValue).toArray();
        write(answers,label+",\"generated\":"+q(tokenizer.decode(emitted,false))+",\"emitted_ids\":"+chosen
            +",\"stop\":"+q(stop?"eog":"cap")+",\"source_present\":"+source+",\"sessions\":"+(paired?2:1)
            +",\"prefills\":"+prefills+",\"decodes\":"+decodes+",\"other_prefills\":"+otherPrefills
            +",\"other_decodes\":"+otherDecodes+",\"target_forwards\":"+forwards+",\"other_forwards\":"+(otherPrefills+otherDecodes)
            +",\"prompt_ids\":"+Arrays.toString(ids)+",\"other_prompt_ids\":"+Arrays.toString(peer)
            +",\"elapsed_ns\":"+(System.nanoTime()-start));
        answers.flush();positions.flush();
    }
    public static void main(String[] args) throws Exception {
        require(args.length==6,"expected GGUF, doc, stage, head rows, job rows, out");
        String doc=args[1],stage=args[2];boolean teacher=stage.equals("teacher"),source=stage.equals("source");
        require(teacher||source||List.of("0","48","96").contains(stage),"invalid stage");
        var heads=new ArrayList<Head>();
        for(String line: Files.readAllLines(Path.of(args[3]))) {
            String[] f=line.split("\t",-1);
            require(f.length==5,"head schema");int step=Integer.parseInt(f[2]);
            Adapter a=source ? null : Adapter.load(Path.of(f[4]));
            if(!source)require(a.updates==step && a.width==4096 && a.rank==8 && a.vocab==VOCAB,"head incompatible");
            require(source?f[0].equals("source"):teacher?List.of("teacher1","teacher5").contains(f[0]):step==Integer.parseInt(stage),"wrong head for process");
            heads.add(new Head(f[0],f[1],step,f[3],a));
        }
        var jobs=new ArrayList<Job>();
        for(String l:Files.readAllLines(Path.of(args[4]))) {
            String[] f=l.split("\t",-1);
            require(f.length==(teacher?5:4),"unexpected column in inference input");
            jobs.add(new Job(f[0],f[1],f[2],decode(f[3]),teacher?decode(f[4]):null));
        }
        require(jobs.size()==(teacher||source?8:14),"incorrect input count");
        Path out=Path.of(args[5]);long begin=System.nanoTime();
        try(var model=LlamaModel.open(Path.of(args[0]),512,PREC);
            var answers=Files.newBufferedWriter(out.resolve("answers.jsonl"),StandardOpenOption.CREATE_NEW);
            var positions=Files.newBufferedWriter(out.resolve("positions.jsonl"),StandardOpenOption.CREATE_NEW)) {
            var tap=source?null:new Step28.HiddenTap(model);
            for(Head h:heads)for(Job j:jobs)generate(model,tap,h,doc,j,answers,positions);
        }
        Files.writeString(out.resolve("native.json"),"{\"pid\":"+ProcessHandle.current().pid()+",\"wall_s\":"+
            (System.nanoTime()-begin)*1e-9+",\"answers\":"+heads.size()*jobs.size()+",\"optimizer_steps\":0}\n",StandardOpenOption.CREATE_NEW);
    }
}

import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.LinkedHashMap;
import java.util.Map;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/** Greedy generation and separately labeled diagnostics on serialized Step 31 adapters. */
public final class Evaluate31 {
    private static final LlamaModel.PrefillPrecision PREC = LlamaModel.PrefillPrecision.PACKED;
    private static final int CAP = 32;
    private static final String NO_SOURCE = "\nReference: (none provided)\nQuestion: ";
    private static final StandardOpenOption NEW = StandardOpenOption.CREATE_NEW;
    record Head(String arm, String order, int step, Adapter adapter) {
        String label() {
            return "\"arm\":" + q(arm) + ",\"order\":" + q(order) + ",\"step\":" + step;
        }
    }
    record Feature(float[] base, float[] hidden) {}
    static final class Work {
        long prefills, promptTokens, decodes, emitted, readbacks, headCalls, scored;
        String json() {
            return "{\"sessions\":" + prefills + ",\"prefills\":" + prefills
                + ",\"prompt_tokens\":" + promptTokens + ",\"decodes\":" + decodes
                + ",\"emitted_tokens\":" + emitted + ",\"hidden_downloads\":" + readbacks
                + ",\"adapted_heads\":" + headCalls + ",\"scored_candidate_tokens\":" + scored + "}";
        }
    }
    static String q(String s) { return Step28.quote(s); }
    static String text(String b64) { return Step28.asText(b64); }
    static void put(BufferedWriter w,String row) throws Exception {w.write(row); w.newLine();}
    static void require(boolean condition,String message) {if(!condition)throw new IllegalStateException(message);}
    static int[] tokenizeIDs(String s) {
        if(s.isEmpty()) return new int[0];
        return Arrays.stream(s.split(",")).mapToInt(Integer::parseInt).toArray();
    }
    static int[] append(int[] a,int[] b) {
        int[] ab=Arrays.copyOf(a,a.length+b.length);
        System.arraycopy(b,0,ab,a.length,b.length);
        return ab;
    }
    static void generate(LlamaModel model,Step28.HiddenTap tap,Head head,String id,String prompt,Work work,
                         BufferedWriter answers,BufferedWriter positions) throws Exception {
        boolean teacher=head.arm().equals("teacher");
        require(teacher!=prompt.contains(NO_SOURCE),"Model-visible reference mismatch "+id);
        var tok=model.tokenizer(); int[] input=tok.encode(prompt,false,true);
        require(input.length+CAP<=512,"Context overflow");
        long begin=System.nanoTime(); List<Integer> emitted=new ArrayList<>(); boolean eog=false;
        String label="\"id\":"+q(id)+","+head.label();
        try(var s=model.openSession(PREC)) {
            float[] logits=s.prefill(input); work.prefills++; work.promptTokens+=input.length;
            for(int i=0;i<CAP;i++) {
                String base=Step28.hashFloats(logits), adapted=base;
                if(!teacher){
                    float[] h=tap.read(); work.readbacks++;
                    head.adapter().apply(logits,h); work.headCalls++;
                    adapted=Step28.hashFloats(logits);
                }
                int token=Step28.Dist.of(logits).top();
                eog=tok.isEndOfGeneration(token); emitted.add(token); work.emitted++;
                put(positions,"{"+label+",\"pos\":"+i+",\"token\":"+token+",\"eog\":"+eog+
                    ",\"base_sha256\":"+q(base)+",\"student_sha256\":"+q(adapted)+"}");
                if(eog || i+1==CAP) break;
                logits=s.decode(token); work.decodes++;
            }
        }
        int[] ids=emitted.stream().mapToInt(Integer::intValue).toArray();
        put(answers,"{"+label+",\"generated\":"+q(tok.decode(ids,false))+",\"emitted_ids\":"+
            Arrays.toString(ids)+",\"stop\":"+q(eog?"eog":"cap")+",\"prompt_tokens\":"+input.length+
            ",\"elapsed_ns\":"+(System.nanoTime()-begin)+"}");
        answers.flush(); positions.flush();
    }
    // Capture on each continuation's own causal branch once; each serialized head is then scored
    // independently at the same frozen state. Reopen at the raw question and advance the forced
    // answer token by token to match the ordinary decode execution schedule.
    static List<Feature> capture(LlamaModel model,Step28.HiddenTap tap,int[] input,int[] prefix,int[] suffix,Work work) throws Exception {
        require(input.length+prefix.length+suffix.length<=512 && suffix.length>0,"Invalid forced continuation");
        var seq=new ArrayList<Feature>();
        try(var s=model.openSession(PREC)){
            float[] logits=s.prefill(input); work.prefills++; work.promptTokens+=input.length;
            for(int v:prefix){logits=s.decode(v);work.decodes++;}
            for(int i=0;i<suffix.length;i++){
                seq.add(new Feature(logits.clone(),tap.read()));work.readbacks++;
                if(i+1<suffix.length){logits=s.decode(suffix[i]);work.decodes++;}
            }
        }
        return seq;
    }
    static double[] scores(List<Feature> states,Head head,int[] wanted,Work work) {
        double[] values=new double[wanted.length];
        for(int i=0;i<wanted.length;i++){
            Feature state=states.get(i);
            float[] logits=state.base().clone();
            head.adapter().apply(logits,state.hidden());work.headCalls++;work.scored++;
            values[i]=logits[wanted[i]]-Step28.Dist.of(logits).logZ();
            require(Double.isFinite(values[i]) && values[i]<=1e-8,"Invalid log probability");
        }
        return values;
    }
    static void margins(LlamaModel model,Step28.HiddenTap tap,List<Head> learners,String[] f,Work work,
                        BufferedWriter out,BufferedWriter tokens) throws Exception{
        String id=f[0],prompt=text(f[1]),opening=text(f[2]),good=text(f[3]),other=text(f[4]);
        require(prompt.contains(NO_SOURCE),"Source in forced probe");
        int[] pre=tokenizeIDs(f[5]),correct=tokenizeIDs(f[6]),alternative=tokenizeIDs(f[7]);
        LlamaTokenizer tok=model.tokenizer();
        int[] input=tok.encode(prompt,false,true);
        for (boolean g:new boolean[]{true,false}){
            int[] suffix=g?correct:alternative;
            String full=prompt+opening+" "+(g?good:other)+".";
            require(Arrays.equals(tok.encode(full,false,true),append(input,append(pre,suffix))),
                    "Continuation boundary changed in full prompt: "+id+" "+full);
        }
        var gc=capture(model,tap,input,pre,correct,work); var ac=capture(model,tap,input,pre,alternative,work);
        require(Arrays.equals(gc.get(0).base(),ac.get(0).base()) && Arrays.equals(gc.get(0).hidden(),ac.get(0).hidden()),"Non-reproducible fork start "+id);
        put(tokens,"{\"id\":"+q(id)+",\"opening\":"+q(opening)+",\"correct_object\":"+q(good)+",\"alternative_object\":"+q(other)
            +",\"prefix_ids\":"+Arrays.toString(pre)+",\"correct_ids\":"+Arrays.toString(correct)+",\"alternative_ids\":"+Arrays.toString(alternative)
            +",\"first_base_sha256\":"+q(Step28.hashFloats(gc.get(0).base()))+",\"first_hidden_sha256\":"+q(Step28.hashFloats(gc.get(0).hidden()))+"}");
        for(Head h:learners){
            double[] c=scores(gc,h,correct,work),a=scores(ac,h,alternative,work);
            double sumc=Arrays.stream(c).sum(),suma=Arrays.stream(a).sum();
            put(out,"{\"id\":"+q(id)+","+h.label()+",\"full_correct\":"+sumc+",\"full_alternative\":"+suma+",\"margin\":"+(sumc-suma)
                +",\"first_correct\":"+c[0]+",\"first_alternative\":"+a[0]+",\"first_margin\":"+(c[0]-a[0])
                +",\"correct_token_logp\":"+Arrays.toString(c)+",\"alternative_token_logp\":"+Arrays.toString(a)+"}");
        }
        out.flush();tokens.flush();
    }
    public static void main(String[] args) throws Exception{
        require(args.length==5,"GGUF, head list, free jobs, forced jobs, output");
        Path dir=Path.of(args[4]);Map<String,Head> heads=new LinkedHashMap<>();
        for(String line:Files.readAllLines(Path.of(args[1]))){
            var f=line.split("\t",-1);
            Adapter a=Adapter.load(Path.of(f[3]));int step=Integer.parseInt(f[2]);
            require(a.width==4096 && a.vocab==128256 && a.rank==8 && a.updates==step,"Wrong checkpoint");
            require(heads.put(f[0]+"/"+f[1]+"/"+step,new Head(f[0],f[1],step,a))==null,"Duplicate head");
        }
        Work closed=new Work(),teacher=new Work(),forced=new Work();long begin=System.nanoTime();
        try(var model=LlamaModel.open(Path.of(args[0]),512,PREC);
            var ans=Files.newBufferedWriter(dir.resolve("answers.jsonl"),NEW);
            var pos=Files.newBufferedWriter(dir.resolve("positions.jsonl"),NEW);
            var measured=Files.newBufferedWriter(dir.resolve("margins.jsonl"),NEW);
            var checked=Files.newBufferedWriter(dir.resolve("tokenization.jsonl"),NEW)){
            Files.writeString(dir.resolve("process.json"),"{\"pid\":"+ProcessHandle.current().pid()+",\"load_ns\":"+(System.nanoTime()-begin)+"}\n",NEW);
            var tap=new Step28.HiddenTap(model);
            var sourceHead=new Head("teacher","common",0,null);
            for(String line:Files.readAllLines(Path.of(args[2]))){
                var f=line.split("\t",-1);
                Head h=f[1].equals("teacher")?sourceHead:heads.get(f[1]);
                require(h!=null,"Unknown head");
                generate(model,tap,h,f[0],text(f[2]),h==sourceHead?teacher:closed,ans,pos);
            }
            for(String line:Files.readAllLines(Path.of(args[3]))){
                var f=line.split("\t",-1);require(f.length==8,"Invalid margin job");
                margins(model,tap,List.copyOf(heads.values()),f,forced,measured,checked);
            }
        }
        Files.writeString(dir.resolve("work.json"),"{\"optimizer_steps\":0,\"closed_book\":"+closed.json()+",\"source_teacher\":"+teacher.json()+",\"forced\":"+forced.json()+"}\n",NEW);
    }
}

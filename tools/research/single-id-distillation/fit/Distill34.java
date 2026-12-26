import java.io.PrintWriter;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/** Source-conditioned training data, one frozen preference teacher, and two fresh soft-target learners. */
public class Distill34 {
    static final int STEPS = 96, STUDENT_SEED = 34001;
    static final double LR = 0.02;
    static void need(boolean value, String text) { if (!value) throw new IllegalStateException(text); }
    static String q(String value) { return Step28.quote(value); }
    static long now() { return System.nanoTime(); }
    static void print(Path p, String text) throws Exception { Files.writeString(p,text+"\n"); }
    static String hash(double[] probability) throws Exception {
        ByteBuffer b=ByteBuffer.allocate(probability.length*8).order(ByteOrder.LITTLE_ENDIAN);
        for (double d:probability)b.putDouble(d);
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(b.array()));
    }
    static List<Fit31.Fact> facts(Path path) throws Exception {
        List<Fit31.Fact> records=new ArrayList<>();
        for (String line:Files.readAllLines(path)) {
            String[] f=line.split("\t",-1);
            records.add(new Fit31.Fact(f[0],f[1],Step28.asText(f[2]),Step28.asText(f[3]),Step28.asText(f[4]),Step28.asText(f[5]),Step28.asText(f[6])));
        }
        need(records.size()==2 && records.get(0).side().equals("a") && records.get(1).side().equals("b"),"A/B inputs");
        need(records.get(0).object().equals(records.get(1).foil()) && records.get(0).worker().equals(records.get(1).worker()),"Counterfactual assignments");
        return records;
    }
    static void source(LlamaModel model,List<Fit31.Fact> facts,Path out) throws Exception {
        try(var f=Group29.writer(out.resolve("source-answers.jsonl"))){
            for (var fact:facts) {
                var tok=model.tokenizer();var ids=new ArrayList<Integer>();long start=now();boolean eog=false;
                int[] prompt=tok.encode(fact.source(),false,true);
                try(var s=model.openSession(Group29.PREC)){
                    var logits=s.prefill(prompt);
                    for(int pos=0;pos<128;pos++){
                        int t=Step28.Dist.of(logits).top();ids.add(t);eog=tok.isEndOfGeneration(t);
                        if(eog || pos==127)break;
                        logits=s.decode(t);
                    }
                }
                Group29.emit(f,"{\"side\":"+q(fact.side())+",\"id\":"+q(fact.id())+",\"generated\":"+q(Group29.decode(tok,ids))+
                    ",\"emitted_ids\":"+ids+",\"stop\":"+q(eog?"eog":"cap")+",\"source_prompt_tokens\":"+prompt.length+",\"native_forwards\":"+ids.size()+",\"elapsed_ns\":"+(now()-start)+"}");
            }
        }
    }
    record Base(float[] hidden,float[] logits){}
    record PrefixKey(int side,List<Integer> prefix){}
    static class ClosedCache {
        final Map<PrefixKey,Base> cache=new HashMap<>();
        final Group29.FeatureStore store;
        int extraPrefills,extraDecodes,readbacks,sourceCapturedHits,cacheHits;
        ClosedCache(Group29.FeatureStore s){store=s;}
        Base get(int side,List<Integer> prefix)throws Exception{
            PrefixKey key=new PrefixKey(side,List.copyOf(prefix));
            if(cache.containsKey(key)){cacheHits++;return cache.get(key);}
            var found=store.byPrefix[side].get(prefix);
            if(found!=null){sourceCapturedHits++;var b=new Base(found.hidden(),found.base());cache.put(key,b);return b;}
            try(var s=store.model.openSession(Group29.PREC)){
                var x=s.prefill(store.jobs.get(side).student());extraPrefills++;
                for(int t:prefix){x=s.decode(t);extraDecodes++;}
                var b=new Base(store.tap.read(),x);readbacks++;cache.put(key,b);return b;
            }
        }
    }
    record Soft(double[] mean,double entropyTerm,Step28.Dist distribution){}
    static Soft soft(float[] source,Step28.Dist s,float[] logits){
        var d=Step28.Dist.of(logits);double[] mean=new double[logits.length];
        double entropy=0,sum=0;
        for(int j=0;j<mean.length;j++){
            mean[j]=.5*s.p()[j]+.5*d.p()[j];sum+=mean[j];
            entropy+=.5*s.p()[j]*(source[j]-s.logZ())+.5*d.p()[j]*(logits[j]-d.logZ());
        }
        need(Math.abs(sum-1)<1e-9,"Probability mass");
        return new Soft(mean,entropy,d);
    }
    record Item(Group29.State own,Soft ordinary,Soft fivefold,float[] ownTeacher,float[] siblingTeacher){}
    static int rank(float[] logits,int token){
        int rank=1;
        for(int i=0;i<logits.length;i++)if(logits[i]>logits[token] || (logits[i]==logits[token]&&i<token))rank++;
        return rank;
    }
    static List<List<Item>> targets(Adapter teacher,Group29.FeatureStore store,ClosedCache cache,PrintWriter ledger)throws Exception{
        List<List<Item>> items=new ArrayList<>();
        for(int side=0;side<2;side++){
            var prefix=new ArrayList<Integer>();List<Item> group=new ArrayList<>();
            for(var state:store.trajectory[side]){
                var foreign=cache.get(1-side,prefix);var own=cache.get(side,prefix);
                need(state==store.byPrefix[side].get(prefix) && own.logits()==state.base(),"Expected source trajectory state");
                float[] a=own.logits().clone(),b=foreign.logits().clone();teacher.apply(a,own.hidden());teacher.apply(b,foreign.hidden());
                float[] five=new float[a.length];
                for(int j=0;j<a.length;j++)five[j]=(float)(3.0*(double)a[j]-2.0*(double)b[j]);
                Soft ordinary=soft(state.teacher(),state.td(),a), candidate=soft(state.teacher(),state.td(),five);
                group.add(new Item(state,ordinary,candidate,a,b));
                int gold=state.td().top();double tv=0;
                for(int v=0;v<a.length;v++)tv+=.5*Math.abs(ordinary.mean()[v]-candidate.mean()[v]);
                Group29.emit(ledger,"{\"side\":"+side+",\"position\":"+(group.size()-1)+",\"prefix\":"+prefix+",\"token\":"+state.td().top()+",\"state\":"+state.index()+
                    ",\"own_closed_prompt_sha256\":"+q(Step28.hashFloats(state.base()))+",\"sibling_closed_prompt_sha256\":"+q(Step28.hashFloats(foreign.logits()))+
                    ",\"source_gold_p\":"+state.td().p()[gold]+",\"source_gold_rank\":1,\"source_top\":"+gold+
                    ",\"ordinary_gold_p\":"+ordinary.distribution().p()[gold]+",\"ordinary_gold_rank\":"+rank(a,gold)+",\"ordinary_top\":"+ordinary.distribution().top()+
                    ",\"fivefold_gold_p\":"+candidate.distribution().p()[gold]+",\"fivefold_gold_rank\":"+rank(five,gold)+",\"fivefold_top\":"+candidate.distribution().top()+
                    ",\"ordinary_mixture_gold_p\":"+ordinary.mean()[gold]+",\"fivefold_mixture_gold_p\":"+candidate.mean()[gold]+",\"mixture_total_variation\":"+tv+
                    ",\"source_logits_sha256\":"+q(Step28.hashFloats(state.teacher()))+",\"own_teacher_logits_sha256\":"+q(Step28.hashFloats(a))+
                    ",\"sibling_teacher_logits_sha256\":"+q(Step28.hashFloats(b))+",\"gain5_logits_sha256\":"+q(Step28.hashFloats(five))+
                    ",\"ordinary_mixture_sha256\":"+q(hash(ordinary.mean()))+",\"fivefold_mixture_sha256\":"+q(hash(candidate.mean()))+"}");
                prefix.add(state.td().top());
            }
            items.add(group);
        }
        return items;
    }
    static class Student {
        final boolean five; final int first;
        final String name; final Path dir;
        final Adapter head=new Adapter(4096,128256,8,STUDENT_SEED);
        long ns,positions;
        Student(boolean five,int first,Path folder)throws Exception{
            this.five=five;this.first=first;name=(five?"fivefold":"ordinary")+"-"+(first==0?"AB":"BA");
            dir=Files.createDirectory(folder.resolve(name));head.save(dir.resolve("start.bin"));
        }
        void step(int step,List<List<Item>> groups,PrintWriter journal)throws Exception{
            int side=first^(step%2);long t=now();double loss=0;
            var samples=groups.get(side);
            for(Item sample:samples){
                var soft=five?sample.fivefold():sample.ordinary();
                var state=sample.own();
                float[] logits=state.base().clone();float[] z=head.apply(logits,state.hidden());
                var student=Step28.Dist.of(logits);
                double meanLogit=0;for(int v=0;v<logits.length;v++)meanLogit+=soft.mean()[v]*logits[v];
                double kl=student.logZ()-meanLogit+soft.entropyTerm();
                need(kl>=-1e-7 && Double.isFinite(kl),"Invalid mixture KL");
                loss+=kl;
                head.accumulate(state.hidden(),z,student.p(),soft.mean());
            }
            head.finish(samples.size(),LR);
            long elapsed=now()-t;ns+=elapsed;positions+=samples.size();
            if(step+1==48 || step+1==96)head.save(dir.resolve(step+1==48?"midpoint.bin":"adapter.bin"));
            Group29.emit(journal,"{\"arm\":"+q(name)+",\"update\":"+(step+1)+",\"side\":"+side+",\"positions\":"+samples.size()+
                ",\"objective\":"+(loss/samples.size())+",\"elapsed_ns\":"+elapsed+"}");
        }
    }
    static void fit(LlamaModel model,List<Fit31.Fact> facts,Path out)throws Exception{
        var tok=model.tokenizer();var jobs=facts.stream().map(f->new Step28.Job(f.id(),"two",tok.encode(f.prompt(),false,true),tok.encode(f.source(),false,true),0)).toList();
        long captureStart=now();var work=new Group29.Work();
        try(var states=Group29.writer(out.resolve("states.jsonl"));var pathslog=Group29.writer(out.resolve("paths.jsonl"));
            var teacherSteps=Group29.writer(out.resolve("teacher-steps.jsonl"));var studentSteps=Group29.writer(out.resolve("student-steps.jsonl"));
            var cases=Group29.writer(out.resolve("targets.jsonl"))){
            var store=new Group29.FeatureStore(model,jobs,work,states);
            List<String> tokens=Files.readAllLines(out.resolve("approved-source-ids.txt"));
            for(int side=0;side<2;side++){
                store.captureTeacher(side);
                List<Integer> received=store.trajectory[side].stream().map(s->s.td().top()).toList();
                String expected=String.join(",",received.stream().map(String::valueOf).toList());
                need(tokens.get(side).equals(expected),"Source preflight did not reproduce");
            }
            String[] pre={Fit31.prefix(tok,store,0,facts.get(0)),Fit31.prefix(tok,store,1,facts.get(1))};
            var paths=new Fit31.Paths[2];
            for(int s=0;s<2;s++){
                String str=pre[s]!=null?pre[s]:pre[1-s]!=null?pre[1-s]:facts.get(s).worker()+" takes the";
                paths[s]=Fit31.capture(tok,store,s,facts.get(s),str,pre[s]!=null,pathslog);
            }
            long captureNs=now()-captureStart;long teacherStart=now();
            var teacher=new Fit31.Arm("preference",1,out);
            for(int i=0;i<STEPS;i++)teacher.step(i,paths,teacherSteps);
            for(int i=8;i<96;i+=8)if(i!=48)Files.delete(teacher.snap(i)); // private temporary snapshots created by the pinned Fit31 recipe
            var frozen=Adapter.load(teacher.snap(96));long teacherNs=now()-teacherStart;
            long targetStart=now();var cache=new ClosedCache(store);
            var items=targets(frozen,store,cache,cases);long targetNs=now()-targetStart;
            long studentStart=now();var arms=new ArrayList<Student>();
            for(int s=0;s<2;s++)for(boolean five:List.of(false,true))arms.add(new Student(five,s,out));
            for(int i=0;i<STEPS;i++)for(int off=0;off<4;off++)arms.get((i+off)%4).step(i,items,studentSteps);
            long studentNs=now()-studentStart;
            String students=String.join(",",arms.stream().map(a->q(a.name)+":{\"positions\":"+a.positions+",\"backwards\":"+a.positions+",\"steps\":"+a.head.updates+",\"compute_ns\":"+a.ns+"}").toList());
            print(out.resolve("work.json"),"{\"teacher_capture_ns\":"+captureNs+",\"teacher_native_work\":"+work.json()+",\"teacher_fit_ns\":"+teacherNs+
                ",\"teacher_steps\":"+frozen.updates+",\"teacher_backward_positions\":"+teacher.bw+",\"teacher_head_positions\":"+teacher.heads+
                ",\"target_cache_ns\":"+targetNs+",\"target_positions\":"+(items.get(0).size()+items.get(1).size())+
                ",\"cached_teacher_head_evaluations\":"+(2*(items.get(0).size()+items.get(1).size()))+",\"extra_target_native_prefills\":"+cache.extraPrefills+
                ",\"extra_target_native_decodes\":"+cache.extraDecodes+",\"extra_target_hidden_reads\":"+cache.readbacks+
                ",\"native_states_reused_for_targets\":"+cache.sourceCapturedHits+",\"target_native_cache_hits\":"+cache.cacheHits+
                ",\"student_fit_ns\":"+studentNs+",\"students\":{"+students+"}}");
        }
    }
    public static void main(String[] args)throws Exception{
        var out=Path.of(args[3]);var facts=facts(Path.of(args[2]));
        try(var model=LlamaModel.open(Path.of(args[1]),512,Group29.PREC)){
            if(args[0].equals("source"))source(model,facts,out);
            else if(args[0].equals("fit"))fit(model,facts,out);
            else throw new IllegalArgumentException("Unknown operation");
        }
    }
}

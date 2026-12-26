import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.regex.*;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/** A complete-sequence sibling preference on the qualified rank-eight output head. */
public final class Fit31 {
    static final int STEPS=96;
    static final double LR=.02, SHARED=.5, FACTUAL=.5, REPLACE=.5;
    static final String[] LEARNERS={"kl","preference"};
    record Fact(String id,String side,String prompt,String source,String worker,String object,String foil) {}
    record Node(Group29.State state,int good,int bad) {}
    record Paths(List<Group29.State> support,List<Node> factual,int goodFirst,int badFirst,
                 String prefix,List<Integer> prefixIds,List<Integer> goodIds,List<Integer> badIds) {}
    record Forward(float[] logits,float[] projection,Step28.Dist d,double kl) {}
    record Metrics(double good,double bad,double firstGood,double firstBad,double sharedKL,double factualKL,int support,int factual) {
        double margin(){return good-bad;}
        String json(){return "{\"correct_logp\":"+good+",\"alternative_logp\":"+bad+",\"margin\":"+margin()+
                ",\"correct_first_logp\":"+firstGood+",\"alternative_first_logp\":"+firstBad+
                ",\"first_margin\":"+(firstGood-firstBad)+",\"shared_kl\":"+sharedKL+",\"branch_kl\":"+factualKL+
                ",\"shared_positions\":"+support+",\"factual_unique_prefixes\":"+factual+"}";}
    }
    static String q(String s){return Step28.quote(s);}
    static void require(boolean condition,String message){if(!condition)throw new IllegalArgumentException(message);}
    static List<Integer> ints(int[] a){return Arrays.stream(a).boxed().toList();}
    static List<Integer> concat(List<Integer> a,List<Integer> b){var c=new ArrayList<>(a);c.addAll(b);return c;}
    static List<Integer> continuation(LlamaTokenizer tok,String prompt,String answer) {
        List<Integer> p=ints(tok.encode(prompt,false,true)), all=ints(tok.encode(prompt+answer,false,true));
        require(all.size()>=p.size() && all.subList(0,p.size()).equals(p),"Prompt boundary changed");
        return all.subList(p.size(),all.size());
    }
    static Forward forward(Adapter a,Group29.State s) {
        float[] x=s.base().clone();float[] z=a.apply(x,s.hidden());var d=Step28.Dist.of(x);
        double kl=0,offset=d.logZ()-s.td().logZ();
        for(int i=0;i<x.length;i++)kl+=s.td().p()[i]*((double)s.teacher()[i]-x[i]+offset);
        require(Double.isFinite(kl)&&kl> -1e-7,"Invalid KL");
        return new Forward(x,z,d,kl);
    }
    static double lp(Forward f,int token){return f.logits[token]-f.d.logZ();}
    static String prefix(LlamaTokenizer tok,Group29.FeatureStore store,int side,Fact f) {
        var ids=store.trajectory[side].stream().map(v->v.td().top()).takeWhile(t->!tok.isEndOfGeneration(t)).toList();
        String text=Group29.decode(tok,ids);
        var mt=Pattern.compile("(?i)(?<![a-z])"+Pattern.quote(f.object)+"(?![a-z])").matcher(text);
        if(mt.find()) {
            String prefix=text.substring(0,mt.start()).stripTrailing();
            if(!prefix.isBlank() && prefix.toLowerCase(Locale.ROOT).contains(f.worker.toLowerCase(Locale.ROOT)))
                return prefix;
        }
        return null;
    }
    static Paths capture(LlamaTokenizer tok,Group29.FeatureStore store,int side,Fact f,String pre,boolean natural,PrintWriter ledger) throws Exception {
        var preIds=continuation(tok,f.prompt,pre);
        require(continuation(tok,f.source,pre).equals(preIds),"Different source prefix tokenization");
        var goodPath=continuation(tok,f.prompt,pre+" "+f.object+".");
        var badPath=continuation(tok,f.prompt,pre+" "+f.foil+".");
        require(continuation(tok,f.source,pre+" "+f.object+".").equals(goodPath)&&continuation(tok,f.source,pre+" "+f.foil+".").equals(badPath),"Different source continuation tokenization");
        require(goodPath.size()>preIds.size()&&badPath.size()>preIds.size()&&goodPath.subList(0,preIds.size()).equals(preIds)&&badPath.subList(0,preIds.size()).equals(preIds),"Re-encoded object crosses prefix");
        var g=goodPath.subList(preIds.size(),goodPath.size());var b=badPath.subList(preIds.size(),badPath.size());
        require(!g.equals(b)&&!g.isEmpty()&&!b.isEmpty(),"Identical or empty choices");
        if(natural){
            var naturalIds=store.trajectory[side].stream().map(v->v.td().top()).toList();
            require(naturalIds.size()>=preIds.size()&&naturalIds.subList(0,preIds.size()).equals(preIds),"Source model opening differs from encoded natural prefix");
        }
        List<Group29.State> support=new ArrayList<>();
        for(int i=0;i<preIds.size();i++)support.add(store.onPolicy(side,preIds.subList(0,i)));
        support.add(store.onPolicy(side,goodPath));
        require(support.size()>=2,"Shared positions too short");
        var first=new LinkedHashMap<List<Integer>,int[]>();
        for(int branch=0;branch<2;branch++){
            var path=branch==0?goodPath:badPath;
            for(int i=preIds.size();i<path.size();i++){
                var key=List.copyOf(path.subList(0,i));
                first.computeIfAbsent(key,k->new int[]{-1,-1})[branch]=path.get(i);
            }
        }
        List<Node> nodes=new ArrayList<>();
        for(var e:first.entrySet())nodes.add(new Node(store.onPolicy(side,e.getKey()),e.getValue()[0],e.getValue()[1]));
        var nativeIds=store.trajectory[side].stream().map(v->v.td().top()).takeWhile(t->!tok.isEndOfGeneration(t)).toList();
        Group29.emit(ledger,"{\"side\":"+q(f.side)+",\"id\":"+q(f.id)+",\"prefix\":"+q(pre)+",\"natural\":"+natural+
                ",\"correct\":"+q(f.object)+",\"alternative\":"+q(f.foil)+",\"correct_ids\":"+g+",\"alternative_ids\":"+b+
                ",\"prefix_ids\":"+preIds+",\"closing\":\".\",\"teacher_generation\":"+q(Group29.decode(tok,nativeIds))+
                ",\"shared_state_ids\":"+support.stream().map(Group29.State::index).toList()+
                ",\"branch_nodes\":["+String.join(",",nodes.stream().map(n->"{\"state\":"+n.state.index()+",\"correct_token\":"+n.good+",\"alternative_token\":"+n.bad+"}").toList())+"]}");
        return new Paths(support,nodes,g.getFirst(),b.getFirst(),pre,preIds,g,b);
    }
    static double softplus(double x){return Math.max(x,0)+Math.log1p(Math.exp(-Math.abs(x)));}
    static double sigmoidNeg(double margin){double e=Math.exp(-Math.abs(margin));return margin>=0?e/(1+e):1/(1+e);}
    /** Accumulate dL/dlogit. A positive CE coefficient favors target, negative repels. */
    static void back(Adapter a,Group29.State s,Forward f,double kw,double cw,double bw,int good,int bad,double[] zero) {
        double[] grad=new double[a.vocab];double pw=kw+cw+bw;
        for(int i=0;i<grad.length;i++)grad[i]=pw*f.d.p()[i]-kw*s.td().p()[i];
        if(good>=0)grad[good]-=cw;
        if(bad>=0)grad[bad]-=bw;
        a.accumulate(s.hidden(),f.projection,grad,zero);
    }
    /** Indices of the shared worker/connector/stop terms alternate per side and order. */
    static List<Group29.State> support(Paths p,int side,int step,int first){
        List<Group29.State> chosen=new ArrayList<>();
        for(int i=0;i<p.support.size();i++)
            if((i&1)==((step&1)^side^first))chosen.add(p.support.get(i));
        require(!chosen.isEmpty(),"Empty support");return chosen;
    }
    static Metrics evaluate(Adapter a,Paths path,int side,List<Group29.State> shared,boolean pref,boolean backward,double[] zero) {
        List<Forward> fs=new ArrayList<>();
        double plus=0,minus=0,sk=0,fk=0;
        for(Node n:path.factual){
            var f=forward(a,n.state);fs.add(f);fk+=f.kl;
            if(n.good>=0)plus+=lp(f,n.good);
            if(n.bad>=0)minus+=lp(f,n.bad);
        }
        double wPref=(pref?FACTUAL*REPLACE:0)*.5*sigmoidNeg(plus-minus);
        double wFK=FACTUAL*(pref?1-REPLACE:1)*.5/fs.size();
        for(int i=0;i<fs.size()&&backward;i++){
            Node n=path.factual.get(i);
            back(a,n.state,fs.get(i),wFK,n.good>=0?wPref:0,n.bad>=0?-wPref:0,n.good,n.bad,zero);
        }
        for(var s:shared){
            var f=forward(a,s);sk+=f.kl;
            if(backward)back(a,s,f,SHARED*.5/shared.size(),0,0,-1,-1,zero);
        }
        return new Metrics(plus,minus,lp(fs.getFirst(),path.goodFirst),lp(fs.getFirst(),path.badFirst),sk/shared.size(),fk/fs.size(),shared.size(),fs.size());
    }
    static double objective(List<Metrics> v,boolean pref){
        double sum=0;for(Metrics m:v)sum+=.5*(SHARED*m.sharedKL+FACTUAL*((pref?1-REPLACE:1)*m.factualKL+(pref?REPLACE:0)*softplus(-m.margin())));
        return sum;
    }
    static final class Arm {
        final String order,name;final boolean pref;final int first;final Adapter a;final Path dir;final double[] zero;
        long compute,heads,bw,diagnostics;final long[] ns=new long[STEPS+1];
        Arm(String learner,int first,Path dst) throws Exception {
            this.first=first;order=first==0?"AB":"BA";name=learner+"-"+order;pref=learner.equals("preference");
            dir=Files.createDirectory(dst.resolve(name));a=new Adapter(4096,128256,8,27001);zero=new double[a.vocab];a.save(dir.resolve("start.bin"));
        }
        void step(int k,Paths[] paths,PrintWriter log) throws Exception {
            var ms=new Metrics[2];long t=System.nanoTime();int count=0;
            for(int turn=0;turn<2;turn++){
                int side=first^turn;var list=support(paths[side],side,k,first);
                ms[side]=evaluate(a,paths[side],side,list,pref,true,zero);count+=ms[side].support+ms[side].factual;
            }
            a.finish(1,LR);long stepTime=System.nanoTime()-t;compute+=stepTime;ns[k+1]=compute;heads+=count;bw+=count;
            Group29.emit(log,"{\"arm\":"+q(name)+",\"from\":"+k+",\"to\":"+(k+1)+",\"a\":"+ms[0].json()+",\"b\":"+ms[1].json()+
                    ",\"objective\":"+objective(List.of(ms),pref)+",\"heads\":"+count+",\"backwards\":"+count+",\"elapsed_ns\":"+stepTime+",\"cumulative_ns\":"+compute+"}");
            if((k+1)%8==0)a.save(snap(k+1));
        }
        Path snap(int step){return dir.resolve(step==0?"start.bin":step==48?"midpoint.bin":step==96?"adapter.bin":"tmp-"+step+".bin");}
        Metrics[] diagnostics(int k,Paths[] paths,PrintWriter log){
            var m=new Metrics[2];
            for(int s=0;s<2;s++){
                m[s]=evaluate(a,paths[s],s,paths[s].support,pref,false,zero);
                diagnostics+=m[s].support+m[s].factual;
            }
            Group29.emit(log,"{\"arm\":"+q(name)+",\"step\":"+k+",\"a\":"+m[0].json()+",\"b\":"+m[1].json()+"}");return m;
        }
    }
    static void budget(Arm a,Arm b,long share,PrintWriter log) throws Exception {
        long lo=Math.min(a.compute,b.compute)+share,hi=Math.max(a.compute,b.compute)+share;
        boolean needed=(double)hi/lo>1.10;
        int[] pick={0,0};Arm[] arms={a,b};
        for(int i=0;i<2;i++){
            Arm x=arms[i];for(int k=0;k<=96;k+=8)if(x.ns[k]+share<=lo)pick[i]=k;
            if(needed)Files.copy(x.snap(pick[i]),x.dir.resolve("budget.bin"));
            for(int k=8;k<96;k+=8)if(k!=48)Files.delete(x.snap(k));
        }
        Group29.emit(log,"{\"order\":"+q(a.order)+",\"needed\":"+needed+",\"common_ns\":"+lo+",\"capture_share_ns\":"+share+
                ",\"kl_final_ns\":"+(a.compute+share)+",\"preference_final_ns\":"+(b.compute+share)+",\"kl_step\":"+pick[0]+",\"preference_step\":"+pick[1]+
                ",\"kl_budget_ns\":"+(a.ns[pick[0]]+share)+",\"preference_budget_ns\":"+(b.ns[pick[1]]+share)+"}");
    }
    public static void main(String[] args) throws Exception {
        long boot=System.nanoTime();Path out=Path.of(args[2]);
        var facts=new ArrayList<Fact>();
        for(var line:Files.readAllLines(Path.of(args[1]))){
            var p=line.split("\t");facts.add(new Fact(p[0],p[1],Step28.asText(p[2]),Step28.asText(p[3]),Step28.asText(p[4]),Step28.asText(p[5]),Step28.asText(p[6])));
        }
        require(facts.size()==2 && facts.get(0).side.equals("a")&&facts.get(1).side.equals("b")&&facts.get(0).object.equals(facts.get(1).foil)&&facts.get(1).object.equals(facts.get(0).foil),"Two distinct reciprocal records required");
        try(var model=LlamaModel.open(Path.of(args[0]),512,Group29.PREC);
            var cap=Group29.writer(out.resolve("states.jsonl"));var meta=Group29.writer(out.resolve("paths.jsonl"));
            var steps=Group29.writer(out.resolve("steps.jsonl"));var diag=Group29.writer(out.resolve("diagnostics.jsonl"));
            var budgets=Group29.writer(out.resolve("budget.jsonl"))){
            Files.writeString(out.resolve("process.json"),"{\"pid\":"+ProcessHandle.current().pid()+",\"load_ns\":"+(System.nanoTime()-boot)+"}");
            var tok=model.tokenizer();var jobs=facts.stream().map(f->new Step28.Job(f.id,"two",tok.encode(f.prompt,false,true),tok.encode(f.source,false,true),0)).toList();
            var w=new Group29.Work();var store=new Group29.FeatureStore(model,jobs,w,cap);long start=System.nanoTime();
            for(int s=0;s<2;s++)store.captureTeacher(s);
            String[] pre={prefix(tok,store,0,facts.get(0)),prefix(tok,store,1,facts.get(1))};
            Paths[] paths=new Paths[2];
            for(int s=0;s<2;s++){
                String str=pre[s]!=null?pre[s]:pre[1-s]!=null?pre[1-s]:facts.get(s).worker+" takes the";
                paths[s]=capture(tok,store,s,facts.get(s),str,pre[s]!=null,meta);
            }
            long captureTime=System.nanoTime()-start;
            Files.writeString(out.resolve("capture.json"),"{\"ns\":"+captureTime+",\"native_work\":"+w.json()+"}");
            var arms=new ArrayList<Arm>();
            for(int o=0;o<2;o++)for(String l:LEARNERS)arms.add(new Arm(l,o,out));
            for(Arm arm:arms)arm.diagnostics(0,paths,diag);
            for(int k=0;k<96;k++){
                for(int run=0;run<4;run++){
                    Arm arm=arms.get((k+run)%4);
                    arm.step(k,paths,steps);
                    if(k==47)arm.diagnostics(48,paths,diag);
                }
            }
            boolean qualified=true;var gate=new ArrayList<String>();var work=new ArrayList<String>();
            for(Arm arm:arms){
                Metrics[] end=arm.diagnostics(96,paths,diag);
                if(arm.pref){
                    gate.add(q(arm.order)+":{\"a\":"+end[0].margin()+",\"b\":"+end[1].margin()+"}");
                    qualified&=end[0].margin()>0&&end[1].margin()>0;
                }
                work.add(q(arm.name)+":{\"heads\":"+arm.heads+",\"backwards\":"+arm.bw+",\"extra_diagnostic_heads\":"+arm.diagnostics+",\"compute_ns\":"+arm.compute+"}");
            }
            budget(arms.get(0),arms.get(1),captureTime/4,budgets);budget(arms.get(2),arms.get(3),captureTime/4,budgets);
            Files.writeString(out.resolve("work.json"),"{\"capture_ns\":"+captureTime+",\"native_work\":"+w.json()+",\"arms\":{"+String.join(",",work)+"}}\n");
            Files.writeString(out.resolve("gate.json"),"{\"qualified\":"+qualified+",\"criterion\":\"both final complete-object margins positive separately in both orders\",\"orders\":{"+String.join(",",gate)+"}}\n");
        }
    }
}

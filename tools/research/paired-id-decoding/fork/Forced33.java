import java.io.BufferedWriter;
import java.nio.file.*;
import java.util.*;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/** Forced-prefix control. Each captured state is evaluated with its sibling on the same answer suffix. */
final class Forced33 {
    static final int CL = 1206, CR = 1589, END = 128009;
    static final int[][] BRANCH = {{CL,3183,13,END}, {CR,72455,13,END}};
    static final String[] WORD = {"clapper","cradle"};
    record Head(String name, Adapter adapter) {}
    record Job(String id, String prompt, String opening, int[] prefix) {}
    record Pair(Job a, Job b, int word, List<Evaluate31.Feature> left, List<Evaluate31.Feature> right) {}
    record Ref(double probability, String hidden, String base, int token, double logit, double logZ) {}
    static void need(boolean ok, String why) { if (!ok) throw new IllegalStateException(why); }
    static String q(String x) {return Step28.quote(x);}
    static String key(String id, String head, int word, int pos) {return id+"/"+head+"/"+WORD[word]+"/"+pos;}
    static String piece(LlamaTokenizer tok,int id){return tok.decode(new int[]{id},true);}
    static List<Evaluate31.Feature> collect(LlamaModel model, Step28.HiddenTap tap, Job job, int word, Evaluate31.Work work) throws Exception {
        var tok=model.tokenizer();
        int[] in=tok.encode(job.prompt,false,true);
        int[] branch=BRANCH[word], target=Arrays.copyOf(branch,3);
        need(Arrays.equals(tok.encode(job.prompt+job.opening+" "+WORD[word]+".",false,true),
                 Evaluate31.append(in,Evaluate31.append(job.prefix,target))),"Wrong continuation in full prompt");
        need(tok.isEndOfGeneration(END), "Wrong end-of-turn token");
        return Evaluate31.capture(model,tap,in,job.prefix,branch,work);
    }
    static int ties(float[] logits,int top){
        int n=0;for(float v:logits)if(v==logits[top])n++;return n;
    }
    static int second(float[] logits,int top){
        int next=top==0?1:0;
        for(int i=0;i<logits.length;i++)if(i!=top && logits[i]>logits[next])next=i;
        return next;
    }
    static void evaluate(Pair p, Head head, int gain, BufferedWriter out, LlamaTokenizer tok, Map<String,Ref> references, Set<String> verified) throws Exception {
        for (int k=0;k<BRANCH[p.word].length;k++) {
            var states=List.of(p.left.get(k),p.right.get(k));float[][] ordinary=new float[2][];
            for(int s=0;s<2;s++){
                var state=states.get(s);ordinary[s]=state.base().clone();
                head.adapter.apply(ordinary[s],state.hidden());
            }
            for(int s=0;s<2;s++){
                String id=s==0?p.a.id:p.b.id;
                float[] own=ordinary[s],other=ordinary[1-s],actual=own;
                if(gain==5){
                    actual=new float[own.length];for(int t=0;t<actual.length;t++)actual[t]=(float)(3.0*own[t]-2.0*other[t]);
                }
                int wanted=BRANCH[p.word][k];
                var d=Step28.Dist.of(actual);
                double logp=actual[wanted]-d.logZ();
                if(k<3 && gain==1){
                    String key=key(id,head.name,p.word,k);var ref=references.get(key);
                    need(ref!=null && ref.token==wanted && ref.probability==logp && ref.logit==actual[wanted] && ref.logZ==d.logZ()
                        && ref.base.equals(Step28.hashFloats(states.get(s).base()))
                        && ref.hidden.equals(Step28.hashFloats(states.get(s).hidden())), "Archive mismatch "+key);
                    need(verified.add(key),"Duplicate ordinary comparison");
                }
                int top=d.top(),runner=second(actual,top);
                String fields="\"id\":"+q(id)+",\"head\":"+q(head.name)+",\"gain\":"+gain
                    +",\"branch\":"+q(WORD[p.word])+",\"position\":"+k+",\"wanted\":"+wanted
                    +",\"wanted_piece\":"+q(piece(tok,wanted))+",\"wanted_logp\":"+logp
                    +",\"own_logit\":"+(double)own[wanted]+",\"other_logit\":"+(double)other[wanted]
                    +",\"logit\":"+(double)actual[wanted]+",\"logZ\":"+d.logZ()
                    +",\"cl_minus_cr\":"+((double)actual[CL]-actual[CR])+",\"top\":"+top+",\"top_piece\":"+q(piece(tok,top))
                    +",\"top_logit\":"+(double)actual[top]+",\"top_logp\":"+(actual[top]-d.logZ())
                    +",\"runner\":"+runner+",\"runner_piece\":"+q(piece(tok,runner))+",\"runner_logit\":"+(double)actual[runner]
                    +",\"ties\":"+ties(actual,top)+",\"top_eog\":"+tok.isEndOfGeneration(top);
                Evaluate31.put(out,"{"+fields+"}");
            }
        }
    }
    public static void main(String[] args)throws Exception{
        var path=Path.of(args[4]);var jobs=new ArrayList<Job>();var heads=new ArrayList<Head>();
        for(String line:Files.readAllLines(Path.of(args[1]))){
            var f=line.split("\t");var a=Adapter.load(Path.of(f[3]));
            need(a.width==4096 && a.vocab==128256 && a.rank==8 && a.updates==Integer.parseInt(f[2]),"Unexpected head");
            heads.add(new Head(f[0],a));
        }
        for(String line:Files.readAllLines(Path.of(args[2]))){
            var f=line.split("\t");var job=new Job(f[0],Evaluate31.text(f[1]),Evaluate31.text(f[2]),Evaluate31.tokenizeIDs(f[5]));
            need(job.opening.equals("Ada takes the") && job.prompt.contains("\nReference: (none provided)\nQuestion:"),"Wrong forced fixture");jobs.add(job);
        }
        Map<String,Ref> references=new HashMap<>();
        for(String line:Files.readAllLines(Path.of(args[3]))){
            var f=line.split("\t");references.put(f[0],new Ref(Double.parseDouble(f[1]),f[2],f[3],Integer.parseInt(f[4]),Double.parseDouble(f[5]),Double.parseDouble(f[6])));
        }
        need(jobs.size()==12 && heads.size()==3 && references.size()==216,"Incomplete study");
        var work=new Evaluate31.Work();long start=System.nanoTime();int conditions=0;Set<String> verified=new HashSet<>();
        try(var model=LlamaModel.open(Path.of(args[0]),512,LlamaModel.PrefillPrecision.PACKED);
            var out=Files.newBufferedWriter(path.resolve("native.jsonl"),StandardOpenOption.CREATE_NEW)){
            var tap=new Step28.HiddenTap(model);var pairs=new ArrayList<Pair>();
            for(int j=0;j<jobs.size();j+=2){
                Job a=jobs.get(j),b=jobs.get(j+1);
                need(a.id.replace("bell-a-","bell-b-").equals(b.id) && a.prompt.replace("X2489AC2","X1A2779D").equals(b.prompt),"Mismatched pair "+a.id);
                for(int word=0;word<2;word++)pairs.add(new Pair(a,b,word,collect(model,tap,a,word,work),collect(model,tap,b,word,work)));
            }
            for(int gain:List.of(1,5)){
                if(gain==5)need(verified.equals(references.keySet()),"Ordinary scores incomplete");
                for(var pair:pairs)for(var head:heads){evaluate(pair,head,gain,out,model.tokenizer(),references,verified);conditions+=8;}
                out.flush();
            }
        }
        Files.writeString(path.resolve("work.json"),"{\"matched_ordinary_branch_positions\":"+verified.size()+",\"conditional_readouts\":"+conditions
           +",\"native_wall_s\":"+((System.nanoTime()-start)*1e-9)+",\"capture\":"+work.json()+",\"optimizer_steps\":0}\n",StandardOpenOption.CREATE_NEW);
    }
}

import java.io.*;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/** Replay the exact Step 28 optimizer and expose both factual margins on each frozen prefix. */
public final class Replay29 {
    static final int WIDTH=4096, VOCAB=128256, RANK=8, QUOTA=12, STEPS=96;
    static final int[] SHARED={96447,5097,279}, FIRST={1206,1589}, SECOND={3183,72455};
    static final double LR=0.02;
    static final long SEED=27001;
    static final String[] IDS={"q00a-two-teach","q00b-two-teach"};
    static final String[] RECORD={"A","B"};
    static final List<Integer> PREFIX=Arrays.stream(SHARED).boxed().toList();
    record Key(int who, List<Integer> prefix) {}
    record Frame(float[] base, float[] hidden, String hash, Step28.Dist reference) {}
    record Term(Frame student,Frame teacher) {}
    record Measure(double margin,double objectA,double objectB) {}
    record Update(Adapter gradient, List<Term> terms, double beforeKl) {}
    static class Cost {
        int physicalPrefill, physicalDecode, physicalPromptTokens, hiddenReads;
        int cacheRequests, cacheHits, repeatChecks;
    }
    static final class Study {
        final LlamaModel model;
        final LlamaTokenizer tok;
        final Step28.Job[] jobs;
        final Step28.HiddenTap tap;
        final Map<Key,Frame> student=new HashMap<>(),teacher=new HashMap<>();
        final Cost sc=new Cost(), tc=new Cost();
        final Path out;
        final PrintWriter margins, ledger, forks, injuries;
        final Map<Integer,String> competitors = new TreeMap<>();
        int logicalTrain, logicalProbeHeads, logicalOtherHead;
        Study(LlamaModel model, Step28.Job[] jobs,Path out) throws Exception {
            this.model=model;this.tok=model.tokenizer();this.jobs=jobs;this.tap=new Step28.HiddenTap(model);this.out=out;
            margins=open("margins.tsv", "order\tbranch\tupdate\tcase\tz_cl\tz_cr\tmargin\tlogp_clapper\tlogp_cradle\tlogp_cl\tlogp_cr\tlogp_apper_given_cl\tlogp_adle_given_cr\ttop\ttop_piece_b64\thigher_ids\tstudent_hash\tbase_hash");
            ledger=open("training.tsv", "order\tbranch\tupdate_before\tcase\trollout\tpos\ttoken\tbase_hash\tsource_hash\tstudent_hash");
            forks=open("states.tsv","order\tbranch\tupdate\tadapter_sha256\tadam_sha256");
            injuries=open("injury.tsv","order\tfrom\ttaught\tcriterion\tordinary_margin_A\tordinary_margin_B\treset_margin_A\treset_margin_B\tordinary_logp_A\tordinary_logp_B\treset_logp_A\treset_logp_B\ttrain_KL_before\ttrain_KL_ordinary_after\ttrain_KL_reset_after");
        }
        PrintWriter open(String name,String heading) throws IOException {
            var w=new PrintWriter(Files.newBufferedWriter(out.resolve(name),StandardOpenOption.CREATE_NEW));
            w.println(heading);return w;
        }
        Frame capture(int who,List<Integer> prefix,boolean wantsTeacher) throws Exception {
            Map<Key,Frame> cache=wantsTeacher?teacher:student;
            Cost c=wantsTeacher?tc:sc;
            c.cacheRequests++;
            Key key=new Key(who,List.copyOf(prefix));
            Frame found=cache.get(key);
            if(found!=null){c.cacheHits++;return found;}
            int[] ids=wantsTeacher?jobs[who].source():jobs[who].student();
            try(var session=model.openSession(LlamaModel.PrefillPrecision.PACKED)) {
                float[] raw=session.prefill(ids);
                c.physicalPrefill++;c.physicalPromptTokens+=ids.length;
                var visited=new ArrayList<Integer>();
                for(int step=0;;step++){
                    var k=new Key(who,List.copyOf(visited));
                    var hash=Step28.hashFloats(raw);
                    Frame old=cache.get(k);
                    if(old!=null) {
                        if(!old.hash.equals(hash))throw new AssertionError("Cached distribution mismatch: "+k);
                        c.repeatChecks++;
                    } else {
                        float[] hidden=wantsTeacher?null:tap.read();
                        if(!wantsTeacher)c.hiddenReads++;
                        cache.put(k,new Frame(raw.clone(),hidden,hash,wantsTeacher?Step28.Dist.of(raw):null));
                    }
                    if(step==prefix.size())break;
                    int next=prefix.get(step);visited.add(next);raw=session.decode(next);c.physicalDecode++;
                }
            }
            return cache.get(key);
        }
        float[] scores(Adapter a, Frame f) {
            float[] s=f.base.clone();a.apply(s,f.hidden);return s;
        }
        Measure measureOne(Adapter a,int who,String order,String branch,boolean write,boolean rawFile) throws Exception {
            Frame initial=capture(who,PREFIX,false);
            float[] raw=scores(a,initial);
            Step28.Dist d=Step28.Dist.of(raw);
            double[] start=new double[2],end=new double[2];
            for(int k=0;k<2;k++){
                start[k]=raw[FIRST[k]]-d.logZ();
                var prefix=new ArrayList<>(PREFIX);prefix.add(FIRST[k]);
                float[] next=scores(a,capture(who,prefix,false));Step28.Dist n=Step28.Dist.of(next);
                end[k]=next[SECOND[k]]-n.logZ();
            }
            logicalProbeHeads+=3;
            double m=(double)raw[FIRST[0]]-raw[FIRST[1]];
            if(write) {
                float ceiling=Math.max(raw[FIRST[0]],raw[FIRST[1]]);
                var hi=new ArrayList<Integer>();
                for(int j=0;j<raw.length;j++)if(raw[j]>ceiling)hi.add(j);
                hi.sort((left,right)->Float.compare(raw[right],raw[left]));
                for(int id:hi)competitors.putIfAbsent(id,tok.decode(new int[]{id},false));
                String higher=String.join(",",hi.stream().map(Object::toString).toList());
                String piece=Base64.getEncoder().encodeToString(tok.decode(new int[]{d.top()},false).getBytes(java.nio.charset.StandardCharsets.UTF_8));
                margins.println(String.join("\t",order,branch,""+a.updates,RECORD[who],""+raw[FIRST[0]],""+raw[FIRST[1]],""+m,
                    ""+(start[0]+end[0]),""+(start[1]+end[1]),""+start[0],""+start[1],""+end[0],""+end[1],""+d.top(),piece,higher,Step28.hashFloats(raw),initial.hash));
                if(rawFile)Step28.writeRaw(out.resolve(order+"-"+branch+"-"+a.updates+"-"+RECORD[who]+".logits.f32"),raw);
            }
            return new Measure(m,start[0]+end[0],start[1]+end[1]);
        }
        Measure[] measure(Adapter a,String order,String branch,boolean write,boolean capture) throws Exception {
            return new Measure[]{measureOne(a,0,order,branch,write,capture),measureOne(a,1,order,branch,write,capture)};
        }
        Update gradients(Adapter a,int who,String order,String branch) throws Exception {
            List<Integer> prefix=new ArrayList<>();
            List<Term> terms=new ArrayList<>();int rollout=0;
            double cum=0;
            for(int n=0;n<QUOTA;n++){
                Frame sf=capture(who,prefix,false),tf=capture(who,prefix,true);
                float[] s=sf.base.clone();float[] z=a.apply(s,sf.hidden);
                var ps=Step28.Dist.of(s);var pt=tf.reference;
                cum+=Step28.Loss.from(ps,pt,s,tf.base).kl();
                a.accumulate(sf.hidden,z,ps.p(),pt.p());
                int token=ps.top();
                ledger.println(String.join("\t",order,branch,""+a.updates,RECORD[who],""+rollout,""+prefix.size(),""+token,sf.hash,tf.hash,Step28.hashFloats(s)));
                terms.add(new Term(sf,tf));logicalTrain++;
                if(tok.isEndOfGeneration(token)){prefix.clear();rollout++;}else prefix.add(token);
            }
            return new Update(a,terms,cum/QUOTA);
        }
        double evaluateKl(List<Term> terms,Adapter a){
            double sum=0;
            for(Term term:terms){float[] s=scores(a,term.student);var ds=Step28.Dist.of(s);
                sum+=Step28.Loss.from(ds,term.teacher.reference,s,term.teacher.base).kl();logicalOtherHead++;
            }
            return sum/terms.size();
        }
        void checkpoint(Adapter a,String order,String kind) throws Exception {
            Path f=out.resolve(order+"-"+kind+"-"+a.updates+".bin");a.save(f);
            var md=MessageDigest.getInstance("SHA-256");
            for (float[] v:List.of(a.ma,a.mb,a.va,a.vb,a.ga,a.gb))md.update(java.util.HexFormat.of().parseHex(Step28.hashFloats(v)));
            forks.println(String.join("\t",order,kind,""+a.updates,fileHash(f),HexFormat.of().formatHex(md.digest())));forks.flush();
        }
        static Adapter copy(Adapter a,boolean copyMoments){
            Adapter b=new Adapter(WIDTH,VOCAB,RANK,0);
            float[][] av={a.a,a.b,a.ga,a.gb,a.ma,a.mb,a.va,a.vb},bv={b.a,b.b,b.ga,b.gb,b.ma,b.mb,b.va,b.vb};
            for(int j=0;j<(copyMoments?8:4);j++)System.arraycopy(av[j],0,bv[j],0,av[j].length);
            b.updates=copyMoments?a.updates:0;
            return b;
        }
        void order(boolean reverse) throws Exception {
            String name=reverse?"BA":"AB";Adapter a=new Adapter(WIDTH,VOCAB,RANK,SEED);
            checkpoint(a,name,"main");
            Measure[] before=measure(a,name,"main",true,false);
            for(int i=0;i<STEPS;i++){
                int who=(i+(reverse?1:0))%2;
                if(i==48){
                    checkpoint(a,name,"main");
                    for(String branch:List.of("untouched","target","neighbor")){
                        Adapter fork=copy(a,true);
                        if(!branch.equals("untouched")){
                            int target=branch.equals("target")?0:1;
                            gradients(fork,target,name,branch);fork.finish(QUOTA,LR);
                        }
                        checkpoint(fork,name,branch);
                        measure(fork,name,branch,true,!reverse);
                    }
                }
                Update update=gradients(a,who,name,"main");
                Adapter reset=copy(a,false);
                a.finish(QUOTA,LR);
                Measure[] after=measure(a,name,"main",true,i==47 && !reverse);
                double dA=after[0].margin-before[0].margin, dB=before[1].margin-after[1].margin;
                double pA=after[0].objectA-before[0].objectA,pB=after[1].objectB-before[1].objectB;
                if(Math.max(dA,dB)<0 || Math.max(pA,pB)<0){
                    reset.finish(QUOTA,LR);
                    Measure[] r=measure(reset,name,"reset",false,false);
                    String criteria=(Math.max(dA,dB)<0?"margin":"")+(Math.max(pA,pB)<0?" logprob":"");
                    injuries.println(String.join("\t",name,""+i,RECORD[who],criteria.trim(),""+dA,""+dB,
                        ""+(r[0].margin-before[0].margin),""+(before[1].margin-r[1].margin),""+pA,""+pB,
                        ""+(r[0].objectA-before[0].objectA),""+(r[1].objectB-before[1].objectB),""+update.beforeKl,
                        ""+evaluateKl(update.terms,a),""+evaluateKl(update.terms,reset)));
                }
                before=after;
                if(i%16==15){ledger.flush();margins.flush();injuries.flush();System.out.println(name+" "+(i+1)+" steps; "+student.size()+" student cache entries");}
            }
            checkpoint(a,name,"main");
        }
        void validateRepeats() throws Exception {
            // Verify raw taps on independently replayed shared prefixes, as well as base and teacher hashes.
            for(int who=0;who<2;who++){
                var key=new Key(who,PREFIX);
                Frame removed=student.remove(key);
                if(removed==null)throw new AssertionError();
                Frame fresh=capture(who,PREFIX,false);
                if(!Arrays.equals(fresh.hidden,removed.hidden) || !fresh.hash.equals(removed.hash))throw new AssertionError("Tap replay mismatch");
            }
        }
        String cost(Cost c){
            return "{\"requests\":"+c.cacheRequests+",\"hits\":"+c.cacheHits+",\"physical_prefills\":"+c.physicalPrefill+
                ",\"physical_prompt_tokens\":"+c.physicalPromptTokens+",\"physical_decode_calls\":"+c.physicalDecode+
                ",\"physical_hidden_reads\":"+c.hiddenReads+",\"repeat_base_logit_checks\":"+c.repeatChecks+"}";
        }
        void close() throws IOException{
            try(var w=new PrintWriter(Files.newBufferedWriter(out.resolve("competitors.tsv")))){
                w.println("token_id\tpiece_b64");
                for(var entry:competitors.entrySet())w.println(entry.getKey()+"\t"+Base64.getEncoder().encodeToString(entry.getValue().getBytes(java.nio.charset.StandardCharsets.UTF_8)));
            }
            for(var w:List.of(margins,ledger,forks,injuries)){w.close();if(w.checkError())throw new IOException("ledger write failed");}
            Files.writeString(out.resolve("work.json"),"{\"training_distributions_per_side\":"+logicalTrain+
              ",\"read_only_adapter_probe_heads\":"+logicalProbeHeads+",\"read_only_train_KL_heads\":"+logicalOtherHead+
              ",\"student_cache_entries\":"+student.size()+",\"teacher_cache_entries\":"+teacher.size()+
              ",\"student\":"+cost(sc)+",\"teacher\":"+cost(tc)+"}\n");
        }
    }
    static String fileHash(Path p) throws Exception{return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(p)));}
    public static void main(String[] args)throws Exception{
        Path out=Path.of(args[2]);
        try(var model=LlamaModel.open(Path.of(args[0]),512,LlamaModel.PrefillPrecision.PACKED)){
            var jobs=Files.readAllLines(Path.of(args[1])).stream().map(line->Step28.job(line,model.tokenizer())).toArray(Step28.Job[]::new);
            if(jobs.length!=2 || !jobs[0].id().equals(IDS[0]) || !jobs[1].id().equals(IDS[1]))throw new IllegalArgumentException("record mapping");
            var study=new Study(model,jobs,out);
            for(int record=0;record<2;record++){
                String word=record==0?" clapper":" cradle";int[] expected={FIRST[record],SECOND[record]};
                if(!Arrays.equals(model.tokenizer().encode(word,false,false),expected))throw new AssertionError("object token mismatch");
            }
            if(!Arrays.equals(model.tokenizer().encode("Ada takes the",false,false),SHARED))throw new AssertionError("prefix token mismatch");
            study.order(false);study.order(true);study.validateRepeats();study.close();
        }
    }
}

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/** Equal-budget repair grouping on frozen teacher trajectories or actual student prefixes. */
public final class Group29 {
    static final int WIDTH = 4096, VOCAB = 128256, RANK = 8, BLOCKS = 48, TERMS = 12;
    static final int EVAL_CAP = 32;
    static final long SEED = 27001L;
    static final double LR = 0.02;
    static final LlamaModel.PrefillPrecision PREC = LlamaModel.PrefillPrecision.PACKED;

    static String q(String s) { return Step28.quote(s); }
    static String digest(float[] data) throws Exception { return Step28.hashFloats(data); }
    static String ids(List<Integer> data) { return data.toString(); }
    static String decode(LlamaTokenizer t, List<Integer> data) {
        return t.decode(data.stream().mapToInt(Integer::intValue).toArray(), false);
    }
    static void emit(PrintWriter f, String line) {
        f.println(line);
        if (f.checkError()) throw new UncheckedIOException(new IOException("ledger write failed"));
    }
    static PrintWriter writer(Path path) throws IOException {
        return new PrintWriter(Files.newBufferedWriter(path, StandardOpenOption.CREATE_NEW));
    }
    static final class Work {
        long studentPrefills, teacherPrefills, studentInput, teacherInput, studentDecodes, teacherDecodes, taps;
        long states, misses, hits;
        String json() {
            return "{\"student_prefills\":"+studentPrefills+",\"teacher_prefills\":"+teacherPrefills+
                ",\"student_input_tokens\":"+studentInput+",\"teacher_input_tokens\":"+teacherInput+
                ",\"student_decode_calls\":"+studentDecodes+",\"teacher_decode_calls\":"+teacherDecodes+
                ",\"hidden_downloads\":"+taps+",\"distinct_captured_states\":"+states+
                ",\"rollout_cache_misses\":"+misses+",\"rollout_cache_hits\":"+hits+"}";
        }
    }
    record State(int index, float[] hidden, float[] base, float[] teacher, Step28.Dist td) {}
    record Branch(int side, int slot, int prefixPos) {}
    static final class FeatureStore {
        final LlamaModel model;
        final Step28.HiddenTap tap;
        final List<Step28.Job> jobs;
        final Work work;
        final PrintWriter captured;
        final Map<List<Integer>,State>[] byPrefix;
        final List<State>[] trajectory;
        @SuppressWarnings("unchecked")
        FeatureStore(LlamaModel model, List<Step28.Job> jobs, Work work, PrintWriter captured) throws Exception {
            this.model=model; this.jobs=jobs; this.work=work; this.captured=captured;
            this.tap=new Step28.HiddenTap(model);
            byPrefix = new Map[] {new HashMap<>(),new HashMap<>()};
            trajectory = new List[] {new ArrayList<>(),new ArrayList<>()};
        }
        State add(int side,List<Integer> prefix,float[] h,float[] s,float[] t) throws Exception {
            var td=Step28.Dist.of(t);
            State x=new State(Math.toIntExact(work.states++),h,s,t,td);
            if(byPrefix[side].putIfAbsent(List.copyOf(prefix),x)!=null) throw new IllegalStateException("duplicate native capture");
            var tok=model.tokenizer();
            emit(captured,"{\"side\":"+side+",\"id\":"+q(jobs.get(side).id())+",\"index\":"+x.index+
                ",\"prefix\":"+ids(prefix)+",\"source_top\":"+td.top()+",\"source_piece\":"+q(tok.decode(new int[]{td.top()},false))+
                ",\"eog\":"+tok.isEndOfGeneration(td.top())+",\"base_sha256\":"+q(digest(s))+
                ",\"hidden_sha256\":"+q(digest(h))+",\"teacher_sha256\":"+q(digest(t))+"}");
            return x;
        }
        void captureTeacher(int side) throws Exception {
            var tok=model.tokenizer(); Step28.Job j=jobs.get(side);
            try(var ss=model.openSession(PREC);var ts=model.openSession(PREC)){
                float[] base=ss.prefill(j.student()); work.studentPrefills++;work.studentInput+=j.student().length;
                float[] hidden=tap.read();work.taps++;
                float[] target=ts.prefill(j.source());work.teacherPrefills++;work.teacherInput+=j.source().length;
                var prefix=new ArrayList<Integer>();
                for(int pos=0;pos<128;pos++){
                    State state=add(side,prefix,hidden,base,target);
                    int token=state.td.top();trajectory[side].add(state);
                    if(tok.isEndOfGeneration(token))return;
                    prefix.add(token);
                    base=ss.decode(token);work.studentDecodes++;hidden=tap.read();work.taps++;
                    target=ts.decode(token);work.teacherDecodes++;
                }
            }
            throw new IllegalStateException("Teacher did not terminate within 128 positions, side "+side);
        }
        State onPolicy(int side,List<Integer> prefix) throws Exception {
            State hit=byPrefix[side].get(prefix);
            if(hit!=null){work.hits++;return hit;}
            work.misses++;
            Step28.Job j=jobs.get(side);
            try(var ss=model.openSession(PREC);var ts=model.openSession(PREC)){
                float[] base=ss.prefill(j.student());work.studentPrefills++;work.studentInput+=j.student().length;
                for(int token:prefix){base=ss.decode(token);work.studentDecodes++;}
                float[] h=tap.read();work.taps++;
                float[] target=ts.prefill(j.source());work.teacherPrefills++;work.teacherInput+=j.source().length;
                for(int token:prefix){target=ts.decode(token);work.teacherDecodes++;}
                return add(side,prefix,h,base,target);
            }
        }
    }
    /** Each two-step block consumes offsets 0..11 once per sibling in both schedules. */
    static List<Branch> plan(String schedule, int first, int phase, int block, int[] lengths) {
        var result=new ArrayList<Branch>(TERMS);
        if(schedule.equals("alternating")){
            int side=first^phase;
            for(int slot=0;slot<TERMS;slot++)
                result.add(new Branch(side,slot,(block*TERMS+slot)%lengths[side]));
        }else{
            for(int turn=0;turn<2;turn++){
                int side=first^turn;
                for(int i=0;i<TERMS/2;i++){
                    int slot=2*i+(turn^phase);
                    result.add(new Branch(side,slot,(block*TERMS+slot)%lengths[side]));
                }
            }
        }
        return result;
    }
    static void train(LlamaModel model,List<Step28.Job> jobs,Path out,String mode) throws Exception {
        var tok=model.tokenizer();var work=new Work();
        try(var cap=writer(out.resolve("states.jsonl"));var terms=writer(out.resolve("terms.jsonl"));var steps=writer(out.resolve("updates.jsonl"))){
            var store=new FeatureStore(model,jobs,work,cap);
            long t0=System.nanoTime();
            for(int side=0;side<2;side++)store.captureTeacher(side);
            int[] lens={store.trajectory[0].size(),store.trajectory[1].size()};
            var common=new ArrayList<Integer>();
            for(int i=0;i<Math.min(lens[0],lens[1]);i++) {
                int a=store.trajectory[0].get(i).td.top(), b=store.trajectory[1].get(i).td.top();
                if(a!=b || tok.isEndOfGeneration(a))break;
                common.add(a);
            }
            Files.writeString(out.resolve("common-prefix.txt"),String.join(" ",common.stream().map(Object::toString).toList())+"\n");
            Files.writeString(out.resolve("common-prefix.json"),"{\"ids\":"+ids(common)+",\"text\":"+q(decode(tok,common))+"}");
            Files.writeString(out.resolve("capture.json"),"{\"lengths\":"+Arrays.toString(lens)+",\"elapsed_ns\":"+(System.nanoTime()-t0)+",\"work\":"+work.json()+"}");
            for(String schedule:List.of("alternating","joint")){
                for(int first=0;first<2;first++){
                    String order=first==0?"AB":"BA",arm=schedule+"-"+order;
                    Path snapshots=Files.createDirectory(out.resolve(arm));
                    var adapter=new Adapter(WIDTH,VOCAB,RANK,SEED);
                    adapter.save(snapshots.resolve("start.bin"));
                    for(int block=0;block<BLOCKS;block++){
                        var histories=List.of(new ArrayList<Integer>(),new ArrayList<Integer>());
                        int[] serial={0,0};
                        for(int phase=0;phase<2;phase++){
                            int step=2*block+phase;
                            long start=System.nanoTime();double sumKL=0;
                            for(Branch b:plan(schedule,first,phase,block,lens)){
                                var prefix=histories.get(b.side());
                                boolean fixed=mode.equals("fixed");
                                State state=fixed?store.trajectory[b.side()].get(b.prefixPos()):store.onPolicy(b.side(),prefix);
                                int slot=fixed?b.slot():serial[b.side()]++;
                                float[] logits=state.base.clone();
                                float[] z=adapter.apply(logits,state.hidden);
                                var sd=Step28.Dist.of(logits);
                                double kl=0,offset=sd.logZ()-state.td.logZ();
                                for(int v=0;v<VOCAB;v++)kl+=state.td.p()[v]*((double)state.teacher[v]-logits[v]+offset);
                                if(!Double.isFinite(kl)||kl < -1e-8)throw new ArithmeticException("invalid KL");
                                sumKL+=kl;
                                adapter.accumulate(state.hidden,z,sd.p(),state.td.p());
                                int emitted=fixed?state.td.top():sd.top();
                                emit(terms,"{\"arm\":"+q(arm)+",\"step\":"+step+",\"side\":"+b.side()+",\"block_slot\":"+slot+
                                    ",\"state\":"+state.index+",\"student_top\":"+sd.top()+",\"emitted\":"+emitted+
                                    ",\"eog\":"+tok.isEndOfGeneration(emitted)+",\"kl\":"+kl+"}");
                                if(!fixed){
                                    if(tok.isEndOfGeneration(emitted))prefix.clear();else prefix.add(emitted);
                                }
                            }
                            adapter.finish(TERMS,LR);
                            if(adapter.updates!=step+1)throw new AssertionError();
                            emit(steps,"{\"arm\":"+q(arm)+",\"step\":"+(step+1)+",\"block\":"+block+
                                ",\"loss_terms\":"+TERMS+",\"kl_sum\":"+sumKL+",\"elapsed_ns\":"+(System.nanoTime()-start)+"}");
                            if(step+1==BLOCKS)adapter.save(snapshots.resolve("midpoint.bin"));
                        }
                    }
                    adapter.save(snapshots.resolve("adapter.bin"));
                    System.out.println("Finished "+arm+" at 96 steps");
                }
            }
        }
        Files.writeString(out.resolve("work.json"),work.json());
    }
    static void evaluate(Path fits,LlamaModel model,List<Step28.Job> jobs,Path out) throws Exception {
        var work=new Work();var tap=new Step28.HiddenTap(model);var tok=model.tokenizer();
        Path features=Files.createDirectory(out.resolve("features"));
        Path forced=Files.createDirectory(out.resolve("forced-features"));
        String commonText=Files.readString(fits.resolve("common-prefix.txt")).strip();
        int[] common=commonText.isEmpty()?new int[0]:Arrays.stream(commonText.split(" ")).mapToInt(Integer::parseInt).toArray();
        var probeWork=new Work();
        try(var metadata=writer(out.resolve("forced-features.jsonl"))){
            for(Step28.Job j:jobs)if(!j.format().equals("retention")){
                if(j.source()!=null || !j.id().matches("[A-Za-z0-9_.-]+"))throw new IllegalArgumentException("Invalid probe");
                try(var ss=model.openSession(PREC)){
                    float[] probe=ss.prefill(j.student());probeWork.studentPrefills++;probeWork.studentInput+=j.student().length;
                    for(int token:common){probe=ss.decode(token);probeWork.studentDecodes++;}
                    float[] h=tap.read();probeWork.taps++;
                    Step28.writeRaw(forced.resolve(j.id()+".f32"),h);
                    emit(metadata,"{\"id\":"+q(j.id())+",\"prefix\":"+Arrays.toString(common)+",\"hidden_sha256\":"+q(digest(h))+",\"base_sha256\":"+q(digest(probe))+"}");
                }
            }
        }
        Files.writeString(out.resolve("probe-work.json"),probeWork.json());
        try(var answers=writer(out.resolve("answers.jsonl"));var positions=writer(out.resolve("positions.jsonl"))){
            for(int step:List.of(0,48,96)){
                for(String schedule:List.of("alternating","joint")){
                    for(String order:List.of("AB","BA")){
                        if(step==0 && !(schedule.equals("alternating") && order.equals("AB")))continue;
                        String arm=schedule+"-"+order;
                        String file=step==0?"start.bin":step==48?"midpoint.bin":"adapter.bin";
                        Path path=fits.resolve(arm).resolve(file);
                        Adapter adapter=Adapter.load(path);
                        if(adapter.updates!=step)throw new IllegalArgumentException("Wrong checkpoint "+path);
                        String tag="\"schedule\":"+q(step==0?"start":schedule)+",\"order\":"+q(step==0?"common":order)+",\"step\":"+step;
                        for(Step28.Job j:jobs){
                            if(j.source()!=null)throw new IllegalStateException("Source in cold eval");
                            List<Integer> ids=new ArrayList<>();boolean eog=false;String firstHiddenHash=null;
                            long begin=System.nanoTime();
                            try(var ss=model.openSession(PREC)){
                                float[] base=ss.prefill(j.student());work.studentPrefills++;work.studentInput+=j.student().length;
                                for(int pos=0;pos<EVAL_CAP;pos++){
                                    float[] h=tap.read();work.taps++;
                                    if(pos==0 && step==0 && !j.format().equals("retention")){
                                        if(!j.id().matches("[A-Za-z0-9_.-]+"))throw new IllegalArgumentException("Bad feature id");
                                        Step28.writeRaw(features.resolve(j.id()+".f32"),h);firstHiddenHash=digest(h);
                                    }
                                    String baseHash=digest(base);
                                    adapter.apply(base,h);var d=Step28.Dist.of(base);
                                    int token=d.top();eog=tok.isEndOfGeneration(token);
                                    emit(positions,"{"+tag+",\"id\":"+q(j.id())+",\"pos\":"+pos+",\"token\":"+token+
                                         ",\"piece\":"+q(tok.decode(new int[]{token},false))+",\"eog\":"+eog+
                                         ",\"base_sha256\":"+q(baseHash)+",\"student_sha256\":"+q(digest(base))+"}");
                                    ids.add(token);
                                    if(eog || pos+1==EVAL_CAP)break;
                                    base=ss.decode(token);work.studentDecodes++;
                                }
                            }
                            emit(answers,"{"+tag+",\"id\":"+q(j.id())+",\"generated\":"+q(decode(tok,ids))+
                                 ",\"emitted_ids\":"+ids(ids)+",\"stop\":"+q(eog?"eog":"cap")+
                                 ",\"first_hidden_sha256\":"+(firstHiddenHash==null?"null":q(firstHiddenHash))+
                                 ",\"elapsed_ns\":"+(System.nanoTime()-begin)+"}");
                        }
                    }
                }
            }
        }
        Files.writeString(out.resolve("work.json"),work.json());
    }
    static void selfTest() {
        for(int first=0;first<2;first++)for(int block=0;block<48;block++){
            var reference=new ArrayList<String>();
            for(String schedule:List.of("alternating","joint")){
                var tokens=new ArrayList<String>();
                for(int phase=0;phase<2;phase++){
                    var terms=plan(schedule,first,phase,block,new int[]{7,9});
                    if(terms.size()!=12)throw new AssertionError();
                    for(Branch k:terms)tokens.add(k.side()+":"+k.slot()+":"+k.prefixPos());
                    long count=0; for(Branch k:terms) if(k.side()==first) count++;
                    if(schedule.equals("joint") && count!=6)throw new AssertionError();
                }
                Collections.sort(tokens);
                if(schedule.equals("alternating"))reference=tokens;
                else if(!tokens.equals(reference))throw new AssertionError();
            }
        }
        System.out.println("96-step paired schedule and balanced block coverage passed");
    }
    public static void main(String[] args) throws Exception {
        if(args.length==1 && args[0].equals("test")){selfTest();return;}
        String phase=args[0];Path jobsPath=Path.of(args[2]),out=Path.of(args[3]);
        long begin=System.nanoTime();
        try(var model=LlamaModel.open(Path.of(args[1]),512,PREC)){
            Files.writeString(out.resolve("process.json"),"{\"pid\":"+ProcessHandle.current().pid()+",\"load_ns\":"+(System.nanoTime()-begin)+"}");
            var jobs=new ArrayList<Step28.Job>();
            for(String line:Files.readAllLines(jobsPath)) jobs.add(Step28.job(line,model.tokenizer()));
            if(phase.equals("eval"))evaluate(Path.of(args[5]),model,jobs,out);
            else if(phase.equals("train") && jobs.size()==2 && List.of("fixed","live").contains(args[4]))train(model,jobs,out,args[4]);
            else throw new IllegalArgumentException("Invalid phase");
        }
    }
}

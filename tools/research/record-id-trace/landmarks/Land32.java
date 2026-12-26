import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import org.dynamisengine.nn.inference.llama31metal.*;

public final class Land32 {
    static final String[] TAGS={"id_last","delimiter","prompt_end","fork"};
    static String q(String s){return Step28.quote(s);}
    static String from64(String s){return new String(Base64.getDecoder().decode(s),StandardCharsets.UTF_8);}
    static void need(boolean expected,String text){if(!expected)throw new IllegalStateException(text);}
    static final LlamaModel.PrefillPrecision PACKED=LlamaModel.PrefillPrecision.PACKED;
    record Job(String name,String pair,String side,String wording,String kind,String id,String prompt,String opening,int[] input,int[] pre,int begin,int end) {
        String metadata(LlamaTokenizer tok) {
            return "{\"id\":"+q(name)+",\"pair\":"+q(pair)+",\"side\":"+q(side)+",\"wording\":"+q(wording)+",\"control\":"+q(kind)+",\"case_id\":"+q(id)+",\"input_ids\":"+Arrays.toString(input)+",\"forced_prefix_ids\":"+Arrays.toString(pre)+",\"id_begin\":"+begin+",\"id_end_inclusive\":"+end+",\"delimiter\":"+(end+1)+",\"prompt_end\":"+(input.length-1)+",\"fork\":"+(input.length+pre.length-1)+",\"id_decoded\":"+q(tok.decode(Arrays.copyOfRange(input,begin,end+1),false))+",\"delimiter_decoded\":"+q(tok.decode(new int[]{input[end+1]},false))+"}";
        }
    }
    static int[] suffix(int[] prefix,int[] longer) {
        need(longer.length>prefix.length && Arrays.equals(prefix,Arrays.copyOf(longer,prefix.length)),"Nonaligned prefix");
        return Arrays.copyOfRange(longer,prefix.length,longer.length);
    }
    static Job job(LlamaTokenizer tok,String[] f,String variant,String id) {
        String prompt=from64(f[5]).replace(f[4],id);
        String opening=from64(f[6]);
        String literal="Document ID: "+id;
        int occurrence=prompt.indexOf(literal);need(occurrence>=0 && occurrence==prompt.lastIndexOf(literal),"Missing document ID");
        int beginByte=prompt.substring(0,occurrence+literal.length()-id.length()).getBytes(StandardCharsets.UTF_8).length;
        int endByte=beginByte+id.getBytes(StandardCharsets.UTF_8).length;
        int[] input=tok.encode(prompt,false,true),pre=suffix(input,tok.encode(prompt+opening,false,true));
        int offset=0,first=-1,last=-1;
        for(int i=0;i<input.length;i++) {
            int n=tok.tokenBytes(input[i],true).length;
            if(offset<endByte && offset+n>beginByte) {if(first<0)first=i;last=i;}
            offset+=n;
        }
        need(first>=0 && input.length>last+1 && offset==prompt.getBytes(StandardCharsets.UTF_8).length,"Bad token offsets");
        return new Job(f[0]+(variant.equals("record")?"":"-"+variant),f[1],f[2],f[3],variant,id,prompt,opening,input,pre,first,last);
    }
    static List<Job> jobs(LlamaTokenizer tok,Path path) throws IOException {
        var entries=new ArrayList<Job>();
        for(String line:Files.readAllLines(path)){
            String[] f=line.split("\t"); Job real=job(tok,f,"record",f[4]);
            entries.add(real);
            if(!f[1].equals("bell"))continue;
            entries.add(job(tok,f,"repeat",f[4]));
            int used=0;
            var gen=new Random(f[2].equals("a")?32001:32002);
            while(used<2){
                String neutral=String.format(Locale.ROOT,"X%07X",gen.nextInt(0x10000000));
                if(neutral.equals("X2489AC2") || neutral.equals("X1A2779D"))continue;
                var control=job(tok,f,"neutral"+(used+1),neutral);
                if(control.begin==real.begin && control.end==real.end && Arrays.equals(Arrays.copyOfRange(control.input,real.end+1,control.input.length),Arrays.copyOfRange(real.input,real.end+1,real.input.length))) {
                    entries.add(control);used++;
                }
            }
        }return entries;
    }
    static void trace(LlamaModel model,Step28.HiddenTap hidden,Path out,Job j,PrintWriter summary)throws Exception{
        Tap32.reset();
        Path dest=out.resolve("states").resolve(j.name);
        Files.createDirectories(dest);
        try(var s=model.openSession(PACKED)){
            Tap32.directory=dest;
            Tap32.rows.put("id_last",j.end); Tap32.rows.put("delimiter",j.end+1);
            Tap32.rows.put("prompt_end",j.input.length-1);
            float[] logits=s.prefill(j.input);
            int n=0;
            for(int p:j.pre){
                Tap32.rows.clear();
                if(++n==j.pre.length)Tap32.rows.put("fork",0);
                logits=s.decode(p);
            }
            float[] h=hidden.read();
            summary.println("{\"id\":"+q(j.name)+",\"base_sha256\":"+q(Step28.hashFloats(logits))+",\"hidden_sha256\":"+q(Step28.hashFloats(h))+"}");
        }finally{Tap32.reset();}
    }
    static void patch(LlamaModel model, Step28.HiddenTap tap, Adapter adapter, Path out, Job input, Job donor,
                      String arm, int stage, String landmark,PrintWriter results) throws Exception {
        double[] objects=new double[2];double[] first=new double[2];int top=-1;String forkH="",forkLogits="";
        int nPatches=0;
        for(int path=0;path<2;path++){
            String word=path==0?" clapper.":" cradle.";
            int[] combined=model.tokenizer().encode(input.prompt+input.opening,false,true);
            int[] suffix=suffix(combined,model.tokenizer().encode(input.prompt+input.opening+word,false,true));
            try(var s=model.openSession(PACKED)){
                Tap32.reset();
                boolean inject=arm.equals("swap")||arm.equals("sham");
                if(inject){
                    Tap32.patchStage=stage;
                    Tap32.patchRow=landmark.equals("delimiter")?input.end+1:input.input.length-1;
                    Tap32.patch=Files.readAllBytes(out.resolve("states").resolve(donor.name).resolve(landmark+"-"+stage+".f16"));
                }
                float[] logits=s.prefill(input.input);
                need(Tap32.writes==(inject?1:0),"Patch write count");nPatches+=Tap32.writes;
                Tap32.reset();
                for(int id:input.pre)logits=s.decode(id);
                for(int k=0;k<suffix.length;k++){
                    float[] h=tap.read();
                    if(k==0){
                        String hash=Step28.hashFloats(h);
                        if(path==1)need(forkH.equals(hash),"Fork hidden changed across paths");
                        forkH=hash;
                    }
                    adapter.apply(logits,h);var d=Step28.Dist.of(logits);double logp=logits[suffix[k]]-d.logZ();
                    if(k==0) {
                        String hash=Step28.hashFloats(logits);
                        if(path==1)need(forkLogits.equals(hash),"Fork logits changed across paths");
                        forkLogits=hash;first[path]=logp;top=d.top();
                    }
                    objects[path]+=logp;
                    if(k+1<suffix.length)logits=s.decode(suffix[k]);
                }
            }finally{Tap32.reset();}
        }
        results.println("{\"input\":"+q(input.name)+",\"donor\":"+q(donor.name)+",\"arm\":"+q(arm)+",\"stage\":"+stage+",\"landmark\":"+q(landmark)+",\"top\":"+top+",\"top_piece\":"+q(model.tokenizer().decode(new int[]{top},false))+",\"first_logp\":"+Arrays.toString(first)+",\"full_logp\":"+Arrays.toString(objects)+",\"fork_hidden\":"+q(forkH)+",\"fork_logits\":"+q(forkLogits)+",\"writes\":"+nPatches+"}");
    }
    public static void main(String[] args)throws Exception{
        Path file=Path.of(args[1]),out=Path.of(args[3]);Files.createDirectories(out);
        var tok=LlamaTokenizer.load(file);
        List<Job> jobs=jobs(tok,Path.of(args[2]));
        if(args[0].equals("plan")){
            try(var f=new PrintWriter(Files.newBufferedWriter(out.resolve("tokenization.jsonl")))){
                for(Job j:jobs)f.println(j.metadata(tok));
            }return;
        }
        try(var model=LlamaModel.open(file,512,PACKED)){
            var tap=new Step28.HiddenTap(model);
            if(args[0].equals("trace")){
                try(var f=new PrintWriter(Files.newBufferedWriter(out.resolve("fork-hashes.jsonl")))){
                    for(Job j:jobs)trace(model,tap,out,j,f);
                }
            }else{
                need(args[0].equals("patch"),"Unknown arm");
                int stage=Integer.parseInt(args[4]);String landmark=args[5];
                var head=Adapter.load(Path.of(args[6]));need(head.updates==96,"Wrong read-only head");
                try(var f=new PrintWriter(Files.newBufferedWriter(out.resolve("patch.jsonl")))){
                    for(String wording:List.of("teaching","clear1","no_list")){
                        List<Job> matched=jobs.stream().filter(j->j.wording.equals(wording)&&j.kind.equals("record")&&j.pair.equals("bell")).toList();
                        need(matched.size()==2,"Incomplete sibling pair");
                        for(Job j:matched){Job other=matched.get(j==matched.get(0)?1:0);
                            for(String arm:List.of("reference","sham","swap","full_input_swap"))
                                patch(model,tap,head,out,arm.equals("full_input_swap")?other:j,
                                      arm.equals("sham")||arm.equals("reference")?j:other,arm,stage,landmark,f);
                        }
                    }
                }
            }
        }
    }
}

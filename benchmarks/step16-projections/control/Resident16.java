package org.dynamisengine.nn.inference.llama31metal;
import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.util.*;
import java.security.MessageDigest;

public final class Resident16 {
    static final int DEPTH=4096,N=128,V=128256;
    static byte[] bytes(float[] x) {
        var b=ByteBuffer.allocate(x.length*4).order(ByteOrder.LITTLE_ENDIAN);
        b.asFloatBuffer().put(x);return b.array();
    }
    static String hash(byte[] x) throws Exception {
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(x));
    }
    public static void main(String[] args) throws Exception {
        Path out=Path.of(args[2]),ref=Path.of(args[3]);
        List<String> csv=Files.readAllLines(Path.of(args[1]));
        int[] ids=new int[csv.size()-1];
        for(int i=0;i<ids.length;i++) {
            String[] t=csv.get(i+1).split(",");
            if(Integer.parseInt(t[0])!=i) throw new IllegalArgumentException("position");
            ids[i]=Integer.parseInt(t[1]);
        }
        if(ids.length!=DEPTH+N)throw new IllegalStateException("fixture");
        String[] expected=new String[N+1];
        for(int i=0;i<=N;i++)expected[i]=hash(Files.readAllBytes(ref.resolve("logits-"+(DEPTH-1+i)+".f32")));
        var audit=out.resolve("hashes.csv");
        Files.writeString(audit,"route,position,sha256,original_sha256,matched\n");
        try(var model=LlamaModel.open(Path.of(args[0]),ids.length,LlamaModel.PrefillPrecision.ALLOW_FP16_AT_512);
            var reader=new BufferedReader(new InputStreamReader(System.in))) {
            if(model.reconstructionWeightCount()!=224)throw new IllegalStateException("weights");
            // Exercise each active candidate family during a real 512-token request before restoring the resident 4K prefix.
            String[] controls={"cfg_0_0_0_0",args[4],args[4],"cfg_0_0_0_0"};
            if(args[5].equals("2"))controls=new String[]{args[4],"cfg_0_0_0_0","cfg_0_0_0_0",args[4]};
            var prompt=Arrays.copyOf(ids,512);
            String common=null;
            try(var ps=Files.newBufferedWriter(out.resolve("prefill.csv"))){
                ps.write("order,route,ns,sha256,dispatches\n");
                try(var cold=model.session()){cold.prefill(prompt);}
                for(int i=0;i<controls.length;i++)try(var ss=model.session()) {
                    Routes16.set(controls[i]);Arrays.fill(Routes16.counts,0);Routes16.audit=true;
                    long tick=System.nanoTime();var result=ss.prefill(prompt);long wall=System.nanoTime()-tick;Routes16.audit=false;
                    String got=hash(bytes(result));
                    if(common!=null && !got.equals(common) || Arrays.stream(Routes16.counts).sum()!=0)throw new IllegalStateException("prefill diverged");
                    common=got;ps.write((i+1)+","+controls[i]+","+wall+","+got+",0\n");
                }
            }
            Routes16.set("cfg_0_0_0_0");
            try(var session=model.session()){
                String prefix=hash(bytes(session.prefill(Arrays.copyOf(ids,DEPTH))));
                if(!prefix.equals(expected[0]))throw new IllegalStateException("prefix mismatch");
                String cfg="cfg_0_0_0_0";System.out.println("ready");
                for(String cmd; (cmd=reader.readLine())!=null && !cmd.equals("quit");){
                    if(cmd.startsWith("cfg_")){Routes16.set(cmd);cfg=cmd;System.out.println("result "+cmd);continue;}
                    if(!Set.of("capture","bench","warm").contains(cmd))throw new IllegalArgumentException(cmd);
                    session.truncate(DEPTH);
                    boolean capture=cmd.equals("capture");StringBuilder hashes=new StringBuilder();
                    if(capture)hashes.append(cfg+","+(DEPTH-1)+","+prefix+","+expected[0]+",true\n");
                    long[] times=new long[N];boolean exact=true;Arrays.fill(Routes16.counts,0);Routes16.audit=capture;
                    long begin=System.nanoTime();
                    for(int i=0;i<N;i++){
                        long start=System.nanoTime();float[] x=session.decode(ids[DEPTH+i]);times[i]=System.nanoTime()-start;
                        if(x.length!=V || !Float.isFinite(x[0]))throw new IllegalStateException("full logits");
                        if(capture){String got=hash(bytes(x));exact &=got.equals(expected[i+1]);hashes.append(cfg+","+(DEPTH+i)+","+got+","+expected[i+1]+","+got.equals(expected[i+1])+"\n");}
                    }
                    long elapsed=System.nanoTime()-begin;Routes16.audit=false;
                    if(capture){
                        Files.writeString(audit,hashes,StandardOpenOption.APPEND);
                        int[] wanted={Routes16.q?32*N:0,Routes16.o?32*N:0,Routes16.d4!=0?16*N:0,Routes16.d6!=0?16*N:0};
                        Files.writeString(out.resolve("routes.txt"),cfg+" "+Arrays.toString(Routes16.counts)+" exact="+exact+"\n",StandardOpenOption.CREATE,StandardOpenOption.APPEND);
                        if(!Arrays.equals(wanted,Routes16.counts)|| !exact)throw new IllegalStateException("route or hash mismatch: "+cfg);
                    }
                    if(session.position()!=DEPTH+N)throw new IllegalStateException("suffix");
                    var reply=new StringBuilder("result ").append(cmd).append(' ').append(elapsed);
                    for(long ns:times)reply.append(' ').append(ns);System.out.println(reply);
                }
            }
        }
    }
}

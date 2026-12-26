package org.dynamisengine.nn.inference.llama31metal;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

public final class PublicCapture {
    static void fp32(Path path, float[] x) throws Exception {
        var b=ByteBuffer.allocate(4*x.length).order(ByteOrder.LITTLE_ENDIAN);
        b.asFloatBuffer().put(x); Files.write(path,b.array());
    }
    static int[] ids(Path path) throws Exception {
        List<String> rows=Files.readAllLines(path);
        if (!rows.getFirst().equals("position,input_token")) throw new IllegalArgumentException("token header");
        int[] ids=new int[rows.size()-1];
        for(int i=0;i<ids.length;i++) {
            String[] x=rows.get(i+1).split(",");
            if (Integer.parseInt(x[0])!=i) throw new IllegalArgumentException("token order");
            ids[i]=Integer.parseInt(x[1]);
        }
        if (ids.length!=576 || ids[0]!=128000) throw new IllegalArgumentException("fixture length or BOS");
        return ids;
    }
    public static void main(String[] a) throws Exception {
        String fd=System.getenv("DYNAMISGPU_BENCHMARK_LOCK_FD");
        if(fd==null || !Files.exists(Path.of("/dev/fd",fd))) throw new IllegalStateException("GPU lock");
        Path model=Path.of(a[0]), ref=Path.of(a[1]), out=Path.of(a[2]);
        for (var precision:LlamaModel.PrefillPrecision.values()) {
            String arm=precision==LlamaModel.PrefillPrecision.PACKED?"packed":"direct";
            try(var loaded=LlamaModel.open(model,576,precision)) {
                System.out.println(arm+" loaded eligible="+loaded.reconstructionWeightCount());
                if (loaded.reconstructionWeightCount()!=(arm.equals("packed")?0:224)) throw new AssertionError("precision");
                for(String doc:Arrays.copyOfRange(a,3,a.length)) {
                    Path here=ref.resolve(doc), dest=Files.createDirectories(out.resolve(doc).resolve(arm));
                    var ids=ids(here.resolve("tokens.csv"));
                    var checks=Files.readAllLines(here.resolve("logits.csv")).stream().skip(1)
                        .mapToInt(s->Integer.parseInt(s.substring(0,s.indexOf(',')))).toArray();
                    int[] pre=Arrays.stream(checks).filter(x->x<512).toArray();
                    try(var seq=loaded.session()) {
                        var got=seq.append(Arrays.copyOf(ids,512),pre);
                        for(int j=0;j<pre.length;j++) fp32(dest.resolve("logits-"+pre[j]+".f32"),got[j]);
                        for(int i=512;i<ids.length;i++) {
                            var x=seq.decode(ids[i]);
                            if(Arrays.binarySearch(checks,i)>=0) fp32(dest.resolve("logits-"+i+".f32"),x);
                        }
                        if(seq.position()!=576) throw new IllegalStateException("KV progress");
                    }
                    Files.copy(here.resolve("tokens.csv"),dest.resolve("tokens.csv"));
                    System.out.println("checked capture "+doc+" "+arm+" "+checks.length);
                }
            }
        }
    }
}

package org.dynamisengine.nn.inference.llama31metal;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import org.dynamisengine.gpu.metal.MetalProvider;

/** Controlled observations and native prefix-state substitutions in an otherwise ordinary packed prefill. */
public final class LayerCapture {
    static byte[] half(byte[] raw) {
        if(raw.length%2048!=0) throw new IllegalArgumentException("replacement shape");
        var src=ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        var dst=ByteBuffer.allocate(raw.length/2).order(ByteOrder.LITTLE_ENDIAN);
        while(src.hasRemaining())dst.putShort(Float.floatToFloat16(src.get()));
        return dst.array();
    }
    public static void main(String[] a) throws Exception {
        String fd=System.getenv("DYNAMISGPU_BENCHMARK_LOCK_FD");
        if(fd==null || !Files.exists(Path.of("/dev/fd",fd)))throw new IllegalStateException("lock");
        Path model=Path.of(a[0]), ref=Path.of(a[1]), out=Path.of(a[2]);
        Path nativeRoot=a.length>3?Path.of(a[3]):null;
        var adapter=new MetalProvider().adapters().stream().filter(x->x.name().equals("Apple M4 Max")).findFirst().orElseThrow();
        try(var file=Gguf.open(model);var device=adapter.open();var g=new MetalGraph(device,file,576,false)) {
            Files.createDirectories(out);
            PublicCapture.fp32(out.resolve("output_norm.f32"),file.floats("output_norm.weight"));
            Files.writeString(out.resolve("epsilon.txt"),Double.toString(file.decimal("llama.attention.layer_norm_rms_epsilon")));
            for(String doc:List.of("legal","technical")){
                int target=doc.equals("legal")?388:102;
                int[] ids=Arrays.copyOf(PublicCapture.ids(ref.resolve(doc).resolve("tokens.csv")),512);
                int[] rows={63,target};
                List<String> modes=nativeRoot==null?List.of("ordinary","trace"):Arrays.asList(Arrays.copyOfRange(a,4,a.length));
                for(String mode:modes) {
                    Path dir=Files.createDirectories(out.resolve(doc).resolve(mode));
                    Trace.path=mode.equals("trace")?dir:null;Trace.observed=rows;Trace.replacement=null;Trace.boundary=-2;Trace.patchRole="l_out";
                    if(!mode.equals("ordinary") && !mode.equals("trace")) {
                        String role=mode.startsWith("L")?"l_out-"+mode.substring(1):mode;
                        int hyphen=role.lastIndexOf('-');
                        Trace.boundary=Integer.parseInt(role.substring(hyphen+1));Trace.patchRole=role.substring(0,hyphen);
                        Trace.replacement=half(Files.readAllBytes(nativeRoot.resolve(doc).resolve("trace").resolve("prefix."+role+".f32")));
                    }
                    try(var seq=g.sequence()) {
                        var result=g.append(seq,ids,0,ids.length,rows);
                        if(seq.tokens()!=512)throw new IllegalStateException("KV position after prefix");
                        for(int j=0;j<rows.length;j++)PublicCapture.fp32(dir.resolve("logits-"+rows[j]+".f32"),result[j]);
                    }
                    Trace.path=null;Trace.replacement=null;
                    System.out.println(doc+" "+mode+" complete");
                }
            }
        }
    }
}

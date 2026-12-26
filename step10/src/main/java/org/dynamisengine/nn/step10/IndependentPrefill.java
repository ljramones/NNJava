package org.dynamisengine.nn.step10;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.dynamisengine.gpu.metal.MetalProvider;

/** Drives ordinary synchronous prefill and a 64-token teacher-forced continuation. */
public final class IndependentPrefill {
    private static final int PREFIX = 512, TOTAL = 576;
    private static final List<String> DOCS = List.of("narrative", "legal", "technical");
    private final LlamaMetal model;
    private final Path source;
    private final Path output;
    private final float[] host = new float[LlamaMetal.VOCAB];

    private IndependentPrefill(LlamaMetal model, Path source, Path output) {
        this.model = model;
        this.source = source;
        this.output = output;
    }

    private record Fixture(int[] ids, int[] positions) {}

    private Fixture fixture(String doc) throws Exception {
        if (!DOCS.contains(doc)) throw new IllegalArgumentException("Unknown document");
        var tokens = Files.readAllLines(source.resolve(doc).resolve("tokens.csv"));
        if (tokens.size() != TOTAL+1 || !tokens.getFirst().equals("position,input_token"))
            throw new IllegalArgumentException("Token fixture");
        int[] ids = new int[TOTAL];
        for (int p=0; p<TOTAL; p++) {
            var parts = tokens.get(p+1).split(",", -1);
            if (parts.length!=2 || Integer.parseInt(parts[0])!=p) throw new IllegalArgumentException("Token order");
            ids[p] = Integer.parseInt(parts[1]);
            if (ids[p]<0 || ids[p]>=LlamaMetal.VOCAB) throw new IllegalArgumentException("Token range");
        }
        if (ids[0]!=128000) throw new IllegalArgumentException("Expected BOS");
        var retained = Files.readAllLines(source.resolve(doc).resolve("logits.csv"));
        int[] positions = retained.stream().skip(1).mapToInt(line -> Integer.parseInt(line.substring(0,line.indexOf(',')))).toArray();
        if (positions.length==0 || positions.length>15 || positions[0]!=0 || positions[positions.length-1]!=TOTAL-1)
            throw new IllegalArgumentException("Sealed positions");
        for (int i=1; i<positions.length; i++) if (positions[i]<=positions[i-1]) throw new IllegalArgumentException("Position order");
        return new Fixture(ids,positions);
    }

    private void select(String route) {
        if (!route.equals("packed") && !route.equals("direct")) throw new IllegalArgumentException("Unknown prefill route");
        boolean direct = route.equals("direct");
        if (model.prefillReconstruction(direct)!=(direct?224:0)) throw new IllegalStateException("Route qualification failed");
    }

    private void consume(byte[] raw) {
        if (raw.length!=host.length*Float.BYTES) throw new IllegalStateException("Missing full host logits");
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(host);
        if (!Float.isFinite(host[0])) throw new IllegalStateException("Invalid logits");
    }

    private void capture(String doc, String route) throws Exception {
        select(route);
        var fix = fixture(doc);
        var dest = Files.createDirectories(output.resolve(doc)).resolve(route);
        Files.createDirectory(dest);
        var consumed = new ArrayList<String>(); consumed.add("position,input_token");
        try (var seq=model.sequence()) {
            for (int first=0; first<TOTAL;) {
                int count = first==0 ? PREFIX : 1;
                int start = first, end = first+count;
                int[] wanted = Arrays.stream(fix.positions()).filter(p->p>=start && p<end).toArray();
                boolean keep = wanted.length>0;
                int[] positions = keep ? wanted : new int[]{end-1};
                if (positions[positions.length-1]!=end-1) throw new IllegalStateException("Missing terminal output");
                var result = model.append(seq,fix.ids(),start,count,positions,false);
                if (seq.tokens()!=end || result.logits().length!=positions.length) throw new IllegalStateException("KV/logits coverage");
                for (int j=0; j<positions.length; j++) {
                    byte[] raw = result.logits()[j];
                    consume(raw);
                    if (keep) Files.write(dest.resolve("logits-"+positions[j]+".f32"),raw);
                }
                for (int p=start; p<end; p++) consumed.add(p+","+fix.ids()[p]);
                first=end;
            }
        }
        Files.write(dest.resolve("tokens.csv"),consumed,StandardCharsets.US_ASCII);
    }

    private long once(String doc, String route) throws Exception {
        select(route);
        var fix=fixture(doc);
        try (var seq=model.sequence()) {
            long start=System.nanoTime();
            var result=model.append(seq,fix.ids(),0,PREFIX,new int[]{PREFIX-1},false);
            consume(result.logits()[0]);
            long elapsed=System.nanoTime()-start;
            if (seq.tokens()!=PREFIX) throw new IllegalStateException("Prefix incomplete");
            return elapsed;
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length!=3) throw new IllegalArgumentException("GGUF REFERENCE OUT");
        String fd = System.getenv("DYNAMISGPU_BENCHMARK_LOCK_FD");
        if (fd==null || !fd.matches("[0-9]+") || !Files.exists(Path.of("/dev/fd",fd))) throw new IllegalStateException("GPU lock missing");
        var adapter=new MetalProvider().adapters().stream().filter(a->a.name().contains("M4 Max")).findFirst().orElseThrow();
        try (var gguf=Gguf.open(Path.of(args[0])); var gpu=adapter.open(); var model=new LlamaMetal(gpu,gguf,TOTAL);
             var reader=new BufferedReader(new InputStreamReader(System.in,StandardCharsets.US_ASCII))) {
            var server=new IndependentPrefill(model,Path.of(args[1]),Path.of(args[2]));
            System.out.println("ready"); System.out.flush();
            for (String cmd; (cmd=reader.readLine())!=null && !cmd.equals("quit");) {
                String[] parts=cmd.split(" ",-1);
                if (parts.length!=3) throw new IllegalArgumentException("command document route");
                if (parts[0].equals("capture")) {
                    server.capture(parts[1],parts[2]);
                    System.out.println("result "+cmd);
                } else if (parts[0].equals("bench")) {
                    System.out.println("result "+cmd+" "+server.once(parts[1],parts[2]));
                } else throw new IllegalArgumentException("Unknown command");
                System.out.flush();
            }
        }
    }
}

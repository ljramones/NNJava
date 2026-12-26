package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.*;
import java.util.Arrays;
import java.util.List;

/** Forward the same prefix in one-row calls to distinguish prefill batch kernels from the shared model. */
public final class ChunkCapture {
    public static void main(String[] args) throws Exception {
        String fd=System.getenv("DYNAMISGPU_BENCHMARK_LOCK_FD");
        if(fd==null || !Files.exists(Path.of("/dev/fd",fd)))throw new IllegalStateException("lock");
        var model=Path.of(args[0]);var ref=Path.of(args[1]);var out=Path.of(args[2]);
        try (var m=LlamaModel.open(model,576,LlamaModel.PrefillPrecision.PACKED)) {
            for(String doc:List.of("legal","technical")) {
                int end=doc.equals("legal")?388:102;
                var ids=PublicCapture.ids(ref.resolve(doc).resolve("tokens.csv"));var dir=Files.createDirectories(out.resolve(doc));
                try(var session=m.session()) {
                    for(int i=0;i<=end;i++) {
                        var logits=session.decode(ids[i]);
                        if(i==63 || i==end)PublicCapture.fp32(dir.resolve("logits-"+i+".f32"),logits);
                    }
                    if(session.position()!=end+1)throw new IllegalStateException("KV progress");
                }
            }
        }
    }
}

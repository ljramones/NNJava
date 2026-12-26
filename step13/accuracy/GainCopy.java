package org.dynamisengine.nn.inference.llama31metal;
import java.nio.file.Path;
public final class GainCopy {
    public static void main(String[] args) throws Exception {
        try(var f=Gguf.open(Path.of(args[0]))) {
            PublicCapture.fp32(Path.of(args[1]),f.floats("output_norm.weight"));
        }
    }
}

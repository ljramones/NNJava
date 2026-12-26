package org.dynamisengine.nn.inference.llama31metal;

import java.lang.instrument.*;
import java.nio.file.*;
import org.dynamisengine.gpu.api.compute.GpuSubmission;

public final class Phase14 {
    private static Instrumentation inst;
    private static final long[] times = new long[9];
    public static void premain(String options, Instrumentation i) { inst = i; }
    public static void activate(Path graph) throws Exception {
        inst.redefineClasses(new ClassDefinition(Class.forName("org.dynamisengine.nn.inference.llama31metal.MetalGraph"),Files.readAllBytes(graph)));
    }
    public static void mark(int index) { times[index] = System.nanoTime(); }
    public static void gpu(GpuSubmission submission) { times[8] = submission.gpuTime().orElseThrow().toNanos(); }
    public static void snapshot(long[] target) { System.arraycopy(times, 0, target, 0, times.length); }
}

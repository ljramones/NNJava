package org.dynamisengine.nn.inference.llama31metal;

import java.lang.instrument.ClassDefinition;
import java.lang.instrument.Instrumentation;
import java.nio.file.*;
import java.util.ArrayList;
import org.dynamisengine.gpu.api.compute.*;

/** Released model bytecode runs throughout ordinary timing. Redefinition adds two observation hooks after that timing ends. */
public final class ContextTrace {
    private static Instrumentation instrumentation;
    private static boolean recording;
    private static final ArrayList<String> rows=new ArrayList<>();
    private static Path destination;
    private static int trial, position;
    public static void premain(String args, Instrumentation agent) { instrumentation=agent; }
    public static void activate(Path bytecode) throws Exception {
        if (!instrumentation.isRedefineClassesSupported()) throw new IllegalStateException("JVM instrumentation unavailable");
        instrumentation.redefineClasses(new ClassDefinition(Class.forName("org.dynamisengine.nn.inference.llama31metal.MetalGraph"),Files.readAllBytes(bytecode)));
    }
    public static void begin(Path out,int trialNumber,int pos) {
        recording=true; rows.clear();trial=trialNumber;position=pos;destination=out.resolve("trace.csv");
    }
    static void encode(GpuCommandEncoder encoder) { if(recording) encoder.profile(); }
    static void completed(GpuSubmission submission) {
        if (!recording) return;
        var timings=submission.dispatchTimings();
        long fused=timings.stream().filter(t->t.label().equals("qgemm.skinny.q4k.fused-up-gate")).count();
        if(fused!=32) throw new IllegalStateException("Expected 32 fused FFN dispatches; got "+fused);
        long span=submission.gpuTime().orElseThrow().toNanos();
        for(var timing:timings) rows.add(trial+","+position+","+timing.dispatch()+","+timing.label()+","+timing.time().toNanos()+","+span);
    }
    public static void finish() throws Exception {
        recording=false;
        if(rows.isEmpty()) throw new IllegalStateException("Missing dispatch timings");
        if(!Files.exists(destination)) rows.addFirst("trial,position,dispatch,label,dispatch_ns,submission_ns");
        Files.write(destination,rows,StandardOpenOption.CREATE,StandardOpenOption.APPEND);
    }
}

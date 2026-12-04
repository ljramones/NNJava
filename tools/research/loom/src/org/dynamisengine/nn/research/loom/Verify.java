package org.dynamisengine.nn.research.loom;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/** Full-vector, cache-boundary and fork tests on the real released weights. */
public final class Verify {
    private final Path out;
    private final int[] ids;
    private final StringBuilder timing=new StringBuilder("operation,tokens,host_ms,cache_bytes\n");
    private Verify(Path out,Path oracle) throws IOException {
        this.out=out;
        ids=Files.readAllLines(oracle.resolve("ids.txt")).stream().mapToInt(Integer::parseInt).toArray();
        if(ids.length!=2048)throw new AssertionError();
    }
    private void save(String name,float[] x) {
        try {
            ByteBuffer b=ByteBuffer.allocate(x.length*4).order(ByteOrder.LITTLE_ENDIAN);
            b.asFloatBuffer().put(x);
            Files.write(out.resolve(name+".f32"),b.array());
        } catch(IOException e) {throw new UncheckedIOException(e);}
    }
    private float[] segment(LoomReference.Session session,int first,int end,String name,int...positions) {
        long start=System.nanoTime();
        float[] result=session.append(Arrays.copyOfRange(ids,first,end),positions);
        timing.append("%s,%d,%.6f,%d%n".formatted(name,end-first,(System.nanoTime()-start)/1e6,session.logicalCacheBytes()));
        return result;
    }
    private static void verifyOwnership(LoomReference model) {
        try (var session=model.newSession()) {
            var failure=new java.util.concurrent.atomic.AtomicReference<Throwable>();
            Thread foreign=Thread.ofPlatform().start(()->{
                Runnable[] actions={model::newSession,model::close,session::close,session::fork,
                        ()->session.append(new int[]{1},0),session::position};
                for (Runnable action:actions) {
                    try { action.run();failure.set(new AssertionError("Accepted a cross-thread reference operation"));return; }
                    catch(IllegalStateException expected) { /* Rejected before native tensor access. */ }
                    catch(Throwable other) {failure.set(other);return;}
                }
            });
            try {foreign.join();} catch(InterruptedException e) {
                Thread.currentThread().interrupt();throw new IllegalStateException(e);
            }
            if(failure.get()!=null || session.position()!=0) throw new AssertionError("Ownership check failed",failure.get());
        }
    }
    private void run(LoomReference model,boolean timeFullReplay) throws IOException {
        verifyOwnership(model);
        try(var s=model.newSession()) {
            save("short",s.append(Arrays.copyOf(ids,5),new int[]{0,1,2,3,4},this::save));
            if(s.position()!=5)throw new AssertionError();
        }
        try(var s=model.newSession()) {
            save("position0",segment(s,0,1,"first",0));
            segment(s,1,3,"partial1");
            try(var alt=s.fork()) {
                save("chunk",segment(s,3,5,"partial2",0,1));
                save("fork",alt.append(new int[]{ids[3],ids[5]},1));
            }
            if(s.position()!=5)throw new AssertionError("sibling changed parent");
            save("parent_after_fork",segment(s,5,6,"resume_after_sibling",0));
        }
        try(var s=model.newSession()) {
            save("long",segment(s,0,2048,"prefill",0,31,127,1023,2046,2047));
            validateFull(s);
        }
        try(var s=model.newSession()) {
            // Four uneven chunks check cache age/previous-position shift well beyond short fixtures.
            save("chunkHead",segment(s,0,128,"chunk1",0,31,127));
            save("chunkMiddle",segment(s,128,1024,"chunk2",895));
            save("chunkLate",segment(s,1024,2047,"chunk3",1022));
            try(var branch=s.fork()) {
                save("chunkEnd",segment(s,2047,2048,"last_append",0));
                save("unchangedFork",segment(branch,2047,2048,"fork_resume",0));
                validateFull(s);validateFull(branch);
            }
        }
        if (timeFullReplay) {
            // An exactness-sensitive client can retain IDs and rebuild in a new session.
            // Freeze the same selected rows to keep both the prefix and head geometries equal.
            try (var rebuilt=model.newSession()) {
                save("on_demand_full_replay",segment(rebuilt,0,2048,"explicit_full_replay",0,31,127,1023,2046,2047));
            }
        }
        Files.writeString(out.resolve("timing.csv"),timing);
    }
    private void validateFull(LoomReference.Session s) {
        if(s.position()!=2048)throw new AssertionError();
        try {s.append(new int[]{3},0);throw new AssertionError("accepted position 2049");}
        catch(IllegalArgumentException expected) {if(s.position()!=2048)throw new AssertionError();}
    }
    private static long temporary(Arena a,short[] values,boolean mps,int width) {
        MemorySegment s=a.allocateFrom(ValueLayout.JAVA_SHORT,values);
        return Ops.weight(s.address(),new long[]{3,1,width},mps);
    }
    private static void strictMask(boolean mps) {
        try(Arena a=Arena.ofConfined()) {
            short[] base=new short[3*80];
            Arrays.fill(base,0,80,(short)0x3f80); Arrays.fill(base,80,160,(short)0x4040);
            Arrays.fill(base,160,240,(short)0x40e0);
            long q=temporary(a,new short[3*100],mps,100);
            long k=temporary(a,new short[3*100],mps,100);
            long v=temporary(a,base,mps,80);
            try {
                long z=Ops.attention(q,k,v,0);
                try {
                    var x=Ops.floats(z);
                    for(int i=0;i<x.length;i++) if(x[i]!=(i<80?0.0f:i<160?1.0f:2.0f))throw new AssertionError("strict mask "+i);
                } finally {Ops.free(z);}
            } finally {Ops.free(q);Ops.free(k);Ops.free(v);}
        }
    }
    public static void main(String[] args) throws Exception {
        boolean mps=args[0].equals("mps");
        Ops.threads(8);Ops.trackStorage();strictMask(mps);
        var v=new Verify(Path.of(args[1]),Path.of(args[2]));
        try(var m=new LoomReference(Path.of(args[3]).resolve("model.safetensors"),mps)) {v.run(m,mps);}
        long[] peak=Ops.peaks();
        if(peak[0]!=0 || peak[1]!=0)throw new AssertionError("Leaked tracked tensor storage");
        Files.writeString(Path.of(args[1],"memory.csv"),"current_nonweights,current_cache,peak_nonweights,peak_cache,peak_noncache\n"
                +"%d,%d,%d,%d,%d%n".formatted(peak[0],peak[1],peak[2],peak[3],peak[4]));
        System.out.println("Completed Java "+args[0]+" graph and all cache boundary operations.");
    }
}

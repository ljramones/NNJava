package org.dynamisengine.nn.inference.llama31metal;

import java.nio.file.*;
import java.util.*;
import java.io.*;
import org.dynamisengine.gpu.api.compute.*;

/** Single-threaded harness hook; each read is charged to the existing checked graph submission. */
public final class Tap32 {
    private Tap32() {}
    public static Path directory;
    public static final Map<String,Integer> rows = new LinkedHashMap<>();
    public static final Set<Integer> stages = Set.of(0,1,2,4,8,16,24,31,32);
    private static final Map<String,GpuReadback> reads = new LinkedHashMap<>();
    public static int patchStage = -1, patchRow = -1, writes;
    public static byte[] patch;
    public static void state(GpuCommandEncoder e, GpuBuffer b, int stage) {
        if (stage == patchStage && patchRow>=0 && patch!=null) {
            try (var slice=b.slice(8192L*patchRow,8192)) {e.upload(slice,patch);writes++;}
        }
        if (directory==null || !stages.contains(stage)) return;
        for(var row:rows.entrySet()) {
            try(var slice=b.slice(8192L*row.getValue(),8192)) {
                reads.put(row.getKey()+"-"+stage,e.download(slice));
            }
        }
    }
    static void normalized(GpuCommandEncoder e,GpuBuffer norm,String name){
        try(var row=norm.slice(0,8192)){reads.put(name+"-norm",e.download(row));}
    }
    public static void flush(){
        try{
            for(var entry:reads.entrySet())Files.write(directory.resolve(entry.getKey()+".f16"),entry.getValue().bytes());
        }catch(IOException ex){throw new UncheckedIOException(ex);}
        finally{reads.clear();}
    }
    public static void reset(){directory=null;rows.clear();reads.clear();patchStage=-1;patchRow=-1;patch=null;writes=0;}
}

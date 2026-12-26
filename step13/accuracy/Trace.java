package org.dynamisengine.nn.inference.llama31metal;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import org.dynamisengine.gpu.api.compute.*;

final class Trace {
    static Path path;
    static int[] observed;
    static byte[] replacement;
    static int boundary=-2;
    static String patchRole="l_out";
    static final java.util.Set<String> full=java.util.Set.copyOf(java.util.Arrays.asList(System.getenv().getOrDefault("STEP13_NN_FULL","").split(",")));
    static final Map<String,GpuReadback> reads=new LinkedHashMap<>();
    static void tap(GpuCommandEncoder e,GpuBuffer data,int layer,String role,int width,int count) {
        if(replacement!=null && layer==boundary && role.equals(patchRole)) {
            if(replacement.length!=2L*width*count)throw new AssertionError("unexpected injected shape");
            try(var view=data.slice(0,replacement.length)) { e.upload(view,replacement); }
        }
        if(path==null) return;
        String stage=role+(layer<0?"":"-"+layer);
        if(full.contains(stage)){
            try(var view=data.slice(0,2L*count*width)) {
                if(reads.put("prefix."+stage+".f16",e.download(view))!=null)throw new AssertionError(stage);
            }
        }
        for(int row:observed) {
            if(row>=count) throw new AssertionError("invalid observed row");
            String file=row+"."+role+(layer<0?"":"-"+layer)+".f16";
            try(var view=data.slice(2L*width*row,2L*width)) {
                if(reads.put(file,e.download(view))!=null) throw new AssertionError(file);
            }
        }
    }
    static void one(GpuCommandEncoder e,GpuBuffer data,int row,String role,int width) {
        if(path==null)return;
        try(var view=data.slice(0,2L*width)) {
            if(reads.put(row+"."+role+".f16",e.download(view))!=null)throw new AssertionError(role);
        }
    }
    static void finish() {
        if(path==null)return;
        try {for(var entry:reads.entrySet())Files.write(path.resolve(entry.getKey()),entry.getValue().bytes());}
        catch(IOException ex){throw new UncheckedIOException(ex);}
        reads.clear();
    }
}

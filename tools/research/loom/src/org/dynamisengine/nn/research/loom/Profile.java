package org.dynamisengine.nn.research.loom;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HexFormat;

/** Readback and token transfer in timer; hashing and metrics outside each token. */
public final class Profile {
    public static void main(String[] args) throws Exception {
        int[] ids=Files.readAllLines(Path.of(args[1])).stream().mapToInt(Integer::parseInt).toArray();
        StringBuilder rows=new StringBuilder("depth,offset,ms,mps_allocated,driver_allocated,sha256\n");
        StringBuilder stages=new StringBuilder("workload,layer,completed,synchronized_ms,current_allocated,driver_allocated\n");
        Ops.threads(8);
        try(var model=new LoomReference(Path.of(args[2],"model.safetensors"),true)) {
            try(var warm=model.newSession()) {warm.append(Arrays.copyOf(ids,3),2);}
            for(int depth : new int[]{128,2040}) {
                try(var s=model.newSession()) {
                    int extra=depth==128?16:8;
                    for(int i=0;i<=extra;i++) {
                        long start=System.nanoTime();
                        float[] y=i==0?s.append(Arrays.copyOf(ids,depth),depth-1):s.append(new int[]{ids[depth+i-1]},0);
                        double ms=(System.nanoTime()-start)/1e6;
                        var b=ByteBuffer.allocate(y.length*4).order(ByteOrder.LITTLE_ENDIAN);
                        b.asFloatBuffer().put(y);
                        String hash=HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(b.array()));
                        rows.append("%d,%d,%.6f,%d,%d,%s%n".formatted(depth,i,ms,Ops.allocated(false),Ops.allocated(true),hash));
                    }
                }
            }
            // Diagnostic fences alter timing and are separate from ordinary throughput trials.
            try(var s=model.newSession()) {
                long[] last={0};String[] workload={"prefill128"};
                s.stageObserver=(layer,stage)->{
                    Ops.sync();
                    long now=System.nanoTime();
                    if(!stage.equals("start")) stages.append("%s,%d,%s,%.6f,%d,%d%n".formatted(
                            workload[0],layer,stage,(now-last[0])/1e6,Ops.allocated(false),Ops.allocated(true)));
                    last[0]=System.nanoTime();
                };
                s.append(Arrays.copyOf(ids,128),127);
                workload[0]="decode129";
                s.append(new int[]{ids[128]},0);
            }
        }
        Files.writeString(Path.of(args[0]),rows);
        Files.writeString(Path.of(args[0]+".stages.csv"),stages);
    }
}

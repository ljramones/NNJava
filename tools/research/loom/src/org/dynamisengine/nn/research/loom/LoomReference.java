package org.dynamisengine.nn.research.loom;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;
import org.dynamisengine.nn.formats.Safetensors;
import org.dynamisengine.nn.formats.TensorFile;
import org.dynamisengine.nn.formats.TensorType;

/**
 * Inference reference for the released LoomPythia-2.8B schema. One thread owns a model and its
 * sessions. Weights stay mapped on CPU; on MPS ATen owns a device copy. The adapter explicitly
 * implements the full graph in Java and exposes independently forkable per-user caches.
 */
public final class LoomReference implements AutoCloseable {
    static final int WIDTH=2560, HEADS=32, CONTENT=80, SLOTS=64, ROTARY=20, LAYERS=32, CONTEXT=2048, VOCAB=50304;
    private final Map<String,Long> weights = new HashMap<>();
    private final TensorFile file;
    private final boolean mps;
    private final Thread owner = Thread.currentThread();
    private boolean closed;
    interface StageObserver { void mark(int layer,String completed); }
    interface Trace { void capture(String stage, float[] values); }

    public LoomReference(Path checkpoint, boolean mps) throws IOException {
        this.mps = mps;
        file = Safetensors.open(checkpoint);
        try {
            for (var item : file.tensors().values()) {
                if (item.type() != TensorType.BF16) throw new IllegalArgumentException("Expected BF16: "+item.name());
                long[] dims = item.shape().stream().mapToLong(Long::longValue).toArray();
                weights.put(item.name(), Ops.weight(file.data(item.name()).address(), dims, mps));
            }
            if (weights.size()!=1950 || !file.tensors().get("lm_head.weight").shape().equals(java.util.List.of(50304L,2560L))) {
                throw new IllegalArgumentException("Unsupported Loom checkpoint configuration");
            }
        } catch (RuntimeException | Error e) {
            close();
            throw e;
        }
    }

    public Session newSession() { requireOpen(); return new Session(); }
    private void requireOwner() {
        if (Thread.currentThread() != owner) throw new IllegalStateException("Loom reference belongs to another thread");
    }
    private void requireOpen() { requireOwner(); if (closed) throw new IllegalStateException("Closed model"); }
    @Override public void close() {
        requireOwner();
        if (!closed) { closed=true; weights.values().forEach(Ops::free); weights.clear(); file.close(); }
    }

    /** Tensor owners release shallow aliases independently; a view never outlives its last native owner. */
    private static final class Arena implements AutoCloseable {
        private long[] values=new long[32];
        private int count;
        long store(long h) {
            if (count==values.length) values=Arrays.copyOf(values,count*2);
            values[count++]=h; return h;
        }
        @Override public void close() { while (count>0) Ops.free(values[--count]); }
    }
    private record LayerState(long key,long value,long previousMatrix) {
        LayerState {
            Ops.tagCache(key);Ops.tagCache(value);Ops.tagCache(previousMatrix);
        }
        LayerState alias(Arena a) {
            return new LayerState(a.store(Ops.own(key,false)), a.store(Ops.own(value,false)), a.store(Ops.own(previousMatrix,false)));
        }
    }

    public final class Session implements AutoCloseable {
        private Arena ownedState = new Arena();
        private LayerState[] state=new LayerState[LAYERS];
        StageObserver stageObserver;
        private int size;
        private boolean ended;
        private Session() {}
        public int position() { check(); return size; }
        public long logicalCacheBytes() {
            check();
            return size==0 ? 0 : 2L*LAYERS*((long)size*HEADS*(CONTENT+ROTARY+CONTENT)+(long)SLOTS*CONTENT);
        }
        private void check() { requireOpen(); if(ended) throw new IllegalStateException("Closed session"); }
        public Session fork() {
            check();
            var child=new Session();
            try {
                child.size=size;
                if(size!=0) for(int i=0;i<LAYERS;i++) child.state[i]=state[i].alias(child.ownedState);
                return child;
            } catch(RuntimeException | Error e) { child.close(); throw e; }
        }
        /** Returns all vocabulary logits for each requested zero-based row within this append. */
        public float[] append(int[] ids, int... positions) { return append(ids,positions,null); }
        float[] append(int[] ids,int[] positions,Trace trace) {
            check();
            Objects.requireNonNull(ids);Objects.requireNonNull(positions);
            if(ids.length<1 || ids.length>CONTEXT-size) throw new IllegalArgumentException("Append exceeds session capacity or is empty");
            for(int id : ids) if(id<0 || id>=VOCAB) throw new IllegalArgumentException("Token outside vocabulary");
            for(int p : positions) if(p<0 || p>=ids.length) throw new IllegalArgumentException("Selected row outside append");
            var next = new LayerState[LAYERS];
            var nextOwner = new Arena();
            var stream = new Arena();
            try {
                long x, matrix;
                try (var a = new Arena()) {
                    var g = new Graph(a,ids.length);
                    long tokens = a.store(Ops.tokens(ids,mps));
                    x = stream.store(Ops.selectRows(weight("model.embed_tokens.weight"),tokens));
                    matrix = stream.store(Ops.own(g.embedWrite(x),false));
                }
                for(int i=0;i<LAYERS;i++) {
                    var nextStream = new Arena();
                    try (var a = new Arena()) {
                        var g = new Graph(a,ids.length);
                        var block = g.layer(i,size,x,matrix,state[i],i==0?trace:null,stageObserver!=null && (i==0 || i==16)?stageObserver:null);
                        next[i]=new LayerState(nextOwner.store(Ops.own(block.key(),false)), nextOwner.store(Ops.own(block.value(),false)),
                                nextOwner.store(Ops.own(g.slice(matrix,0,ids.length-1,ids.length),true)));
                        x=nextStream.store(Ops.own(block.x(),false));matrix=nextStream.store(Ops.own(block.matrix(),false));
                    } catch (RuntimeException | Error e) { nextStream.close(); throw e; }
                    stream.close();stream=nextStream;
                }
                float[] result = new float[0];
                if (positions.length != 0) {
                    try (var a = new Arena()) {
                        var g = new Graph(a,ids.length);
                        long norm = g.layerNorm(x,"model.norm");
                        long sampled = a.store(Ops.selectRows(norm,a.store(Ops.tokens(positions,mps))));
                        result = Ops.floats(a.store(Ops.linear(g.fp32(sampled),g.fp32(weight("lm_head.weight")),0)));
                    }
                }
                ownedState.close();ownedState=nextOwner;nextOwner=null;state=next;size+=ids.length;
                return result;
            } finally {
                stream.close();
                if(nextOwner!=null) nextOwner.close();
            }
        }
        @Override public void close() {
            requireOwner();
            if(!ended) { ended=true;ownedState.close();Arrays.fill(state,null); }
        }
    }

    private long weight(String name) {
        Long value=weights.get(name);
        if(value==null) throw new IllegalArgumentException("Missing checkpoint tensor "+name);
        return value;
    }
    private record Block(long x,long matrix,long key,long value) {}
    private final class Graph {
        private final Arena a;
        private final int rows;
        Graph(Arena a,int rows) {this.a=a;this.rows=rows;}
        long linear(long x,String name) {
            return a.store(Ops.linear(x,weight(name+".weight"),weights.getOrDefault(name+".bias",0L)));
        }
        long layerNorm(long x,String name) {
            return a.store(Ops.layerNorm(x,weight(name+".weight"),weight(name+".bias"),1e-5));
        }
        long slice(long x,int dim,int start,int end) { return a.store(Ops.slice(x,dim,start,end)); }
        long view(long x,long...dims) {return a.store(Ops.view(x,dims));}
        long heads(long x,int columns) {return view(x,rows,HEADS,columns);}
        long fp32(long x) {return a.store(Ops.cast(x,true));}
        long bf16(long x) {return a.store(Ops.cast(x,false));}
        long plus(long x,long y) {return a.store(Ops.add(x,y));}
        long times(long x,long y) {return a.store(Ops.multiply(x,y));}
        long cat(long x,long y,int dim) {return a.store(Ops.cat(x,y,dim));}
        long sigmoid(long x) {return a.store(Ops.sigmoid(x));}
        long gelu(long x,boolean approx) {return a.store(Ops.gelu(x,approx));}
        long rms(long x,double epsilon,int axes) {return a.store(Ops.rms(x,epsilon,axes));}
        long write(long key,long content) {return a.store(Ops.contract(key,content,2));}
        long gated(long x,String name) {return heads(sigmoid(linear(x,name)),1);}
        long writeKey(long x,String first,String second) {return rms(heads(linear(gelu(linear(x,first),true),second),SLOTS),1e-6,1);}
        long embedWrite(long x) {
            String p="model.embed_write.";
            long o=heads(linear(x,p+"W_e"),CONTENT);
            long content=times(gated(x,p+"W_wg"),bf16(a.store(Ops.divide(fp32(o),0.0020825863))));
            return write(writeKey(x,p+"W_w1",p+"W_w2"),content);
        }
        long shift(long x,long matrix,LayerState cache,String p) {
            long earlier=cache==null?slice(matrix,0,0,1):cache.previousMatrix();
            long previous=cat(earlier,slice(matrix,0,0,rows-1),0);
            long z=view(bf16(sigmoid(fp32(linear(x,p+"W_sg")))),rows,SLOTS,1);
            long mixed=plus(times(a.store(Ops.complement(z)),matrix),times(z,previous));
            if(cache==null) mixed=cat(slice(matrix,0,0,1),slice(mixed,0,1,rows),0);
            return rms(mixed,1e-5,2);
        }
        long read(long x,long lowRank,long normalized,String p,String arm,String scale) {
            long key=rms(heads(linear(lowRank,p+"W_r2_"+arm),SLOTS),1e-4,1);
            long gate=a.store(Ops.scale(gated(x,p+"W_rg_"+arm),0.1));
            long dynamic=a.store(Ops.contract(times(gate,key),normalized,0));
            long learned=a.store(Ops.contract(weight(p+"q_bar_"+arm),normalized,1));
            long staticGate=a.store(Ops.scale(gated(x,p+"W_rg_bar_"+arm),1.1/0.99));
            return bf16(times(fp32(plus(dynamic,times(learned,staticGate))),fp32(weight(p+scale))));
        }
        long rotate(long content,long x,String p,String projection,String norm,int past) {
            long both=cat(content,heads(linear(x,p+projection),ROTARY),-1);
            long unit=times(rms(both,1e-5,1),weight(p+norm+".weight"));
            return a.store(Ops.rope(unit,past,ROTARY,10000.0));
        }
        long mlp(long input,String p) {return linear(gelu(linear(input,p+".fc_in"),false),p+".fc_out");}
        void trace(Trace sink,String name,long x) {if(sink!=null)sink.capture(name,Ops.floats(x));}
        Block layer(int index,int past,long residual,long matrix,LayerState cache,Trace sink,StageObserver profiler) {
            if(profiler!=null) profiler.mark(index,"start");
            String base="model.layers."+index+".", p=base+"loom_mha.";
            long x=layerNorm(residual,base+"ln_1");
            long memory=shift(x,matrix,cache,p);trace(sink,"shift",memory);
            long lowRank=gelu(linear(x,p+"W_r1"),true);
            long q=read(x,lowRank,memory,p,"q","c_qk");trace(sink,"read_q",q);
            long k=read(x,lowRank,memory,p,"k","c_qk");trace(sink,"read_k",k);
            long v=read(x,lowRank,memory,p,"v","c_vo");trace(sink,"read_v",v);
            long o=read(x,lowRank,memory,p,"o","c_vo");trace(sink,"read_o",o);
            if(profiler!=null) profiler.mark(index,"matrix_shift_and_four_reads");
            q=a.store(Ops.divide(rotate(q,x,p,"W_q","q_norm",past),10.0));
            k=rotate(k,x,p,"W_k","k_norm",past);
            if(cache!=null) { k=cat(cache.key(),k,0);v=cat(cache.value(),v,0); }
            if(profiler!=null) profiler.mark(index,"rotary_and_cache_update");
            o=plus(a.store(Ops.attention(q,k,v,past)),o);
            if(profiler!=null) profiler.mark(index,"strict_attention_and_matrix_skip");
            long h=plus(residual,linear(view(o,rows,WIDTH),p+"W_o"));
            long normalized=layerNorm(h,base+"ln_2");
            if(profiler!=null) profiler.mark(index,"output_projection_and_norm");
            if(index+1<LAYERS) {
                long attentionContent=times(gated(x,p+"W_wg"),rms(o,1e-6,1));
                long attentionWrite=write(writeKey(x,p+"W_w1",p+"W_w2"),attentionContent);
                long ffnContent=times(gated(normalized,base+"ffn_W_wg"),heads(mlp(normalized,base+"ffn_m"),CONTENT));
                long ffnWrite=write(writeKey(normalized,base+"ffn_W_w1",base+"ffn_W_w2"),ffnContent);
                matrix=plus(matrix,plus(attentionWrite,ffnWrite));
            }
            if(profiler!=null) profiler.mark(index,"attention_and_ffn_matrix_writes");
            long output=plus(h,mlp(normalized,base+"ffn_x"));
            if(profiler!=null) profiler.mark(index,"vector_ffn");
            trace(sink,"layer_x",output);trace(sink,"layer_m",matrix);
            return new Block(output,matrix,k,v);
        }
    }
}

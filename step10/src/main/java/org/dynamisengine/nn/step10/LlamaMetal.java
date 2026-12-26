package org.dynamisengine.nn.step10;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.dynamisengine.gpu.api.compute.*;
import org.dynamisengine.gpu.api.compute.kit.StridedView;
import org.dynamisengine.gpu.primitives.*;
import org.dynamisengine.gpu.primitives.GemmF16.Epilogue;

/** A synchronous, checked Llama 3.1 8B GGUF inference session for NNJava's Metal benchmark. */
public final class LlamaMetal implements AutoCloseable {
    static final int D = 4096, H = 32, KV = 8, HD = 128, KD = KV * HD, F = 14336, VOCAB = 128256;
    private static final int PAGE = 64, BATCH = 512;
    private static final Duration TIMEOUT = Duration.ofMinutes(4);
    private final GpuDevice device;
    private final Gguf file;
    private final Norms norms;
    private final Rope rope;
    private final Cast cast;
    private final QuantizedGemm quant, headGemm;
    private QuantizedGemm activeQuant, candidateQuant;
    private static final String CANDIDATE_PROPERTY = "dynamisgpu.experimental.q4kFfnSharedSums";
    @FunctionalInterface
    interface FusedFfn {
        GpuCommandEncoder encode(QuantizedGemm gemm, GpuCommandEncoder encoder, GpuBuffer input,
                                 QuantizedMatrix up, GpuBuffer upPacked, QuantizedMatrix gate, GpuBuffer gatePacked,
                                 GpuBuffer output);
    }
    private FusedFfn fusedFfn;
    private FfnRows ffnRows;
    private boolean collectFfnRows;
    private final AttentionF16 attention;
    private final PagedKvCache cache;
    private final Rope.Table ropeTable;
    private final List<GpuBuffer> buffers = new ArrayList<>();
    private final Layer[] layers = new Layer[32];
    private final Weight head;
    private final float epsilon;
    private final GpuBuffer freq, finalNorm, logits, x0, x1, norm, q, k, v, qr, kr, heads, attnOutput, tokenOutput, mid, up, gate, positions;
    private final int capacity;
    private boolean profile;
    private final boolean roleTracing = Boolean.getBoolean("nnjava.step11.roleTracing");
    private final boolean allowReconstruction = Boolean.getBoolean("nnjava.step10.allowFp16Reconstruction");
    private int eligibleProjections;
    private boolean directPrefill;
    private GpuBuffer directScratch;
    private Quantize unpack;
    private GemmF16 dense;

    /** Set between requests on this single-owner synchronous session. Zero signals exact fallback. */
    public int prefillReconstruction(boolean requested) {
        if (!requested) {
            directPrefill = false;
            return 0;
        }
        if (!allowReconstruction) throw new IllegalStateException("FP16 weight reconstruction was not enabled at load");
        if (eligibleProjections == 0) return 0;
        if (directScratch == null) {
            try {
                directScratch = buffer(2L * F * D);
            } catch (ComputeException failure) {
                if (failure.code() != ComputeException.Code.RESOURCE_EXHAUSTED) throw failure;
                System.err.println("Direct prefill scratch unavailable; using exact quantized weights");
                return 0;
            }
            unpack = Quantize.create(device);
            dense = GemmF16.create(device, GemmF16.Input.FP16, Precision.FP16);
        }
        directPrefill = true;
        return eligibleProjections;
    }

    private record Weight(QuantizedMatrix shape, GpuBuffer data, boolean safeHalf, String roleLabel) {}
    private record Layer(GpuBuffer n1, GpuBuffer n2, Weight q, Weight k, Weight v, Weight o, Weight up, Weight gate, Weight down) {}
    public record Result(byte[][] logits, long wallNs, long gpuNs, Map<String,Long> stages, Map<String,Integer> dispatchCounts) {}

    /** Open with an externally owned device; device closure also cleans up a partially loaded model. */
    public LlamaMetal(GpuDevice device, Gguf file, int capacity) {
        this.device = device;
        this.file = file;
        this.capacity = capacity;
        if (!file.text("general.architecture").equals("llama") || file.integer("llama.block_count") != layers.length
                || file.integer("llama.embedding_length") != D || file.integer("llama.feed_forward_length") != F
                || file.integer("llama.attention.head_count") != H || file.integer("llama.attention.head_count_kv") != KV
                || file.integer("llama.rope.dimension_count") != HD || capacity < 1 || capacity > file.integer("llama.context_length"))
            throw new IllegalArgumentException("Expected a Llama 3.1 8B checkpoint and a supported context capacity");
        epsilon = (float) file.decimal("llama.attention.layer_norm_rms_epsilon");
        norms = Norms.create(device, Precision.FP16, Precision.FP16);
        rope = Rope.create(device, Precision.FP16, Precision.FP16);
        cast = Cast.create(device);
        quant = QuantizedGemm.create(device, GemmF16.Input.FP16, Precision.FP16);
        activeQuant = quant;
        headGemm = QuantizedGemm.create(device, GemmF16.Input.FP16, Precision.FP32);
        attention = AttentionF16.create(device, Precision.FP16);
        cache = PagedKvCache.create(device, new PagedKvCache.Config(layers.length, KV, HD, PAGE, Math.ceilDiv(capacity, PAGE)));
        float[] factors = file.floats("rope_freqs.weight");
        if (factors.length != HD / 2) throw new IllegalArgumentException("RoPE factor count");
        double theta = file.decimal("llama.rope.freq_base");
        float[] cs = new float[capacity * HD];
        for (int i=0; i<factors.length; i++) {
            if (!(factors[i]>0 && Float.isFinite(factors[i]))) throw new IllegalArgumentException("Invalid RoPE factor");
            double frequency = Math.pow(theta, -2.0 * i / HD) / factors[i];
            for (int p=0; p<capacity; p++) {
                cs[p*HD+2*i]=(float)Math.cos(p*frequency);
                cs[p*HD+2*i+1]=(float)Math.sin(p*frequency);
            }
        }
        ropeTable = Rope.Table.of(capacity, HD, cs);
        freq = upload(ropeTable.bytes());
        for (int i=0; i<layers.length; i++) {
            String b="blk."+i+".";
            layers[i]=new Layer(vector(b+"attn_norm.weight"), vector(b+"ffn_norm.weight"),
                    weight(b+"attn_q.weight",D,D), weight(b+"attn_k.weight",KD,D), weight(b+"attn_v.weight",KD,D),
                    weight(b+"attn_output.weight",D,D), weight(b+"ffn_up.weight",F,D), weight(b+"ffn_gate.weight",F,D),
                    weight(b+"ffn_down.weight",D,F));
        }
        finalNorm=vector("output_norm.weight");
        head=weight("output.weight",VOCAB,D);
        logits=buffer(4L*VOCAB);
        positions=buffer(4L*BATCH);
        x0=activation(D); x1=activation(D); norm=activation(D);
        q=activation(D); k=activation(KD); v=activation(KD); qr=activation(D); kr=activation(KD);
        heads=activation(D); attnOutput=activation(D); tokenOutput=activation(D); mid=activation(D);
        up=activation(F); gate=activation(F);
    }

    private GpuBuffer activation(int width) { return buffer(2L*BATCH*width); }
    private GpuBuffer buffer(long size) {
        var b=device.allocate(new BufferDescriptor(size,EnumSet.of(BufferUsage.STORAGE,BufferUsage.TRANSFER_SOURCE,BufferUsage.TRANSFER_DESTINATION),Placement.PRIVATE));
        buffers.add(b);
        return b;
    }
    private GpuBuffer upload(byte[] bytes) {
        var b=buffer(bytes.length);
        try (var e=device.encoder()) {
            e.upload(b,bytes);
            try (var s=device.queue().submit(e)) { await(s); }
        }
        return b;
    }
    private GpuBuffer vector(String name) {
        float[] data=file.floats(name);
        if (data.length!=D) throw new IllegalArgumentException(name+" width");
        var bytes=ByteBuffer.allocate(4*D).order(ByteOrder.LITTLE_ENDIAN);
        bytes.asFloatBuffer().put(data);
        return upload(bytes.array());
    }
    private Weight weight(String name,int rows,int cols) {
        var desc=file.tensor(name);
        if (desc.rows()!=rows || desc.cols()!=cols) throw new IllegalArgumentException(name+" shape");
        var packed=file.matrix(name);
        boolean safeHalf = allowReconstruction && !name.equals("output.weight")
                && ReconstructionRange.withinFiniteHalf(packed.matrix(), packed.bytes());
        if (safeHalf) eligibleProjections++;
        String stem = name.substring(0, name.length() - ".weight".length());
        String role = stem.substring(stem.lastIndexOf('.') + 1);
        String roleLabel = packed.matrix().format().name() + "/" + role;
        return new Weight(packed.matrix(),upload(packed.bytes()),safeHalf,roleLabel);
    }
    private static void await(GpuSubmission s) {
        if (!s.await(TIMEOUT)) throw new IllegalStateException("Metal submission timed out");
    }
    public PagedKvCache.Sequence sequence() { return cache.newSequence(); }
    private void label(GpuCommandEncoder e,String name) { if (profile) e.label(name); }

    private void project(GpuCommandEncoder e, GpuBuffer in, Weight w, GpuBuffer out, int m, Epilogue ep, GpuBuffer g, GpuBuffer residual) {
        label(e, w==head ? "vocabulary" : (roleTracing ? w.roleLabel : w.shape.format().name()));
        var shape=GemmF16.Shape.ofTransposedB(m,w.shape.rows(),w.shape.cols(),1,0);
        if (m == BATCH && directPrefill && w != head && w.safeHalf()) {
            label(e,"prefill-unpack");
            unpack.unpackF16(e, w.shape(), w.data(), directScratch);
            label(e,"prefill-dense");
            dense.encode(e, in, directScratch, out, shape, ep, null, g, residual);
            return;
        }
        (w==head ? headGemm : activeQuant).encode(e,in,w.shape,w.data,out,shape,ep,null,g,residual);
    }
    private void layer(GpuCommandEncoder e, PagedKvCache.Sequence seq, int i, int start,int m,GpuBuffer in,GpuBuffer out) {
        Layer b=layers[i];
        label(e,"normalization");
        norms.encode(e,Norms.Kind.RMS,in,null,null,b.n1,null,norm,Norms.Shape.of(m,D,epsilon));
        project(e,norm,b.q,q,m,Epilogue.NONE,null,null);
        project(e,norm,b.k,k,m,Epilogue.NONE,null,null);
        project(e,norm,b.v,v,m,Epilogue.NONE,null,null);
        label(e,"rope");
        // GGUF Q and K rows are already permuted to the GGML adjacent-pair convention.
        rope.encode(e,q,positions,ropeTable,freq,qr,Rope.Shape.of(m,H,HD,Rope.Layout.INTERLEAVED));
        rope.encode(e,k,positions,ropeTable,freq,kr,Rope.Shape.of(m,KV,HD,Rope.Layout.INTERLEAVED));
        label(e,"attention-kv");
        cache.write(e,i,seq,start,kr,v,m,HD,KD);
        var shape=new AttentionF16.Shape(H,m,start+m,HD,(float)(1/Math.sqrt(HD)),true,KV,start+m);
        if (m==1) {
            attention.encode(e,qr,cache,i,seq,tokenOutput,shape);
        } else {
            var headView=StridedView.of(0,new long[]{H,m,HD},new long[]{HD,D,1});
            var headDest=StridedView.of(0,new long[]{H,m,HD},new long[]{(long)m*HD,HD,1});
            cast.cast(e,Cast.Type.FP16,Cast.Type.FP16,qr,headView,heads,headDest);
            attention.encode(e,heads,cache,i,seq,attnOutput,shape);
            var tokenView=StridedView.of(0,new long[]{m,H,HD},new long[]{HD,(long)m*HD,1});
            var tokenDest=StridedView.of(0,new long[]{m,H,HD},new long[]{D,HD,1});
            cast.cast(e,Cast.Type.FP16,Cast.Type.FP16,attnOutput,tokenView,tokenOutput,tokenDest);
        }
        project(e,tokenOutput,b.o,mid,m,Epilogue.NONE.withResidual(),null,in);
        label(e,"normalization");
        norms.encode(e,Norms.Kind.RMS,mid,null,null,b.n2,null,norm,Norms.Shape.of(m,D,epsilon));
        feedForward(e, norm, b, m, gate);
        if (collectFfnRows) {
            if (m != 1 || activeQuant != quant || fusedFfn != null) throw new IllegalStateException("Capture one stock decode row");
            copyRow(e, norm, ffnRows.input[i], D);
            copyRow(e, up, ffnRows.up[i], F);
            copyRow(e, gate, ffnRows.gate[i], F);
        }
        project(e,gate,b.down,out,m,Epilogue.NONE.withResidual(),null,mid);
    }

    private void feedForward(GpuCommandEncoder encoder, GpuBuffer input, Layer layer, int rows, GpuBuffer output) {
        if (rows == 1 && fusedFfn != null) {
            label(encoder, "Q4K/ffn_up_gate");
            fusedFfn.encode(quant, encoder, input, layer.up.shape, layer.up.data, layer.gate.shape, layer.gate.data, output);
        } else {
            project(encoder, input, layer.up, up, rows, Epilogue.NONE, null, null);
            project(encoder, input, layer.gate, output, rows, Epilogue.NONE.withActivation(Epilogue.Activation.SILU).withGate(), up, null);
        }
    }

    void selectFusion(FusedFfn kernel) {
        selectDecode(false);
        fusedFfn = java.util.Objects.requireNonNull(kernel, "Step 12 fused kernel is unavailable");
    }

    /** Select a kernel only between synchronous requests in this experimental, single-owner process. */
    void selectDecode(boolean candidate) {
        fusedFfn = null;
        if (candidate && candidateQuant == null) {
            // The kernel probe reads its switch when this second pipeline family is created.
            // The already-created control and the vocabulary pipeline retain their stock behavior.
            if (System.getProperty(CANDIDATE_PROPERTY) != null)
                throw new IllegalArgumentException("Set the Step 11 arm through the server, not a JVM property");
            System.setProperty(CANDIDATE_PROPERTY, "true");
            try {
                candidateQuant = QuantizedGemm.create(device, GemmF16.Input.FP16, Precision.FP16);
            } finally {
                System.clearProperty(CANDIDATE_PROPERTY);
            }
        }
        activeQuant = candidate ? candidateQuant : quant;
    }

    private final class FfnRows {
        final GpuBuffer[] input = allocateRows(D);
        final GpuBuffer[] up = allocateRows(F);
        final GpuBuffer[] gate = allocateRows(F);
        final GpuBuffer[] result = allocateRows(F);

        private GpuBuffer[] allocateRows(int width) {
            var rows = new GpuBuffer[layers.length];
            for (int i = 0; i < rows.length; i++) rows[i] = buffer(2L * width);
            return rows;
        }
    }

    private static void copyRow(GpuCommandEncoder e, GpuBuffer source, GpuBuffer dst, int width) {
        try (var row = source.slice(0, 2L * width)) {
            e.copy(row, dst);
        }
    }

    /** Materialize layer-specific FFN inputs, multipliers and original checked outputs at a real decode position. */
    void captureFfn(PagedKvCache.Sequence seq, int[] ids, int position) {
        if (!directPrefill || seq.tokens() != position || ffnRows != null || activeQuant != quant || fusedFfn != null)
            throw new IllegalStateException("Expected the first stock FFN capture at the occupied position");
        ffnRows = new FfnRows();
        collectFfnRows = true;
        try {
            append(seq,ids,position,1,new int[]{position},false);
        } finally {
            collectFfnRows = false;
        }
    }

    record MicroTiming(long wallNs, long gpuNs) {}

    /** Submit one independent projection for each of the 32 distinct original FFN weight tensors. */
    MicroTiming micro(boolean upRole) {
        if (ffnRows == null) throw new IllegalStateException("Missing real FFN inputs");
        long start = System.nanoTime();
        long gpu;
        try (var e = device.encoder()) {
            for (int i = 0; i < layers.length; i++) {
                var w = upRole ? layers[i].up : layers[i].gate;
                if (w.shape().format() != QuantizedMatrix.Format.Q4K || w.shape().rows() != F || w.shape().cols() != D)
                    throw new IllegalStateException("Unexpected real FFN shape");
                var epilogue = upRole ? Epilogue.NONE : Epilogue.NONE.withActivation(Epilogue.Activation.SILU).withGate();
                project(e,ffnRows.input[i],w,ffnRows.result[i],1,epilogue,upRole ? null : ffnRows.up[i],null);
            }
            try (var submission = device.queue().submit(e)) {
                await(submission);
                gpu = submission.gpuTime().orElseThrow().toNanos();
            }
        }
        return new MicroTiming(System.nanoTime() - start,gpu);
    }

    /** Real per-layer dependent pairs in one submission, with the ordinary up scratch and gate epilogue. */
    MicroTiming microPair() {
        if (ffnRows == null) throw new IllegalStateException("Missing real FFN inputs");
        long start = System.nanoTime();
        long gpu;
        try (var encoder = device.encoder()) {
            for (int i = 0; i < layers.length; i++) {
                feedForward(encoder, ffnRows.input[i], layers[i], 1, ffnRows.result[i]);
            }
            try (var submission = device.queue().submit(encoder)) {
                await(submission);
                gpu = submission.gpuTime().orElseThrow().toNanos();
            }
        }
        return new MicroTiming(System.nanoTime() - start, gpu);
    }

    List<String> verifyPair(String arm) {
        microPair();
        return compareMicro(arm, false);
    }

    /** Read back and match every output bit against the outputs captured during the original checked token. */
    List<String> verifyMicro(String arm, boolean upRole) {
        micro(upRole);
        return compareMicro(arm, upRole);
    }

    private List<String> compareMicro(String arm, boolean upRole) {
        var rows = new ArrayList<String>();
        try (var e = device.encoder()) {
            var actual = new GpuReadback[layers.length];
            var expected = new GpuReadback[layers.length];
            var inputs = new GpuReadback[layers.length];
            for (int i=0;i<layers.length;i++) {
                actual[i] = e.download(ffnRows.result[i]);
                expected[i] = e.download(upRole ? ffnRows.up[i] : ffnRows.gate[i]);
                inputs[i] = e.download(ffnRows.input[i]);
            }
            try (var sub=device.queue().submit(e)) { await(sub); }
            for (int i=0;i<layers.length;i++) {
                byte[] original=expected[i].bytes();
                byte[] observed=actual[i].bytes();
                if (original.length!=2*F || !Arrays.equals(observed,original))
                    throw new IllegalStateException("FFN output differs at " + arm + " layer " + i);
                rows.add(arm+","+i+","+(upRole ? "up" : "gate")+","+F+","+sha256(inputs[i].bytes())+","+sha256(original)+","+sha256(observed));
            }
        }
        return rows;
    }

    private static String sha256(byte[] bytes) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException impossible) {
            throw new AssertionError(impossible);
        }
    }

    /** Append token IDs. Output positions are zero-based global positions from this batch. */
    public Result append(PagedKvCache.Sequence seq,int[] ids,int start,int count,int[] outputs,boolean traced) {
        if (start!=seq.tokens() || count<1 || count>BATCH || start<0 || start>capacity-count || ids.length-start<count)
            throw new IllegalArgumentException("Invalid token range");
        for (int p:outputs) if (p<start || p>=start+count) throw new IllegalArgumentException("Logit position outside input range");
        long begin=System.nanoTime();
        var input=ByteBuffer.allocate(2*D*count).order(ByteOrder.LITTLE_ENDIAN);
        var pos=ByteBuffer.allocate(4*count).order(ByteOrder.LITTLE_ENDIAN);
        for (int p=start;p<start+count;p++) {
            for (float value:file.embedding(ids[p])) input.putShort(Float.floatToFloat16(value));
            pos.putInt(p);
        }
        profile=traced;
        byte[][] result=new byte[outputs.length][];
        Map<String,Long> timings=new LinkedHashMap<>();
        Map<String,Integer> counts = traced ? new LinkedHashMap<>() : Map.of();
        long gpu;
        try (var e=device.encoder()) {
            if (traced) e.profile();
            // Upload exactly the active rows. Buffers have capacity for the full 512-token prompt.
            try (var dst=x0.slice(0,input.capacity());var p=positions.slice(0,pos.capacity())) {
                e.upload(dst,input.array()).upload(p,pos.array());
            }
            cache.reserve(e,seq,count);
            for (int i=0;i<layers.length;i++) layer(e,seq,i,start,count,i%2==0?x0:x1,i%2==0?x1:x0);
            var reads=new GpuReadback[outputs.length];
            for (int j=0;j<outputs.length;j++) {
                try (var row=x0.slice(2L*D*(outputs[j]-start),2L*D)) {
                    label(e,"final-norm");
                    norms.encode(e,Norms.Kind.RMS,row,null,null,finalNorm,null,norm,Norms.Shape.of(1,D,epsilon));
                }
                project(e,norm,head,logits,1,Epilogue.NONE,null,null);
                reads[j]=e.download(logits);
            }
            try (var s=device.queue().submit(e)) {
                await(s);
                gpu=s.gpuTime().orElseThrow().toNanos();
                for (int j=0;j<reads.length;j++) result[j]=reads[j].bytes();
                if (traced) for (var t:s.dispatchTimings()) {
                    timings.merge(t.label(),t.time().toNanos(),Long::sum);
                    counts.merge(t.label(),1,Integer::sum);
                }
            }
        }
        return new Result(result,System.nanoTime()-begin,gpu,timings,counts);
    }
    @Override public void close() {
        if (candidateQuant != null) candidateQuant.close();
        if (dense != null) dense.close();
        if (unpack != null) unpack.close();
        cache.close(); attention.close(); quant.close(); headGemm.close(); cast.close(); rope.close(); norms.close();
        for (var b:buffers.reversed()) b.close();
    }
}

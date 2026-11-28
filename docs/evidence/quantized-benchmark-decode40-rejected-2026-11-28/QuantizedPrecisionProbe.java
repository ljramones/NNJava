package org.dynamisengine.nn.bench;

import java.nio.file.*;
import java.util.*;
import org.dynamisengine.nn.backend.*;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.*;
import org.dynamisengine.nn.transformer.InferenceOptions;
import org.dynamisengine.vectrix.nn.Sampler;

/** Untimed diagnostic: preserve both reference gates and compare all paged/replayed bits. */
public final class QuantizedPrecisionProbe {
    public static void main(String[] args) throws Exception {
        Path modelDir=Path.of(args[0]), gguf=Path.of(args[1]), referencePath=Path.of(args[2]), output=Path.of(args[3]);
        var reference=new BenchmarkReference(modelDir,referencePath,gguf);
        var test=reference.cases.getFirst();
        var provider=ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get).filter(p->p.id().equals("dynamis-gpu-throughput")).findFirst().orElseThrow();
        String device=provider.devices().stream().filter(d->d.id().startsWith("METAL:")).findFirst().orElseThrow().id();
        var cases=new ArrayList<Map<String,Object>>();
        var ordinary=new ArrayList<float[]>();
        long parity=0;
        try(var context=ExecutionContext.open("dynamis-gpu-throughput",device);
            var model=GgufLlamaCheckpoint.open(gguf).load(context,reference.capacity)) {
            int baseline=context.liveAllocations();
            for(String policy:List.of("fp32","paged-fp16","paged-fp16-replay")) {
                var steps=new ArrayList<Map<String,Object>>(); long total=0, violations=0; double maximum=0;
                int[] ids=new int[test.generated().length];
                try(var session=model.newSession(1,InferenceBenchmark.options(policy)); var input=context.tensor(test.prompt(),Shape.of(1,test.prompt().length))) {
                    Tensor logits=session.prefill(input);
                    try {
                        for(int step=0;step<test.generated().length;step++) {
                            float[] actual;
                            try(var row=Ops.slice(logits,1,logits.shape().dimension(1)-1,logits.shape().dimension(1))) { actual=row.toFloatArray(); }
                            var expected=reference.row(test.rows()[step]);
                            long bad=0; double largest=0; Map<String,Object> first=null;
                            for(int i=0;i<actual.length;i++) {
                                if(!Float.isFinite(actual[i])) throw new AssertionError("Nonfinite output");
                                double error=Math.abs((double)actual[i]-expected[i]),allowed=.03+.003*Math.abs(expected[i]);
                                largest=Math.max(largest,error);
                                if(error>allowed) {
                                    bad++;
                                    if(first==null) first=BenchmarkReports.map("logit",i,"expected",expected[i],"actual",actual[i],"absolute_error",error,"allowed_error",allowed);
                                }
                            }
                            ids[step]=Sampler.argmax(actual,0,actual.length);
                            if(ids[step]!=test.generated()[step]) throw new AssertionError("Greedy token mismatch at "+step);
                            if(policy.equals("paged-fp16")) ordinary.add(actual);
                            if(policy.equals("paged-fp16-replay")) {
                                for(int i=0;i<actual.length;i++) if(Float.floatToRawIntBits(actual[i])!=Float.floatToRawIntBits(ordinary.get(step)[i])) throw new AssertionError("Replay parity at "+step+"/"+i);
                                parity+=actual.length;
                            }
                            total+=actual.length; violations+=bad; maximum=Math.max(maximum,largest);
                            steps.add(BenchmarkReports.map("step",step,"cache_tokens",session.length(),"greedy_id",ids[step],"violations",bad,"maximum_absolute_error",largest,"first_violation",first));
                            if(step+1<test.generated().length) {
                                try(var token=context.tensor(new int[]{test.generated()[step]},Shape.of(1,1))) { Tensor next=session.decode(token); logits.close(); logits=next; }
                            }
                        }
                    } finally {logits.close();}
                    var stats=session.replayStats();
                    cases.add(BenchmarkReports.map("policy",policy,"reference_passed",violations==0,"compared_logits",total,"violations",violations,"maximum_absolute_error",maximum,"generated_ids",ids,"greedy_ids_match",true,"recordings",stats.recordings(),"replay_runs",stats.runs(),"steps",steps));
                }
                context.synchronize(); if(context.liveAllocations()!=baseline) throw new AssertionError("Allocation baseline changed");
            }
        }
        BenchmarkReports.write(output,BenchmarkReports.map("schema",1,"scope","Untimed diagnostic; failed reference gates are retained and not accepted as benchmark results", "reference_sha256",BenchmarkReference.hash(referencePath),"gguf_sha256",BenchmarkReference.hash(gguf),"probe_source_sha256",BenchmarkReference.hash(Path.of(args[4])),"paged_recorded_bit_parity_logits",parity,"absolute_gate",.03,"relative_gate",.003,"allocation_cleanup",true,"cases",cases));
    }
}

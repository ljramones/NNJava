package example;

import java.nio.file.Files;
import java.util.HashSet;
import java.util.List;
import java.util.ServiceLoader;
import org.dynamisengine.nn.backend.BackendProvider;
import org.dynamisengine.nn.backend.BackendProviders;
import org.dynamisengine.nn.data.*;
import org.dynamisengine.nn.nn.NormalizationKind;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.training.*;
import org.dynamisengine.nn.transformer.CausalLanguageModel;

/** Public GPU Trainer consumer; the CPU backend is deliberately absent from its runtime graph. */
public final class GpuTrainingConsumer {
    public static void main(String[] arguments) throws Exception {
        String id=arguments.length==0?"dynamis-gpu-throughput":arguments[0];
        if (BackendProviders.available().contains("vectrix") || ModuleLayer.boot().findModule("org.dynamisengine.nn.backend.vectrix").isPresent()) {
            throw new AssertionError("CPU numerical backend must be absent");
        }
        var provider=ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get).filter(p -> p.id().equals(id)).findFirst().orElseThrow();
        var device=provider.devices().stream().filter(d -> d.id().startsWith("METAL:")).findFirst().orElseThrow();
        var definition=CausalLanguageModel.builder().name("gpu-consumer").vocabularySize(11).modelWidth(8).blockCount(1).contextLength(4)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions()).feedForward(f -> f.hiddenWidth(12).swiGlu())
                .normalization(NormalizationKind.RMS).tieInputOutputEmbeddings(true).embeddingDropout(.1f).seed(42).define();
        var directory=Files.createTempDirectory("nnjava-gpu-training-");
        var partial=directory.resolve("partial.nnj"); var a=directory.resolve("a.nnj"); var b=directory.resolve("b.nnj");
        try (var context=ExecutionContext.open(id,device.id());
             var corpus=TokenCorpus.of(List.of(new int[]{1,2,3,1,2,3,10},new int[]{2,3,1,2,3,10},new int[]{3,1,2,3,10}));
             var data=PackedTokenDataset.builder(corpus).sequenceLength(4).vocabularySize(11).build()) {
            try (var model=definition.build(context,ParameterInitialization.ZEROS); var resumed=definition.build(context,ParameterInitialization.ZEROS);
                 var training=DataLoader.builder(context,data).batchSize(1).shuffle(true).seed(123).build();
                 var restoredLoader=DataLoader.builder(context,data).batchSize(1).shuffle(true).seed(123).build();
                 var trainer=trainer(model); var restored=trainer(resumed)) {
                // Explicit fixture weights supplied by this application; no CPU initializer/provider fallback.
                var seen=new HashSet<Long>(); int ordinal=0;
                for (var parameter:model.namedParameters().values()) {
                    try (var value=parameter.value()) {
                        if (!seen.add(value.id())) { continue; }
                        float[] weights=new float[Math.toIntExact(value.shape().elements())];
                        for (int i=0;i<weights.length;i++) { weights[i]=value.shape().rank()==1?1:(float)(.02*Math.sin(i*.37+ordinal)); }
                        try (var supplied=context.tensor(weights,value.shape())) { context.assign(value,supplied); }
                        ordinal++;
                    }
                }
                model.training(false); resumed.training(false);
                var before=trainer.evaluate(training); trainer.fit(training,null,8,2); trainer.save(partial,training);
                trainer.fit(training,8); trainer.save(a,training);
                restored.restore(partial,restoredLoader); restored.fit(restoredLoader,8); restored.save(b,restoredLoader);
                var after=restored.evaluate(restoredLoader);
                if (!Double.isFinite(after.perplexity()) || after.loss()>=before.loss() || after.weight()!=15 || Files.mismatch(a,b)!=-1) {
                    throw new AssertionError("GPU corpus training/resume failed");
                }
                System.out.printf("GPU Trainer JPMS %s: perplexity %.3f -> %.3f; %d steps; exact resume; CPU backend absent%n",id,before.perplexity(),after.perplexity(),restored.progress().steps());
            }
            context.synchronize(); if (context.liveAllocations()!=0) { throw new AssertionError("GPU training consumer leaked tensors"); }
        } finally { for (var file:List.of(partial,a,b)) { Files.deleteIfExists(file); } Files.deleteIfExists(directory); }
    }
    private static Trainer trainer(CausalLanguageModel model) {
        return Trainer.builder().model(model).fields("tokens","labels").accumulationSteps(2)
                .forward("packed-causal:v1",batch -> {
                    try (var tokens=batch.get("tokens"); var mask=batch.get("allowed"); var positions=batch.get("positions")) { return model.forward(tokens,mask,positions); }
                }).optimizer(Optimizers.adamW().learningRate(.01f).epsilon(1e-4f).define()).clipGlobalNorm(1).build();
    }
}

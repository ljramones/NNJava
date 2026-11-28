package org.dynamisengine.nn.backend.gpu;

import java.nio.file.*;
import java.util.*;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuProvider;
import org.dynamisengine.nn.data.*;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.nn.*;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.training.*;
import org.dynamisengine.nn.transformer.*;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

@EnabledIfSystemProperty(named="nn.gpu.backend",matches="METAL|VULKAN")
class GpuActivationCheckpointingHardwareTest {
    @TempDir Path temporary;
    private static GpuDevice device() throws Exception {
        var provider=(GpuProvider)Class.forName(System.getProperty("nn.gpu.backend").equals("METAL")
                ?"org.dynamisengine.gpu.metal.MetalProvider":"org.dynamisengine.gpu.vulkan.VulkanProvider").getConstructor().newInstance();
        assertFalse(provider.adapters().isEmpty()); return provider.adapters().getFirst().open();
    }
    private static CausalLanguageModel.Definition definition() {
        return CausalLanguageModel.builder().name("gpu-checkpointing").vocabularySize(12).modelWidth(8).blockCount(3).contextLength(8)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions().dropout(.1f)).feedForward(f -> f.hiddenWidth(12).swiGlu())
                .embeddingDropout(.1f).residualDropout(.1f).tieInputOutputEmbeddings(true).seed(42).define();
    }
    private static SupervisedTokenDataset data() {
        return SupervisedTokenDataset.builder().vocabularySize(12).sequenceLength(4)
                .example(new int[]{1,2},new int[]{3,4,11}).example(new int[]{4,5},new int[]{6,7,11}).example(new int[]{2},new int[]{3,11}).build();
    }
    private static void adapt(CausalLanguageModel model,ParameterInitialization initialization) {
        Lora.builder(model).targetSuffixes("attention.query","attention.value").rank(2).alpha(4).dropout(.2f).seed(123).initialization(initialization).apply();
    }
    private static Trainer trainer(CausalLanguageModel model) {
        return Trainer.builder().model(model).fields("tokens","labels").accumulationSteps(2)
                .forward("checkpoint-packed:v1",batch -> { try (var t=batch.get("tokens"); var m=batch.get("allowed"); var p=batch.get("positions")) { return model.forward(t,m,p); } })
                .optimizer(Optimizers.adamW().learningRate(.01f).epsilon(1e-4f).weightDecay(.01f).define()).clipGlobalNorm(1).build();
    }
    private static void compare(float[] expected,float[] actual,GpuMode mode) {
        assertEquals(expected.length,actual.length);
        for (int i=0;i<expected.length;i++) {
            assertTrue(Float.isFinite(expected[i]) && Float.isFinite(actual[i]));
            if (mode==GpuMode.EXACT) { assertEquals(Float.floatToIntBits(expected[i]),Float.floatToIntBits(actual[i]),"bits "+i); }
            else { assertEquals(expected[i],actual[i],3e-4f*Math.max(1,Math.abs(expected[i])),"element "+i); }
        }
    }
    private static void empty(ExecutionContext context,GpuBackend backend) {
        context.synchronize(); assertEquals(0,context.liveAllocations()); assertEquals(0,backend.liveBufferHandles());
    }
    private void reference(boolean lora) throws Exception {
        for (var mode:GpuMode.values()) {
            var backend=new GpuBackend(device(),mode);
            try (var cpu=ExecutionContext.cpu(); var gpu=ExecutionContext.create(backend); var data=data()) {
                try (var source=definition().build(cpu); var target=definition().build(gpu,ParameterInitialization.ZEROS);
                     var first=DataLoader.builder(cpu,data).batchSize(1).shuffle(true).seed(123).build(); var second=DataLoader.builder(gpu,data).batchSize(1).shuffle(true).seed(123).build()) {
                    if (lora) { adapt(source,ParameterInitialization.DEFAULT); adapt(target,ParameterInitialization.ZEROS); }
                    StateDict.capture(source).applyTo(target); target.activationCheckpointing(ActivationCheckpointing.segmentsOf(2));
                    try (var a=trainer(source); var b=trainer(target)) {
                        for (int step=0;step<3;step++) {
                            var expected=a.fit(first,null,1,2); var actual=b.fit(second,null,1,2);
                            compare(new float[]{(float)expected.training().loss()},new float[]{(float)actual.training().loss()},mode);
                            assertEquals(expected.progress(),actual.progress()); assertEquals(source.trainingState(),target.trainingState());
                            source.namedParameters().forEach((name,parameter) -> { try (var x=parameter.value(); var y=target.namedParameters().get(name).value()) {
                                compare(x.toFloatArray(),y.toFloatArray(),mode); assertEquals(x.hasGradient(),y.hasGradient());
                                if (x.hasGradient()) { try (var dx=x.gradient(); var dy=y.gradient()) { compare(dx.toFloatArray(),dy.toFloatArray(),mode); } }
                            } });
                        }
                    }
                }
                empty(gpu,backend);
            }
        }
    }
    @Test void recomputedSegmentsMatchCpuFullTrainingIncludingAccumulationClippingAndDropout() throws Exception { reference(false); }
    @Test void recomputedLoraSegmentsMatchCpuWithFrozenNonGradientBoundaries() throws Exception { reference(true); }

    private void resume(boolean lora) throws Exception {
        for (var mode:GpuMode.values()) {
            var backend=new GpuBackend(device(),mode); Path partial=temporary.resolve(mode+"-"+lora+"-partial.nnj"), a=temporary.resolve(mode+"-"+lora+"-a.nnj"), b=temporary.resolve(mode+"-"+lora+"-b.nnj");
            try (var cpu=ExecutionContext.cpu(); var gpu=ExecutionContext.create(backend); var data=data()) {
                try (var seed=definition().build(cpu); var model=definition().build(gpu,ParameterInitialization.ZEROS); var copy=definition().build(gpu,ParameterInitialization.ZEROS);
                     var first=DataLoader.builder(gpu,data).batchSize(1).shuffle(true).seed(123).build(); var second=DataLoader.builder(gpu,data).batchSize(1).shuffle(true).seed(123).build()) {
                    if (lora) { adapt(seed,ParameterInitialization.DEFAULT); adapt(model,ParameterInitialization.ZEROS); adapt(copy,ParameterInitialization.ZEROS); }
                    StateDict.capture(seed).applyTo(model); model.activationCheckpointing(ActivationCheckpointing.segmentsOf(2)); copy.activationCheckpointing(ActivationCheckpointing.segmentsOf(2));
                    try (var trainer=trainer(model); var restored=trainer(copy)) {
                        trainer.fit(first,null,4,2); trainer.save(partial,first); trainer.fit(first,4); trainer.save(a,first);
                        restored.restore(partial,second); restored.fit(second,4); restored.save(b,second);
                        assertEquals(-1,Files.mismatch(a,b)); assertEquals(trainer.evaluate(first),restored.evaluate(second));
                    }
                }
                empty(gpu,backend);
            }
        }
    }
    @Test void checkpointedFullGpuTrainingResumesByteForByte() throws Exception { resume(false); }
    @Test void checkpointedGpuLoraResumesByteForByteIncludingEveryDropoutStream() throws Exception { resume(true); }
}

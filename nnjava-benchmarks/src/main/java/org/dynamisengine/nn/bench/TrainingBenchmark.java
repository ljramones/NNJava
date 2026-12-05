package org.dynamisengine.nn.bench;

import java.lang.management.ManagementFactory;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.time.Instant;
import java.util.*;
import java.util.concurrent.atomic.AtomicReference;
import org.dynamisengine.nn.backend.*;
import org.dynamisengine.nn.data.*;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.state.TensorSnapshot;
import org.dynamisengine.nn.training.*;
import org.dynamisengine.nn.transformer.CausalLanguageModel;

/** One fresh-JVM, correctness-gated FP32 transformer training benchmark worker. */
public final class TrainingBenchmark {
    private static final int REFERENCE_STEPS = 3;
    private TrainingBenchmark() { }

    record Config(int width, int vocabulary, int sequence, int batch, int accumulation, int blocks,int checkpointBlocks) {
        Config(int width,int vocabulary,int sequence,int batch,int accumulation,int blocks) { this(width,vocabulary,sequence,batch,accumulation,blocks,0); }
        Config {
            if (width < 8 || width % 8 != 0 || vocabulary < 8 || sequence < 4 || batch < 1 || accumulation < 1 || blocks < 1
                    || checkpointBlocks<0 || (long) batch * accumulation * sequence > 1_048_576) { throw new IllegalArgumentException("Invalid/beyond-fixture training dimensions"); }
            Math.multiplyExact(width,2);
        }
        Map<String,Object> report() {
            var values=BenchmarkReports.map("width",width,"vocabulary",vocabulary,"sequence",sequence,"batch",batch,"accumulation",accumulation,"blocks",blocks);
            if (checkpointBlocks>0) { values.put("checkpoint_blocks",checkpointBlocks); } return values;
        }
        Config ordinary() { return new Config(width,vocabulary,sequence,batch,accumulation,blocks); }
        CausalLanguageModel.Definition definition() {
            return CausalLanguageModel.builder().name("measured-training").vocabularySize(vocabulary).modelWidth(width).blockCount(blocks).contextLength(sequence)
                    .attention(a -> a.queryHeads(4).keyValueHeads(2).rotaryPositions()).feedForward(f -> f.hiddenWidth(width*2).swiGlu())
                    .tieInputOutputEmbeddings(true).embeddingDropout(.05f).seed(42).define();
        }
        TokenCorpus corpus() {
            var documents = new ArrayList<int[]>();
            for (int row=0;row<batch*accumulation;row++) {
                int cut=sequence/3;
                for (int part=0;part<2;part++) {
                    int pairs=part==0?cut:sequence-cut;
                    if (row==batch*accumulation-1 && part==1) { pairs--; }
                    int[] document=new int[pairs+1];
                    for (int i=0;i<document.length;i++) { document[i]=1+(row*7+part*11+i*3)%(vocabulary-1); }
                    documents.add(document);
                }
            }
            return TokenCorpus.of(documents);
        }
    }

    private static final class Run implements AutoCloseable {
        final CausalLanguageModel model;
        final DataLoader loader;
        final Trainer trainer;
        final org.dynamisengine.nn.training.Optimizer optimizer;
        final ExecutionContext context;
        Run(ExecutionContext context, Config config, Dataset data, StateDict initial) {
            this.context=context;
            model=config.definition().build(context,initial==null?ParameterInitialization.DEFAULT:ParameterInitialization.ZEROS);
            DataLoader builtLoader=null; Trainer builtTrainer=null;
            try {
                model.training(false); if (initial!=null) { initial.applyTo(model); }
                model.activationCheckpointing(new org.dynamisengine.nn.transformer.ActivationCheckpointing(config.checkpointBlocks));
                builtLoader=DataLoader.builder(context,data).batchSize(config.batch).shuffle(true).seed(123).build();
                var bound=new AtomicReference<org.dynamisengine.nn.training.Optimizer>();
                var definition=Optimizers.adamW().learningRate(.001f).epsilon(1e-4f).weightDecay(.01f)
                        .schedule(LearningRateSchedule.warmupCosine(2,100,.1f)).define();
                builtTrainer=Trainer.builder().model(model).fields("tokens","labels").accumulationSteps(config.accumulation)
                        .forward("packed-causal:v1",batch -> {
                            try (var tokens=batch.get("tokens"); var mask=batch.get("allowed"); var positions=batch.get("positions")) { return model.forward(tokens,mask,positions); }
                        }).optimizer(parameters -> { var value=definition.build(parameters); bound.set(value); return value; }).clipGlobalNorm(1).build();
                loader=builtLoader; trainer=builtTrainer; optimizer=bound.get();
            } catch (RuntimeException|Error error) {
                if (builtTrainer!=null) { builtTrainer.close(); } if (builtLoader!=null) { builtLoader.close(); } model.close(); throw error;
            }
        }
        Trainer.Result step() throws Exception {
            long before=trainer.progress().steps(); var result=trainer.fit(loader,1); context.synchronize();
            if (result.progress().steps()!=before+1 || result.progress().batches()!=result.progress().steps()*loader.state().size()/loader.state().batchSize()) {
                throw new IllegalStateException("Fixture must perform exactly one complete accumulation window per epoch");
            }
            return result;
        }
        @Override public void close() { try { trainer.close(); } finally { try { loader.close(); } finally { model.close(); } } }
    }

    private record Snapshot(StateDict model, Map<String,float[]> gradients, OptimizerState optimizer) {
        static Snapshot capture(Run run) {
            var model=StateDict.capture(run.model); var gradients=new TreeMap<String,float[]>();
            for (String name:model.tensors().keySet()) {
                try (var value=run.model.namedParameters().get(name).value(); var gradient=value.gradient()) { gradients.put(name,gradient.toFloatArray()); }
            }
            return new Snapshot(model,gradients,run.optimizer.state());
        }
    }
    private static final class Errors {
        final boolean exact;
        long values;
        double maximum;
        Errors(boolean exact) { this.exact=exact; }
        void compare(float[] expected,float[] actual) {
            if (expected.length!=actual.length) { throw new IllegalStateException("Reference tensor shape mismatch"); }
            for (int i=0;i<expected.length;i++) {
                double difference=Math.abs((double)expected[i]-actual[i]); maximum=Math.max(maximum,difference); values++;
                if (!Float.isFinite(expected[i]) || !Float.isFinite(actual[i]) || (exact?Float.floatToIntBits(expected[i])!=Float.floatToIntBits(actual[i]):difference>3e-4*Math.max(1,Math.abs(expected[i])))) {
                    throw new IllegalStateException("Training reference rejected element "+i+": "+expected[i]+" vs "+actual[i]);
                }
            }
        }
        void snapshot(Snapshot expected,Snapshot actual) {
            if (!expected.model.aliases().equals(actual.model.aliases()) || !expected.model.trainingState().equals(actual.model.trainingState())
                    || !expected.optimizer.kind().equals(actual.optimizer.kind())
                    || !expected.optimizer.configuration().equals(actual.optimizer.configuration()) || !expected.optimizer.counters().equals(actual.optimizer.counters())
                    || !expected.model.tensors().keySet().equals(actual.model.tensors().keySet()) || !expected.optimizer.tensors().keySet().equals(actual.optimizer.tensors().keySet())) {
                throw new IllegalStateException("Training reference state/aliases mismatch");
            }
            expected.model.tensors().forEach((name,value) -> compare(value.floats(),actual.model.tensors().get(name).floats()));
            expected.gradients.forEach((name,value) -> compare(value,actual.gradients.get(name)));
            expected.optimizer.tensors().forEach((name,value) -> compare(value.floats(),actual.optimizer.tensors().get(name).floats()));
        }
        Map<String,Object> report() { return BenchmarkReports.map("passed",true,"compared_values",values,"max_absolute_error",maximum,"gate",exact?"CPU FP32 bits":"CPU FP32: abs error <= 3e-4 * max(1, abs(reference)); fixed before measurement"); }
    }

    private record Reference(StateDict initial,Snapshot first,Snapshot last,List<Double> losses,String parameterHash) { }
    private static Reference reference(Config config,Dataset data,int steps) throws Exception {
        try (var context=ExecutionContext.cpu()) {
            Reference result;
            try (var run=new Run(context,config.ordinary(),data,null)) {
                var initial=StateDict.capture(run.model); var losses=new ArrayList<Double>(); Snapshot first=null,last=null;
                for (int i=0;i<steps;i++) {
                    losses.add(run.step().training().loss());
                    if (i==REFERENCE_STEPS-1) { first=Snapshot.capture(run); }
                    if (i==steps-1) { last=Snapshot.capture(run); }
                }
                result=new Reference(initial,first,last,List.copyOf(losses),parameterHash(initial));
            }
            if (context.liveAllocations()!=0) { throw new IllegalStateException("Reference leaked tensors"); }
            return result;
        }
    }
    private static String parameterHash(StateDict state) throws Exception {
        MessageDigest digest=MessageDigest.getInstance("SHA-256");
        for (var entry:new TreeMap<>(state.tensors()).entrySet()) {
            digest.update(entry.getKey().getBytes(StandardCharsets.UTF_8));
            digest.update(entry.getValue().shape().toString().getBytes(StandardCharsets.UTF_8));
            for (float value:entry.getValue().floats()) { digest.update(ByteBuffer.allocate(4).putInt(Float.floatToRawIntBits(value)).array()); }
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    static Map<String,Object> execute(Config config,String provider,String phase,int warmups,int iterations) throws Exception {
        if (!Set.of("vectrix","vectrix-gpu-exact","dynamis-gpu-throughput").contains(provider) || !Set.of("timing","diagnostics").contains(phase)
                || warmups<1 || iterations<3) { throw new IllegalArgumentException("Unknown provider/phase or invalid sample counts"); }
        boolean diagnostic=phase.equals("diagnostics");
        int total=REFERENCE_STEPS+warmups+(diagnostic?1:iterations);
        try (var corpus=config.corpus(); var data=PackedTokenDataset.builder(corpus).sequenceLength(config.sequence).vocabularySize(config.vocabulary).build()) {
            if (data.size()!=config.batch*config.accumulation) { throw new IllegalStateException("Unexpected packed corpus row count"); }
            var reference=reference(config,data,total);
            String device=provider.equals("vectrix")?"cpu":ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get)
                    .filter(p -> p.id().equals(provider)).flatMap(p -> p.devices().stream()).filter(d -> d.id().startsWith("METAL:")).findFirst().orElseThrow().id();
            var diagnostics=diagnostic?new BenchmarkDiagnostics():null;
            long started=System.nanoTime(); Backend backend=diagnostics==null?BackendProviders.open(provider,device):diagnostics.open(provider,device);
            var errors=new Errors(!provider.equals("dynamis-gpu-throughput"));
            var samples=new ArrayList<Map<String,Object>>(); Map<String,Object> observed=null,report;
            try (var context=ExecutionContext.create(backend)) {
                long openNanos=System.nanoTime()-started;
                try (var run=new Run(context,config,data,reference.initial)) {
                    long cold=0;
                    for (int i=0;i<REFERENCE_STEPS+warmups;i++) {
                        long before=System.nanoTime(); var result=run.step(); long nanos=System.nanoTime()-before;
                        if (i==0) { cold=nanos; }
                        errors.compare(new float[]{reference.losses.get(i).floatValue()},new float[]{(float)result.training().loss()});
                        if (i==REFERENCE_STEPS-1) { errors.snapshot(reference.first,Snapshot.capture(run)); }
                    }
                    for (int i=0;i<(diagnostic?1:iterations);i++) {
                        if (diagnostic) { diagnostics.start(); }
                        Trainer.Result result; long nanos;
                        try { long before=System.nanoTime(); result=run.step(); nanos=System.nanoTime()-before; }
                        finally { if (diagnostic) { observed=diagnostics.stop(); } }
                        errors.compare(new float[]{reference.losses.get(REFERENCE_STEPS+warmups+i).floatValue()},new float[]{(float)result.training().loss()});
                        if (!diagnostic) { samples.add(BenchmarkReports.map("iteration",i,"step_ns",nanos,"valid_tokens",result.training().weight(),
                                "valid_tokens_per_second",result.training().weight()*1e9/nanos,"loss",result.training().loss(),"optimizer_step",result.progress().steps())); }
                    }
                    errors.snapshot(reference.last,Snapshot.capture(run));
                    report=BenchmarkReports.map("schema",1,"created_utc",Instant.now().toString(),"provider",provider,"phase",phase,
                            "device",context.device().toString(),"simd",ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent(),"configuration",config.report(),
                            "corpus_identity",corpus.identity(),"initial_parameters_sha256",reference.parameterHash,
                            "unique_parameters",reference.initial.tensors().values().stream().mapToLong(t -> t.shape().elements()).sum(),
                            "optimizer_state_bytes",reference.last.optimizer.tensors().values().stream().mapToLong(t -> t.shape().elements()*4).sum(),
                            "optimizer","AdamW lr=.001, beta=.9/.999, eps=1e-4, decay=.01; warmup/cosine(2,100,.1); clip=1",
                            "precision","FP32 forward/backward/parameters/optimizer state; no quantization, FP16/BF16 training or inference caches",
                            "reference_steps",REFERENCE_STEPS,"reference_execution","ordinary CPU without activation checkpointing","warmups",warmups,"iterations",iterations,"correctness",errors.report(),"samples",samples,"diagnostics",observed,
                            "context_open_ns",openNanos,"first_step_ns",cold,"vectrix","5.0.0-alpha.2","dynamisgpu",provider.equals("vectrix")?null:"2.0.0-alpha.2",
                            "java",System.getProperty("java.runtime.version"),"jvm_arguments",ManagementFactory.getRuntimeMXBean().getInputArguments(),
                            "os",System.getProperty("os.name"),"arch",System.getProperty("os.arch"),"processors",Runtime.getRuntime().availableProcessors(),
                            "scope","Small deterministic library workload, not real-model pretraining throughput. One measured step includes host batch/mask creation, uploads, forward/backward, accumulation, clipping, metrics/readbacks, AdamW and synchronization. CPU reference, initial weight loading, snapshots/checkpoint IO and diagnostics are outside timing. Kernels may already be cached.");
                }
                context.synchronize(); if (context.liveAllocations()!=0) { throw new IllegalStateException("Training worker leaked tensors"); }
            }
            return report;
        }
    }

    public static void main(String[] arguments) throws Exception {
        if (arguments.length%2!=0) { throw new IllegalArgumentException("Expected --name value pairs"); }
        var args=new HashMap<String,String>();
        var names=Set.of("--width","--vocabulary","--sequence","--batch","--accumulation","--blocks","--checkpoint-blocks","--provider","--phase","--output","--warmups","--iterations");
        for (int i=0;i<arguments.length;i+=2) {
            if (!names.contains(arguments[i]) || args.put(arguments[i],arguments[i+1])!=null) { throw new IllegalArgumentException("Unknown or duplicate argument"); }
        }
        var config=new Config(Integer.parseInt(args.getOrDefault("--width","32")),Integer.parseInt(args.getOrDefault("--vocabulary","64")),
                Integer.parseInt(args.getOrDefault("--sequence","16")),Integer.parseInt(args.getOrDefault("--batch","2")),
                Integer.parseInt(args.getOrDefault("--accumulation","2")),Integer.parseInt(args.getOrDefault("--blocks","2")),Integer.parseInt(args.getOrDefault("--checkpoint-blocks","0")));
        var report=execute(config,Objects.requireNonNull(args.get("--provider")),Objects.requireNonNull(args.get("--phase")),
                Integer.parseInt(args.getOrDefault("--warmups","2")),Integer.parseInt(args.getOrDefault("--iterations","5")));
        BenchmarkReports.write(Path.of(Objects.requireNonNull(args.get("--output"))),report);
        System.out.println("Accepted training worker: "+report.get("provider")+" / "+report.get("phase"));
    }
}

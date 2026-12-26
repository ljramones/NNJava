import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/** One uncorrected call per arm through Step 35's durable record lookup and packaged reader. */
public final class Probe36 {
    static final String APPEND = "Use the record as the evidence for the assignment. The names and items in the question are possibilities. Identify the worker the record assigns and the item that worker takes. Reply with one sentence in the form “WORKER takes ITEM.”";
    static final String SYSTEM_END = "<|eot_id|><|start_header_id|>user<|end_header_id|>";

    record Job(String key, String stage, String id, String question) {}
    record Pair(String key, String stage, boolean baselineFirst) {}
    record Answer(String prompt, Probe35.Generation generation) {}

    static String promptForArm(String baseline, String arm) {
        if (arm.equals("baseline")) return baseline;
        Probe35.require(arm.equals("candidate"), "Unexpected arm");
        int cut = baseline.indexOf(SYSTEM_END);
        Probe35.require(cut > 0 && baseline.startsWith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>"), "Missing Step 35 system header");
        return baseline.substring(0, cut) + " " + APPEND + baseline.substring(cut);
    }

    static String digest(String text) throws Exception {
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.UTF_8)));
    }

    static Map<String,Job> jobs(Path path) throws Exception {
        var result = new HashMap<String,Job>();
        for (String line : Files.readAllLines(path)) {
            String[] cols = line.split("\t", -1);
            Probe35.require(cols.length == 4, "Expected four job columns");
            var job = new Job(cols[0], cols[1], cols[2], Probe35.decoded(cols[3]));
            Probe35.require(result.put(job.key(), job) == null, "Repeated case key");
        }
        Probe35.require(result.size() == 272, "Expected 272 requests");
        return result;
    }

    static List<Pair> schedule(Path path, String mode) throws Exception {
        var out = new ArrayList<Pair>();
        for (String line : Files.readAllLines(path)) {
            String[] cols = line.split("\t", -1);
            Probe35.require(cols.length == 4, "Expected four schedule columns");
            if (!cols[0].equals(mode)) continue;
            Probe35.require(cols[3].equals("baseline") || cols[3].equals("candidate"), "Invalid first arm");
            out.add(new Pair(cols[1], cols[2], cols[3].equals("baseline")));
        }
        return out;
    }

    static final class Trial {
        final Probe35.ModelReader reader;
        final ExactRecords.Application<Answer> app;
        String arm;
        int index;

        Trial(LlamaModel model, ExactRecords store) {
            reader = new Probe35.ModelReader(model);
            app = new ExactRecords.Application<>(store, shell -> {
                String prompt = promptForArm(shell, arm);
                return new Answer(prompt, reader.generate(prompt));
            });
        }

        void request(BufferedWriter out, Job job, String nextArm, int slot) throws Exception {
            arm = nextArm;
            int invocationsBefore = reader.invocations;
            long started = System.nanoTime();
            reader.boundary = new Probe35.Boundary(null, started);
            var result = app.answer(job.id(), job.question());
            long elapsed = System.nanoTime() - started;
            Probe35.require(result.found(), "Missing record on a known-ID request");
            var evidence = result.evidence();
            var answer = result.value();
            var g = answer.generation();
            Probe35.require(reader.invocations - invocationsBefore == 1 && result.requestedId().equals(evidence.id()), "Unexpected read or routing count");
            // Storage, token-array and full UTF-8 prompt checks are outside the measurement.
            Probe35.require(answer.prompt().equals(promptForArm(ExactRecords.prompt(job.id(),job.question(),evidence.source()),arm)), "Rendered prompt disagrees with retrieved evidence");
            var row = new Probe35.Row().n("index",index++).s("case_key",job.key()).s("stage",job.stage())
                .s("arm",arm).n("slot",slot).s("requested_id",result.requestedId()).s("returned_id",evidence.id())
                .n("revision",evidence.revision()).s("source_sha256",evidence.sourceSha256())
                .s("question_sha256",digest(job.question())).s("rendered_prompt",answer.prompt()).s("rendered_sha256",digest(answer.prompt()))
                .ids("prompt_ids",g.promptIds()).s("prompt_sha256",Probe35.hashIds(g.promptIds()))
                .ids("emitted_ids",g.emittedIds()).s("generated",g.text()).s("stop",g.eog()?"eog":"cap")
                .n("generator_calls",1).n("sessions",1).n("prefills",1).n("decodes",g.emittedIds().length-1)
                .n("lookup_ns",result.lookupNanos()).n("ttft_ns",g.firstTokenNanos()).n("end_to_end_ns",elapsed);
            out.write(row.json()); out.newLine(); out.flush();
        }
    }

    public static void main(String[] args) throws Exception {
        Path modelPath = Path.of(args[0]), storePath = Path.of(args[1]), data = Path.of(args[2]);
        Path plan = Path.of(args[3]), output = Path.of(args[4]);
        String mode = args[5];
        Probe35.require(mode.equals("initial") || mode.equals("reopened"), "Invalid JVM stage");
        var jobs = jobs(data.resolve("jobs.tsv"));
        var pairs = schedule(plan, mode);
        var lifecycle = new Probe35.Row().s("mode",mode).n("pid",ProcessHandle.current().pid());
        long begin = System.nanoTime(), beganStore = System.nanoTime();
        try (var store = ExactRecords.open(storePath)) {
            lifecycle.n("store_open_ns",System.nanoTime()-beganStore);
            if (mode.equals("initial")) {
                long t = System.nanoTime();
                var initial = Probe35.records(data.resolve("ingest.tsv"));
                Probe35.require(initial.size()==40,"Expected 40 revision-one source rows");
                for (var evidence : initial) store.put(evidence);
                lifecycle.n("ingestion_ns",System.nanoTime()-t).n("ingested",initial.size());
            }
            long beganModel = System.nanoTime();
            try (var model = LlamaModel.open(modelPath, Probe35.CONTEXT, Probe35.PRECISION);
                 var out = Files.newBufferedWriter(output.resolve("answers.jsonl"),StandardOpenOption.CREATE_NEW)) {
                lifecycle.n("model_open_ns",System.nanoTime()-beganModel);
                var trial = new Trial(model,store);
                boolean updated = false;
                for (var pair : pairs) {
                    var job = jobs.get(pair.key());
                    Probe35.require(job!=null && pair.stage().equals(job.stage()),"Unknown case in schedule");
                    if (!updated && mode.equals("initial") && job.stage().equals("live")) {
                        long t=System.nanoTime();
                        var update=Probe35.records(data.resolve("update.tsv"));
                        Probe35.require(update.size()==2, "Expected two revised records");
                        for (var evidence:update) store.put(evidence);
                        updated=true;
                        lifecycle.n("update_ns",System.nanoTime()-t).n("updated",update.size());
                    }
                    trial.request(out,job,pair.baselineFirst()?"baseline":"candidate",0);
                    trial.request(out,job,pair.baselineFirst()?"candidate":"baseline",1);
                }
                lifecycle.n("answer_count",trial.index).n("reader_calls",trial.reader.invocations);
            }
        }
        lifecycle.n("total_ns",System.nanoTime()-begin);
        Files.writeString(output.resolve("lifecycle.json"),lifecycle.json()+"\n",StandardOpenOption.CREATE_NEW);
    }
}

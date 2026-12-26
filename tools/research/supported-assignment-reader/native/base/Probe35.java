import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.HashMap;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/** Native Step 35 study driver. The lookup application receives only an ID and a question. */
public final class Probe35 {
    static final int CAP = 32;
    static final int CONTEXT = 512;
    static final int VOCAB = 128256;
    static final String ABSENT = "PX35-FFFFFFFFFFFF";
    static final LlamaModel.PrefillPrecision PRECISION = LlamaModel.PrefillPrecision.PACKED;

    record Job(String key, String id, String question) {}
    record Generation(int[] promptIds, int[] emittedIds, String text, boolean eog,
                      boolean promptMatches, long firstTokenNanos, long endNanos) {}
    record Boundary(int[] expectedIds, long started) {}

    static String decoded(String value) {
        return new String(Base64.getDecoder().decode(value), StandardCharsets.UTF_8);
    }

    static String hashIds(int[] values) throws Exception {
        var bytes = ByteBuffer.allocate(Integer.BYTES * values.length).order(ByteOrder.LITTLE_ENDIAN);
        for (int value : values) bytes.putInt(value);
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes.array()));
    }

    static void require(boolean ok, String why) {
        if (!ok) throw new IllegalStateException(why);
    }

    static String quote(String text) {
        if (text == null) return "null";
        StringBuilder s = new StringBuilder().append('"');
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            switch (c) {
                case '"' -> s.append("\\\"");
                case '\\' -> s.append("\\\\");
                case '\b' -> s.append("\\b");
                case '\f' -> s.append("\\f");
                case '\n' -> s.append("\\n");
                case '\r' -> s.append("\\r");
                case '\t' -> s.append("\\t");
                default -> {
                    if (c < 32) s.append(String.format("\\u%04x", (int)c));
                    else s.append(c);
                }
            }
        }
        return s.append('"').toString();
    }

    static final class Row {
        final Map<String,String> cells = new LinkedHashMap<>();
        Row s(String k, String v) { cells.put(k, quote(v)); return this; }
        Row n(String k, long v) { cells.put(k, Long.toString(v)); return this; }
        Row b(String k, boolean v) { cells.put(k, Boolean.toString(v)); return this; }
        Row nullValue(String k) { cells.put(k, "null"); return this; }
        Row ids(String k, int[] v) { cells.put(k, Arrays.toString(v)); return this; }
        String json() {
            return cells.entrySet().stream().map(e -> quote(e.getKey()) + ":" + e.getValue())
                .collect(java.util.stream.Collectors.joining(",", "{", "}"));
        }
    }

    static List<ExactRecords.Evidence> records(Path path) throws IOException {
        List<ExactRecords.Evidence> out = new ArrayList<>();
        for (String line : Files.readAllLines(path)) {
            String[] parts = line.split("\t", -1);
            require(parts.length == 3, "unexpected record columns");
            out.add(new ExactRecords.Evidence(parts[0], Integer.parseInt(parts[1]), decoded(parts[2])));
        }
        return out;
    }

    static Map<String,ExactRecords.Evidence> controls(Path path) throws IOException {
        Map<String,ExactRecords.Evidence> out = new HashMap<>();
        for (var row : records(path)) require(out.put(row.id(), row) == null, "duplicate direct ID");
        require(out.size() == 24, "expected 24 independent fixture sources");
        return out;
    }

    static List<Job> questions(Path path) throws IOException {
        var out = new ArrayList<Job>();
        var seen = new HashSet<String>();
        for (String line : Files.readAllLines(path)) {
            String[] parts = line.split("\t", -1);
            require(parts.length == 3 && seen.add(parts[0]), "duplicate or malformed request");
            out.add(new Job(parts[0], parts[1], decoded(parts[2])));
        }
        require(out.size() == 72, "expected 72 initial questions");
        return out;
    }

    static int greedy(float[] logits) {
        require(logits.length == VOCAB, "unexpected vocabulary");
        int best = 0;
        for (int i = 0; i < logits.length; i++) {
            if (!Float.isFinite(logits[i])) throw new IllegalStateException("nonfinite logit");
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }

    /**
     * The reference IDs are used only by the observer. The model sees only token IDs constructed
     * from the route's actual prompt. Even a parity failure is decoded and remains in the ledger.
     */
    static final class ModelReader implements ExactRecords.Reader<Generation> {
        final LlamaModel model;
        Boundary boundary;
        int invocations;
        ModelReader(LlamaModel model) { this.model = model; }
        @Override public Generation generate(String prompt) throws Exception {
            int[] input = model.tokenizer().encode(prompt, false, true);
            boolean matches = boundary.expectedIds() != null && Arrays.equals(input, boundary.expectedIds());
            require(input.length > 0 && input.length + CAP <= CONTEXT, "context exhausted");
            long first = 0;
            int count = 0;
            boolean stop = false;
            int[] generated = new int[CAP];
            invocations++;
            try (var session = model.openSession(PRECISION)) {
                for (int i = 0; i < CAP; i++) {
                    float[] logits = i == 0 ? session.prefill(input) : session.decode(generated[i-1]);
                    int token = greedy(logits);
                    generated[count++] = token;
                    if (i == 0) first = System.nanoTime() - boundary.started();
                    stop = model.tokenizer().isEndOfGeneration(token);
                    if (stop) break;
                }
            }
            int[] emitted = Arrays.copyOf(generated, count);
            String text = model.tokenizer().decode(emitted, false);
            return new Generation(input, emitted, text, stop, matches, first, System.nanoTime() - boundary.started());
        }
    }

    static final class Experiment {
        final ModelReader reader;
        final ExactRecords.Application<Generation> app;
        final BufferedWriter out;
        int serial;
        Experiment(LlamaModel model, ExactRecords store, BufferedWriter out) {
            reader = new ModelReader(model);
            app = new ExactRecords.Application<>(store, reader);
            this.out = out;
        }

        void request(String phase, String route, Job job, ExactRecords.Evidence expected, String pair, int slot) throws Exception {
            // Resolve direct fixture and compute independent expected token sequence outside both route timers.
            String source = expected == null ? null : expected.source();
            int[] oracle = route.equals("lookup") && expected == null ? null :
                reader.model.tokenizer().encode(ExactRecords.prompt(job.id(), job.question(), source), false, true);
            int before = reader.invocations;
            long start = System.nanoTime();
            reader.boundary = new Boundary(oracle, start);
            Generation generation;
            ExactRecords.Evidence observed;
            long lookupElapsed = -1;
            if (route.equals("lookup")) {
                var result = app.answer(job.id(), job.question());
                generation = result.value();
                observed = result.evidence();
                lookupElapsed = result.lookupNanos();
                require(result.found() == (observed != null) && result.found() == (generation != null),
                        "lookup status inconsistent");
            } else {
                observed = expected;
                generation = reader.generate(ExactRecords.prompt(job.id(), job.question(), source));
            }
            long end = System.nanoTime() - start;
            var row = new Row().n("index", serial++).s("phase", phase).s("route", route)
                .s("example_key", job.key()).s("requested_id", job.id()).s("pair_key", pair).n("slot", slot)
                .s("returned_id", observed == null ? null : observed.id())
                .s("source_sha256", observed == null ? null : observed.sourceSha256())
                .s("expected_prompt_sha256", oracle == null ? null : hashIds(oracle))
                .b("record_matches_manifest", java.util.Objects.equals(expected, observed))
                .n("generator_calls", reader.invocations-before)
                .n("end_to_end_ns", end);
            if (observed == null) row.nullValue("revision"); else row.n("revision", observed.revision());
            if (lookupElapsed < 0) row.nullValue("lookup_ns"); else row.n("lookup_ns", lookupElapsed);
            if (generation == null) {
                row.s("status", "missing").nullValue("prompt_matches_before_decode").nullValue("prompt_ids")
                    .nullValue("prompt_sha256").nullValue("generated").ids("emitted_ids", new int[0])
                    .nullValue("stop").nullValue("ttft_ns").n("sessions", 0).n("prefills", 0).n("decodes", 0);
            } else {
                row.s("status", "answered").b("prompt_matches_before_decode", generation.promptMatches())
                    .ids("prompt_ids", generation.promptIds()).s("prompt_sha256", hashIds(generation.promptIds()))
                    .s("generated", generation.text()).ids("emitted_ids", generation.emittedIds())
                    .s("stop", generation.eog() ? "eog" : "cap").n("ttft_ns", generation.firstTokenNanos())
                    .n("sessions", 1).n("prefills", 1).n("decodes", generation.emittedIds().length-1);
            }
            out.write(row.json()); out.newLine(); out.flush();
        }

        void missing(String phase) throws Exception {
            request(phase, "lookup", new Job("missing", ABSENT, "What is assigned to this record?"),
                    null, "missing", 0);
        }

        void pair(String phase, Job job, ExactRecords.Evidence record, int index) throws Exception {
            String[] routes = index % 2 == 0 ? new String[]{"direct","lookup"} : new String[]{"lookup","direct"};
            for (int slot = 0; slot < routes.length; slot++) request(phase, routes[slot], job, record, job.key(), slot);
        }

        void baseline(List<Job> requests, Map<String,ExactRecords.Evidence> current) throws Exception {
            String[] routes = {"direct","lookup","id-alone"};
            for (int i=0;i<requests.size();i++) {
                Job job=requests.get(i);
                for (int slot=0;slot<routes.length;slot++) {
                    String route=routes[(i+slot)%routes.length];
                    request("baseline",route,job,route.equals("id-alone") ? null : current.get(job.id()),job.key(),slot);
                }
            }
            missing("baseline");
            var job = requests.stream().filter(q->q.key().equals("p1-a-no_list")).findFirst().orElseThrow();
            var sibling = requests.stream().filter(q->q.key().equals("p1-b-no_list")).findFirst().orElseThrow();
            request("diagnostic","sibling-text",job,current.get(sibling.id()),job.key(),0);
        }

        void updated(String phase, List<Job> requests, Map<String,ExactRecords.Evidence> current) throws Exception {
            int i=0;
            for (var job:requests) {
                if(job.key().startsWith("p2-") || job.key().startsWith("p7-")) pair(phase,job,current.get(job.id()),i++);
            }
            require(i==12,"incomplete updated request panel");
            missing(phase);
        }

        void warmed(List<Job> requests, Map<String,ExactRecords.Evidence> current) throws Exception {
            List<Job> fresh = requests.stream().filter(q -> q.key().startsWith("p")).toList();
            require(fresh.size()==48,"incomplete fresh panel");
            // Warm one question per document. Warm-up requests never enter measured pairs.
            for (int i=1;i<=8;i++) {
                String key="p"+i+(i%2==0?"-b-no_list":"-a-listed");
                var job=fresh.stream().filter(q->q.key().equals(key)).findFirst().orElseThrow();
                pair("warmup",job,current.get(job.id()),i-1);
            }
            for (int i=0;i<fresh.size();i++) pair("warm",fresh.get(i),current.get(fresh.get(i).id()),i);
        }
    }

    public static void main(String[] args) throws Exception {
        Path modelPath=Path.of(args[0]), storePath=Path.of(args[1]), data=Path.of(args[2]), output=Path.of(args[3]);
        String mode=args[4];
        require(List.of("ingest","baseline","reopened","warm").contains(mode),"unexpected stage");
        long started=System.nanoTime(), opening=System.nanoTime();
        try(var store=ExactRecords.open(storePath)) {
            long storeNs=System.nanoTime()-opening;
            long modelStart=System.nanoTime();
            try(var model=LlamaModel.open(modelPath,CONTEXT,PRECISION)) {
                long modelNs=System.nanoTime()-modelStart;
                var lifecycle=new Row().s("mode",mode).n("pid",ProcessHandle.current().pid()).n("store_open_ns",storeNs)
                    .n("model_open_ns",modelNs).s("began_utc",Instant.now().toString());
                if(mode.equals("ingest")) {
                    var seed=records(data.resolve("ingest.tsv"));
                    require(seed.size()==24,"wrong ingestion count");
                    long start=System.nanoTime();
                    for(var item:seed)store.put(item);
                    lifecycle.n("ingested",seed.size()).n("ingestion_ns",System.nanoTime()-start);
                } else {
                    var requests=questions(data.resolve("requests.tsv"));
                    try(var out=Files.newBufferedWriter(output.resolve("answers.jsonl"),StandardOpenOption.CREATE_NEW)) {
                        var exp=new Experiment(model,store,out);
                        if(mode.equals("baseline")) {
                            exp.baseline(requests,controls(data.resolve("direct-v1.tsv")));
                            var changes=records(data.resolve("update.tsv"));
                            require(changes.size()==2,"wrong update count");
                            long start=System.nanoTime();
                            for(var item:changes)store.put(item);
                            lifecycle.n("updated",changes.size()).n("update_ns",System.nanoTime()-start);
                            exp.updated("live-update",requests,controls(data.resolve("direct-v2.tsv")));
                        } else if(mode.equals("reopened")) {
                            exp.updated("reopened",requests,controls(data.resolve("direct-v2.tsv")));
                        } else {
                            exp.warmed(requests,controls(data.resolve("direct-v2.tsv")));
                        }
                        lifecycle.n("calls",exp.serial).n("reader_invocations",exp.reader.invocations);
                    }
                }
                lifecycle.n("elapsed_ns_before_close",System.nanoTime()-started);
                Files.writeString(output.resolve("lifecycle.json"),lifecycle.json()+"\n",StandardOpenOption.CREATE_NEW);
            }
        }
    }
}

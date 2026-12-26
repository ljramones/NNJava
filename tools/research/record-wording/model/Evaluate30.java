import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/** Read-only continuation of the Step 29 cold generation test. */
public final class Evaluate30 {
    private static final LlamaModel.PrefillPrecision PREC = LlamaModel.PrefillPrecision.PACKED;
    private static final int CAP = 32;
    private static final String NO_SOURCE = "\nReference: (none provided)\nQuestion: ";

    private static void emit(BufferedWriter writer, String row) throws IOException {
        writer.write(row);
        writer.newLine();
    }

    private static class Work {
        long prefills;
        long promptTokens;
        long decodes;
        long emitted;
        long readbacks;
        String json() {
            return "{\"sessions\":" + prefills + ",\"prefills\":" + prefills
                    + ",\"prompt_tokens\":" + promptTokens + ",\"decodes\":" + decodes
                    + ",\"emitted_tokens\":" + emitted + ",\"hidden_downloads\":" + readbacks + "}";
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 3) throw new IllegalArgumentException("Expected GGUF, jobs and output");
        Path jobs = Path.of(args[1]);
        Path out = Path.of(args[2]);
        Map<Path, Adapter> saved = new HashMap<>();
        Work student = new Work();
        Work teacher = new Work();
        long loadStarted = System.nanoTime();
        try (var model = LlamaModel.open(Path.of(args[0]), 512, PREC);
             var answers = Files.newBufferedWriter(out.resolve("answers.jsonl"), StandardOpenOption.CREATE_NEW);
             var positions = Files.newBufferedWriter(out.resolve("positions.jsonl"), StandardOpenOption.CREATE_NEW)) {
            Files.writeString(out.resolve("process.json"), "{\"pid\":" + ProcessHandle.current().pid()
                    + ",\"load_ns\":" + (System.nanoTime() - loadStarted) + "}\n", StandardOpenOption.CREATE_NEW);
            var tok = model.tokenizer();
            var tap = new Step28.HiddenTap(model);
            for (String line : Files.readAllLines(jobs)) {
                String[] fields = line.split("\t", -1);
                if (fields.length != 5) throw new IllegalArgumentException("Expected id, pair, arm, adapter, prompt");
                String id = fields[0], pair = fields[1], arm = fields[2];
                String prompt = Step28.asText(fields[4]);
                boolean isTeacher = arm.equals("teacher");
                if (isTeacher == prompt.contains(NO_SOURCE) || isTeacher != fields[3].isEmpty())
                    throw new IllegalArgumentException("Wrong source or adapter for " + id + "/" + arm);
                Adapter adapter = null;
                if (!isTeacher) {
                    Path path = Path.of(fields[3]);
                    adapter = saved.get(path);
                    if (adapter == null) {
                        adapter = Adapter.load(path);
                        if (adapter.width != 4096 || adapter.vocab != 128256 || adapter.rank != 8
                                || adapter.updates != (arm.equals("parent") ? 0 : 96))
                            throw new IllegalArgumentException("Unexpected adapter " + path);
                        saved.put(path, adapter);
                    }
                }
                Work work = isTeacher ? teacher : student;
                String tag = "\"id\":" + Step28.quote(id) + ",\"pair\":" + Step28.quote(pair)
                        + ",\"arm\":" + Step28.quote(arm);
                int[] input = tok.encode(prompt, false, true);
                if (input.length + CAP > 512) throw new IllegalArgumentException("Input too long: " + id);
                List<Integer> generated = new ArrayList<>();
                boolean eog = false;
                long begin = System.nanoTime();
                try (var session = model.openSession(PREC)) {
                    float[] logits = session.prefill(input);
                    work.prefills++;
                    work.promptTokens += input.length;
                    for (int pos = 0; pos < CAP; pos++) {
                        String baseHash = Step28.hashFloats(logits);
                        String answerHash = baseHash;
                        if (adapter != null) {
                            float[] hidden = tap.read();
                            work.readbacks++;
                            adapter.apply(logits, hidden);
                            answerHash = Step28.hashFloats(logits);
                        }
                        int token = Step28.Dist.of(logits).top();
                        eog = tok.isEndOfGeneration(token);
                        generated.add(token);
                        work.emitted++;
                        emit(positions, "{" + tag + ",\"pos\":" + pos + ",\"token\":" + token
                                + ",\"eog\":" + eog + ",\"base_sha256\":" + Step28.quote(baseHash)
                                + ",\"student_sha256\":" + Step28.quote(answerHash) + "}");
                        if (eog || pos + 1 == CAP) break;
                        logits = session.decode(token);
                        work.decodes++;
                    }
                }
                String text = tok.decode(generated.stream().mapToInt(Integer::intValue).toArray(), false);
                emit(answers, "{" + tag + ",\"generated\":" + Step28.quote(text)
                        + ",\"emitted_ids\":" + generated + ",\"stop\":" + Step28.quote(eog ? "eog" : "cap")
                        + ",\"prompt_tokens\":" + input.length + ",\"elapsed_ns\":" + (System.nanoTime() - begin) + "}");
                answers.flush();
                positions.flush();
            }
        }
        Files.writeString(out.resolve("work.json"), "{\"optimizer_steps\":0,\"closed_book\":"
                + student.json() + ",\"source_teacher\":" + teacher.json() + "}\n", StandardOpenOption.CREATE_NEW);
    }
}

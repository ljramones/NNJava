import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

public final class Free33 {
    static final int CAP = 32;
    static final int VOCAB = 128256;
    static final LlamaModel.PrefillPrecision PRECISION = LlamaModel.PrefillPrecision.PACKED;
    record Head(String name, String digest, Adapter adapter) {}
    record Pair(String wording, String a, String b) {}
    record Scores(float[] values, String baseHash, String adaptedHash) {}
    record Choice(int winner, int runner, int tieCount) {}
    enum Mode {
        ordinary, same_id, paired;
        boolean hasComparison() { return this != ordinary; }
    }
    static void check(boolean yes, String message) {
        if (!yes) throw new IllegalStateException(message);
    }
    static String q(String s) { return Step28.quote(s); }
    static void row(BufferedWriter out, String value) throws Exception {
        out.write("{" + value + "}"); out.newLine();
    }

    // The shared graph's hidden scratch belongs to its most recent forward.
    // Capture and apply the head while that session is still the most recent one.
    static Scores read(float[] base, Step28.HiddenTap tap, Head head) throws Exception {
        check(base.length == VOCAB, "vocabulary width");
        float[] adapted = base.clone();
        head.adapter.apply(adapted, tap.read());
        return new Scores(adapted, Step28.hashFloats(base), Step28.hashFloats(adapted));
    }
    static float[] adjust(float[] target, float[] other) {
        float[] adjusted = new float[target.length];
        for (int i = 0; i < adjusted.length; i++) {
            adjusted[i] = (float)(3.0*(double)target[i] - 2.0*(double)other[i]);
        }
        return adjusted;
    }
    static Choice choice(float[] logits) {
        int winner = 0, runner = -1, ties = 1;
        for (int i = 0; i < logits.length; i++) {
            check(Float.isFinite(logits[i]), "nonfinite logit");
            if (i == 0) continue;
            if (logits[i] > logits[winner]) {
                runner = winner; winner = i; ties = 1;
            } else {
                if (logits[i] == logits[winner]) ties++;
                if (runner < 0 || logits[i] > logits[runner]) runner = i;
            }
        }
        return new Choice(winner, runner, ties);
    }
    static void generate(LlamaModel model, Step28.HiddenTap tap, Head head, Pair pair, boolean aTarget,
                         Mode mode, BufferedWriter answers, BufferedWriter positions) throws Exception {
        String side = aTarget ? "a" : "b";
        String id = "bell-" + side + "-" + pair.wording;
        String labels = "\"id\":" + q(id) + ",\"wording\":" + q(pair.wording) + ",\"side\":" + q(side)
            + ",\"head\":" + q(head.name) + ",\"checkpoint_sha256\":" + q(head.digest)
            + ",\"mode\":" + q(mode.name()) + ",\"gain\":" + (mode.hasComparison() ? 5 : 1);
        String targetPrompt = aTarget ? pair.a : pair.b;
        String comparison = mode == Mode.same_id ? targetPrompt : aTarget ? pair.b : pair.a;
        var tok = model.tokenizer();
        int[] input = tok.encode(targetPrompt, false, true), otherInput = tok.encode(comparison, false, true);
        check(Math.max(input.length, otherInput.length) + CAP <= 512, "capacity");
        var targetHistory = new ArrayList<Integer>();
        var otherHistory = new ArrayList<Integer>();
        var emitted = new ArrayList<Integer>();
        boolean eog = false;
        long started = System.nanoTime();
        int n = 0, otherN = 0;
        try (var s = model.openSession(PRECISION);
             var t = mode.hasComparison() ? model.openSession(PRECISION) : null) {
            for (int i = 0; i < CAP; i++) {
                float[] base;
                if (i == 0) base = s.prefill(input);
                else {
                    int prev = emitted.getLast();
                    base = s.decode(prev); targetHistory.add(prev);
                }
                Scores main = read(base, tap, head); n++;
                Scores other = null;
                if (t != null) {
                    float[] peer;
                    if (i == 0) peer = t.prefill(otherInput);
                    else {
                        int sameToken = emitted.getLast();
                        peer = t.decode(sameToken); otherHistory.add(sameToken);
                    }
                    other = read(peer, tap, head); otherN++;
                    check(targetHistory.equals(otherHistory), "answer-prefix mismatch");
                }
                float[] adjusted = other == null ? main.values : adjust(main.values, other.values);
                if (mode == Mode.same_id) {
                    check(main.baseHash.equals(other.baseHash) && main.adaptedHash.equals(other.adaptedHash),
                        "same-ID forwards differ at " + id + "/" + i);
                    check(Arrays.equals(main.values, adjusted), "same-ID amplification mismatch");
                }
                var pick = choice(adjusted);
                int token = pick.winner;
                eog = tok.isEndOfGeneration(token);
                row(positions, labels + ",\"pos\":" + i + ",\"token\":" + token + ",\"token_piece\":"
                    + q(tok.decode(new int[]{token},false)) + ",\"runner\":" + pick.runner
                    + ",\"runner_piece\":" + q(tok.decode(new int[]{pick.runner},false))
                    + ",\"winner_logit\":" + adjusted[token] + ",\"runner_logit\":" + adjusted[pick.runner]
                    + ",\"ties_at_maximum\":" + pick.tieCount + ",\"eog\":" + eog
                    + ",\"target_prefix\":" + targetHistory + ",\"other_prefix\":" + (t == null ? "null" : otherHistory)
                    + ",\"base_sha256\":" + q(main.baseHash) + ",\"adapted_sha256\":" + q(main.adaptedHash)
                    + ",\"adjusted_sha256\":" + q(Step28.hashFloats(adjusted))
                    + ",\"other_base_sha256\":" + (other == null ? "null" : q(other.baseHash))
                    + ",\"other_adapted_sha256\":" + (other == null ? "null" : q(other.adaptedHash)));
                emitted.add(token);
                if (eog) break;
            }
        }
        int[] ids = emitted.stream().mapToInt(Integer::intValue).toArray();
        row(answers, labels + ",\"generated\":" + q(tok.decode(ids,false)) + ",\"emitted_ids\":" + emitted
            + ",\"stop\":" + q(eog ? "eog" : "cap") + ",\"target_forwards\":" + n
            + ",\"other_forwards\":" + otherN + ",\"prompt_tokens\":" + input.length
            + ",\"other_prompt_tokens\":" + (otherN > 0 ? otherInput.length : 0)
            + ",\"elapsed_ns\":" + (System.nanoTime()-started));
        positions.flush(); answers.flush();
    }
    static void selftest() {
        float[] x = {0, 2, 2, 1}, y = {0, 2, 3, 1};
        check(Arrays.equals(adjust(x,x),x),"sham");
        check(choice(x).winner==1 && choice(x).runner==2 && choice(x).tieCount==2, "native tie ordering");
        check(choice(adjust(x,y)).winner==1 && choice(adjust(y,x)).winner==2, "two directions");
    }
    public static void main(String[] args) throws Exception {
        selftest();
        if(args.length==1 && args[0].equals("selftest")) return;
        check(args.length == 4,"GGUF heads prompts out");
        List<Head> heads = new ArrayList<>();
        for (String line : Files.readAllLines(Path.of(args[1]))) {
            var f = line.split("\t",-1); check(f.length == 3, "head columns");
            Adapter h = Adapter.load(Path.of(f[2]));
            check(h.width==4096 && h.rank==8 && h.vocab==VOCAB && h.updates==(f[0].equals("parent") ? 0 : 96),"head dimensions");
            heads.add(new Head(f[0],f[1],h));
        }
        List<Pair> prompts = new ArrayList<>();
        for (String line : Files.readAllLines(Path.of(args[2]))) {
            var f = line.split("\t",-1); check(f.length==3,"prompt columns");
            String a=Evaluate31.text(f[1]), b=Evaluate31.text(f[2]);
            check(a.contains("\nReference: (none provided)\nQuestion: ") && b.equals(a.replace("Document ID: X2489AC2","Document ID: X1A2779D")) && !a.equals(b), "pair includes another difference");
            prompts.add(new Pair(f[0],a,b));
        }
        check(prompts.size()==6 && heads.size()==3,"study cases");
        Path dir=Path.of(args[3]); long t=System.nanoTime();
        try (var model=LlamaModel.open(Path.of(args[0]),512,PRECISION);
             var ans=Files.newBufferedWriter(dir.resolve("answers.jsonl"),StandardOpenOption.CREATE_NEW);
             var pos=Files.newBufferedWriter(dir.resolve("positions.jsonl"),StandardOpenOption.CREATE_NEW)) {
            var tap=new Step28.HiddenTap(model);
            for (var mode:Mode.values()) for (var pair:prompts) for (var head:heads) for (boolean a: List.of(true,false))
                generate(model,tap,head,pair,a,mode,ans,pos);
        }
        Files.writeString(dir.resolve("complete.json"),"{\"elapsed_seconds\":"+(System.nanoTime()-t)*1e-9
            +",\"optimizer_steps\":0,\"generations\":108,\"cap\":32}\n",StandardOpenOption.CREATE_NEW);
    }
}

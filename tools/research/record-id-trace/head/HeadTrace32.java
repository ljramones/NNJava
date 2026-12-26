import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

/** Read-only decomposition of the pinned GPU vocabulary logits plus existing FP32 output adapter. */
final class HeadTrace32 {
    private static final int CL = 1206, CR = 1589;
    private record Head(String arm, String order, int step, Adapter weights) {}

    private static void require(boolean yes, String message) {
        if (!yes) throw new IllegalStateException(message);
    }

    private static double[] row(Adapter a, int token) {
        double[] result = new double[a.rank];
        for (int i = 0; i < a.rank; i++) result[i] = a.b[token * a.rank + i];
        return result;
    }

    private static double[] projectDouble(Adapter a, float[] hidden) {
        double[] z = new double[a.rank];
        for (int r = 0; r < a.rank; r++) {
            for (int j = 0; j < a.width; j++) z[r] += (double) a.a[r * a.width + j] * hidden[j];
            z[r] *= a.scale;
        }
        return z;
    }

    private static double dot(double[] x, double[] y) {
        double sum = 0;
        for (int i = 0; i < x.length; i++) sum += x[i] * y[i];
        return sum;
    }

    private static double[] asDouble(float[] x) {
        double[] result = new double[x.length];
        for (int i = 0; i < x.length; i++) result[i] = x[i];
        return result;
    }

    private static int bestExcept(float[] logits, int except) {
        int top = except == 0 ? 1 : 0;
        for (int i = 0; i < logits.length; i++) if (i != except && logits[i] > logits[top]) top = i;
        return top;
    }

    private static int rank(float[] logits, int token) {
        int rank = 1;
        for (int i = 0; i < logits.length; i++)
            if (logits[i] > logits[token] || (logits[i] == logits[token] && i < token)) rank++;
        return rank;
    }

    private static String q(String value) { return Step28.quote(value); }

    private static String label(String id, Head h) {
        return "\"id\":" + q(id) + ",\"arm\":" + q(h.arm) + ",\"order\":" + q(h.order)
            + ",\"step\":" + h.step;
    }

    private static void write(BufferedWriter out, String fields) throws Exception {
        out.write("{" + fields + "}"); out.newLine();
    }

    private static void trace(LlamaModel model, Step28.HiddenTap tap, List<Head> heads, String[] job,
                              Path out, BufferedWriter forks, BufferedWriter paths, Evaluate31.Work work) throws Exception {
        String id = job[0], prompt = Evaluate31.text(job[1]), opening = Evaluate31.text(job[2]);
        int[] input = model.tokenizer().encode(prompt, false, true), prefix = Evaluate31.tokenizeIDs(job[5]);
        int[] good = Evaluate31.tokenizeIDs(job[6]), alt = Evaluate31.tokenizeIDs(job[7]);
        int[] cl = good[0] == CL ? good : alt, cr = good[0] == CR ? good : alt;
        require(id.startsWith("bell-") && opening.equals("Ada takes the")
                && cl[0] == CL && cr[0] == CR && cl[cl.length-1] == 13 && cr[cr.length-1] == 13, "Unexpected Bell branch");
        for (int[] branch : List.of(cl, cr)) {
            String full = prompt + opening + (branch == cl ? " clapper." : " cradle.");
            require(Arrays.equals(model.tokenizer().encode(full,false,true), Evaluate31.append(input, Evaluate31.append(prefix,branch))), "Tokenization changed");
        }
        var statesCL = Evaluate31.capture(model, tap, input, prefix, cl, work);
        var statesCR = Evaluate31.capture(model, tap, input, prefix, cr, work);
        var fork = statesCL.getFirst();
        require(Arrays.equals(fork.hidden(),statesCR.getFirst().hidden())
                && Arrays.equals(fork.base(),statesCR.getFirst().base()), "Causal fork did not repeat");
        Step28.writeRaw(out.resolve(id+".f32"), fork.hidden());
        String hiddenHash = Step28.hashFloats(fork.hidden()), baseHash = Step28.hashFloats(fork.base());
        for (Head h : heads) {
            Adapter a = h.weights;
            float[] logits = fork.base().clone();
            float[] z = a.apply(logits,fork.hidden());
            double[] z64 = projectDouble(a, fork.hidden()), zm = asDouble(z);
            double[] clRow = row(a,CL), crRow = row(a,CR);
            double errZ = 0;
            for (int k = 0; k < z.length; k++) errZ = Math.max(errZ,Math.abs(z64[k]-z[k]));
            int clOther=bestExcept(logits,CL), crOther=bestExcept(logits,CR);
            var dist=Step28.Dist.of(logits);
            write(forks,label(id,h) + ",\"hidden_sha256\":" + q(hiddenHash) + ",\"base_sha256\":" + q(baseHash)
                    + ",\"z\":" + Arrays.toString(zm) + ",\"cl_row\":" + Arrays.toString(clRow) + ",\"cr_row\":" + Arrays.toString(crRow)
                    + ",\"base_cl\":" + (double)fork.base()[CL] + ",\"base_cr\":" + (double)fork.base()[CR]
                    + ",\"adapt_cl\":" + dot(clRow,zm) + ",\"adapt_cr\":" + dot(crRow,zm)
                    + ",\"measured_cl\":" + (double) logits[CL] + ",\"measured_cr\":" + (double) logits[CR]
                    + ",\"independent_difference\":" + ((double) fork.base()[CL] - fork.base()[CR] + dot(clRow,z64) - dot(crRow,z64))
                    + ",\"z_max_abserr64\":" + errZ + ",\"logZ\":" + dist.logZ() + ",\"top_token\":" + dist.top()
                    + ",\"top_text\":" + q(model.tokenizer().decode(new int[]{dist.top()},false))
                    + ",\"top_logit\":" + (double) logits[dist.top()] + ",\"cl_rank\":" + rank(logits,CL) + ",\"cr_rank\":" + rank(logits,CR)
                    + ",\"cl_best_other\":" + clOther + ",\"cr_best_other\":" + crOther
                    + ",\"cl_best_other_logit\":" + (double) logits[clOther] + ",\"cr_best_other_logit\":" + (double) logits[crOther]);
            for (int[] branch : List.of(cl,cr)) {
                var states = branch == cl ? statesCL : statesCR;
                String object = branch == cl ? "clapper" : "cradle";
                for (int i = 0; i < branch.length; i++) {
                    var f = states.get(i);
                    float[] adapted = f.base().clone(); a.apply(adapted,f.hidden());
                    int v = branch[i];
                    var base = Step28.Dist.of(f.base()); var after=Step28.Dist.of(adapted);
                    write(paths, label(id,h) + ",\"object\":" + q(object) + ",\"index\":" + i + ",\"token\":" + v
                            + ",\"base\":" + (double)f.base()[v] + ",\"adapted\":" + (double)adapted[v]
                            + ",\"base_logZ\":" + base.logZ() + ",\"adapted_logZ\":" + after.logZ()
                            + ",\"logp\":" + (adapted[v]-after.logZ()) + ",\"base_logp\":" + (f.base()[v]-base.logZ())
                            + ",\"hidden_sha256\":" + q(Step28.hashFloats(f.hidden())) + ",\"base_sha256\":" + q(Step28.hashFloats(f.base())));
                }
            }
        }
    }

    public static void main(String[] args) throws Exception {
        require(args.length == 4, "Expected checkpoint, heads, forced jobs and output");
        Path out = Path.of(args[3]);
        List<Head> heads = new ArrayList<>();
        for (String line : Files.readAllLines(Path.of(args[1]))) {
            String[] f = line.split("\t");
            Adapter a = Adapter.load(Path.of(f[3]));
            int step = Integer.parseInt(f[2]);
            require(a.rank == 8 && a.width == 4096 && a.updates == step && a.vocab==128256, "Unexpected head");
            heads.add(new Head(f[0],f[1],step,a));
        }
        require(heads.size() == 9,"Wrong number of heads");
        var work = new Evaluate31.Work();
        long start = System.nanoTime();
        try (var model = LlamaModel.open(Path.of(args[0]),512,LlamaModel.PrefillPrecision.PACKED);
             var forks = Files.newBufferedWriter(out.resolve("forks.jsonl"),StandardOpenOption.CREATE_NEW);
             var paths = Files.newBufferedWriter(out.resolve("branches.jsonl"),StandardOpenOption.CREATE_NEW)) {
            var tap = new Step28.HiddenTap(model);
            var jobs = Files.readAllLines(Path.of(args[2]));
            require(jobs.size()==12,"Expected 12 Bell prompts only");
            for (String line : jobs) trace(model,tap,heads,line.split("\t",-1),out,forks,paths,work);
        }
        Files.writeString(out.resolve("work.json"),"{\"wall_s\":" + (System.nanoTime()-start)*1e-9 + ",\"optimizer_steps\":0,\"capture\":" + work.json() + "}\n",StandardOpenOption.CREATE_NEW);
    }
}

import java.nio.file.Path;
import java.util.Arrays;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/** Use just the pinned GGUF vocabulary and merge table; no model/device initialization. */
public class TokenAudit {
    public static void main(String[] args) throws Exception {
        var tok = LlamaTokenizer.load(Path.of(args[0]));
        for (int i=1; i<args.length; i++) {
            String[] record = args[i].split("\\|", -1);
            String prefix = record[0] + " takes the";
            int[] base = tok.encode(prefix, false, true);
            int[] full = tok.encode(prefix + " " + record[1] + ".", false, true);
            if (full.length <= base.length + 1 ||
                !Arrays.equals(base, Arrays.copyOf(full, base.length)) ||
                !tok.decode(new int[]{full[full.length-1]}, false).equals(".")) throw new IllegalStateException(args[i]);
            System.out.println(args[i] + "\t" + Arrays.toString(Arrays.copyOfRange(full, base.length, full.length-1))
                + "\t" + full[full.length-1]);
        }
    }
}

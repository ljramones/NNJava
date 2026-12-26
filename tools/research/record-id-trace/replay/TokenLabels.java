import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Base64;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/** CPU-only token table for the first differing emitted token; no model or device. */
public final class TokenLabels {
    public static void main(String[] args) throws Exception {
        var tokenizer = LlamaTokenizer.load(Path.of(args[0]));
        for (String line : Files.readAllLines(Path.of(args[1]))) {
            int id = Integer.parseInt(line);
            String label = tokenizer.decode(new int[] { id }, true);
            String b64 = Base64.getEncoder().encodeToString(label.getBytes(StandardCharsets.UTF_8));
            System.out.println(id + "\t" + b64);
        }
    }
}

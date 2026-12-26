import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Base64;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/** Tokenize independently rendered complete prompts without opening a Metal model. */
public final class TokenCatalog {
    public static void main(String[] args) throws Exception {
        var tokenizer = LlamaTokenizer.load(Path.of(args[0]));
        try (BufferedReader input = Files.newBufferedReader(Path.of(args[1]));
             BufferedWriter output = Files.newBufferedWriter(Path.of(args[2]))) {
            for (String line; (line = input.readLine()) != null; ) {
                String[] parts = line.split("\t", -1);
                if (parts.length != 3) throw new IllegalArgumentException("Expected case, arm and text");
                String prompt = new String(Base64.getDecoder().decode(parts[2]), StandardCharsets.UTF_8);
                int[] tokens = tokenizer.encode(prompt, false, true);
                output.write(parts[0] + "\t" + parts[1] + "\t" + Arrays.toString(tokens));
                output.newLine();
            }
        }
    }
}

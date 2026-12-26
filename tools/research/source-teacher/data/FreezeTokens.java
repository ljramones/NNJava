import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Base64;
import java.util.stream.Collectors;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

public final class FreezeTokens {
    public static void main(String[] args) throws Exception {
        var tokenizer = LlamaTokenizer.load(Path.of(args[0]));
        var reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        for (String row; (row = reader.readLine()) != null; ) {
            String text = new String(Base64.getDecoder().decode(row), StandardCharsets.UTF_8);
            int[] ids = tokenizer.encode(text, false, true);
            System.out.println(Arrays.stream(ids).mapToObj(Integer::toString).collect(Collectors.joining(",")));
        }
    }
}

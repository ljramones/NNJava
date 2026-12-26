import org.dynamisengine.burrtoken.*;
import java.nio.file.Path;

/** Load a GGUF with BurrToken's own loader and print what it prepared. */
public class DefinitionId {
    public static void main(String[] args) throws Exception {
        var t = Tokenizer.load(Path.of(args[0]));
        System.out.println("definition_id " + t.definitionId());
        System.out.println("encoder_path " + t.encoderPath() + " vocabulary " + t.vocabularySize() + " bos " + t.bosTokenId() + " eos " + t.eosTokenId());
        System.out.println("library_version " + Tokenizer.libraryVersion().orElse("?"));
        System.out.println("plain 'Hello world 2026' " + java.util.Arrays.toString(t.encode("Hello world 2026", new EncodeOptions(false, false))));
    }
}

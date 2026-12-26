import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Base64;
import org.dynamisengine.nn.inference.llama31metal.LlamaTokenizer;

/** Independently retokenize the completed runs. Uses only GGUF tokenizer metadata on CPU. */
public final class TokenInputs34 {
    public static void main(String[] args) throws Exception {
        var tokenizer=LlamaTokenizer.load(Path.of(args[0]));
        for(String arg:Arrays.copyOfRange(args,1,args.length)) {
            Path input=Path.of(arg);
            for(String row:Files.readAllLines(input)) {
                var f=row.split("\t",-1);
                for(int i=3;i<f.length;i++) {
                    String rendered=new String(Base64.getDecoder().decode(f[i]),StandardCharsets.UTF_8);
                    int[] ids=tokenizer.encode(rendered,false,true);
                    System.out.println(input.getFileName()+"\t"+f[0]+"\t"+(i-3)+"\t"+Arrays.toString(ids));
                }
            }
        }
    }
}

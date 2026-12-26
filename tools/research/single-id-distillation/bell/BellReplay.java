import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import org.dynamisengine.nn.inference.llama31metal.LlamaModel;

public final class BellReplay {
    public static void main(String[] args) throws Exception {
        Path dst=Path.of(args[3]);
        var fields=Files.readString(Path.of(args[1])).strip().split("\t");
        var head=new Free33.Head("preference",fields[1],Adapter.load(Path.of(fields[2])));
        if (head.adapter().updates!=96) throw new IllegalArgumentException("Unexpected teaching step");
        try (var model=LlamaModel.open(Path.of(args[0]),512,Free33.PRECISION);
             var ans=Files.newBufferedWriter(dst.resolve("answers.jsonl"), StandardOpenOption.CREATE_NEW);
             var pos=Files.newBufferedWriter(dst.resolve("positions.jsonl"), StandardOpenOption.CREATE_NEW)) {
            var tap=new Step28.HiddenTap(model);
            for (String line:Files.readAllLines(Path.of(args[2]))) {
                var f=line.split("\t");
                var pair=new Free33.Pair(f[0],Evaluate31.text(f[1]),Evaluate31.text(f[2]));
                Free33.generate(model,tap,head,pair,true,Free33.Mode.paired,ans,pos);
                Free33.generate(model,tap,head,pair,false,Free33.Mode.paired,ans,pos);
            }
        }
    }
}

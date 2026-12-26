import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;

/** Compare reported Python pre-add terms with the unchanged Step 28 Java adapter. */
public final class CheckMarginRows {
    public static void main(String[] args) throws Exception {
        Path last = null;
        Adapter adapter = null;
        int checked = 0;
        for (String line : Files.readAllLines(Path.of(args[0]))) {
            String[] p = line.split("\t");
            Path snapshot = Path.of(p[0]);
            if (!snapshot.equals(last)) {
                adapter = Adapter.load(snapshot);
                last = snapshot;
            }
            float[] hidden = new float[adapter.width];
            ByteBuffer.wrap(Files.readAllBytes(Path.of(p[1]))).order(ByteOrder.LITTLE_ENDIAN)
                    .asFloatBuffer().get(hidden);
            float[] logits = new float[adapter.vocab];
            adapter.apply(logits, hidden);
            double observed = (double) logits[Integer.parseInt(p[2])] - logits[Integer.parseInt(p[3])];
            double expected = Double.parseDouble(p[4]);
            if (Double.compare(observed, expected) != 0) {
                throw new AssertionError(snapshot + " " + p[1] + " " + observed + " vs " + expected);
            }
            checked++;
        }
        System.out.println("Verified " + checked + " adapter-only margin corrections against Adapter.apply.");
    }
}

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

import org.dynamisengine.nn.backend.BackendProvider;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.ops.Ops;
import org.dynamisengine.nn.pretrained.GgufLlamaCheckpoint;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.tensor.Tensor;
import org.dynamisengine.nn.transformer.InferenceOptions;

/** Scratch diagnostic: teacher-forced trajectory against any reference payload (no oracle policy). */
public final class TierProbe {
    public static void main(String[] args) throws Exception {
        String provider = args[0], policy = args[1];
        Path gguf = Path.of(args[2]), reference = Path.of(args[3]);
        var dump = args.length > 4 ? new java.io.DataOutputStream(new java.io.BufferedOutputStream(Files.newOutputStream(Path.of(args[4])))) : null;
        var document = JsonDocuments.read(reference);
        var provenance = JsonDocuments.object(document.get("reference"), "reference");
        int vocabulary = Math.toIntExact(((Number) provenance.get("vocabulary_size")).longValue());
        byte[] bytes = Files.readAllBytes(reference.getParent().resolve((String) provenance.get("logits_file")));
        var logitsBuffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        var item = JsonDocuments.object(JsonDocuments.array(document.get("cases"), "cases").getFirst(), "case");
        int[] prompt = ints(item.get("ids")), generated = ints(item.get("generated_ids")), rows = ints(item.get("rows"));
        var options = switch (policy) {
            case "fp32" -> InferenceOptions.defaults();
            case "paged-fp16" -> InferenceOptions.pagedFp16();
            case "paged-fp16-replay" -> InferenceOptions.pagedFp16().withRecordedDecode();
            default -> throw new IllegalArgumentException(policy);
        };
        String device = ServiceLoader.load(BackendProvider.class).stream().map(ServiceLoader.Provider::get).filter(p -> p.id().equals(provider))
                .flatMap(p -> p.devices().stream()).filter(d -> d.id().startsWith("METAL:")).findFirst().orElseThrow().id();
        long violations = 0, compared = 0;
        double maximum = 0, sumSquares = 0, sumAbs = 0;
        boolean greedy = true;
        var perStep = new ArrayList<String>();
        try (var context = ExecutionContext.open(provider, device);
             var model = GgufLlamaCheckpoint.open(gguf).load(context, prompt.length + generated.length - 1)) {
            model.training(false);
            try (var session = model.newSession(1, options); var input = context.tensor(prompt, Shape.of(1, prompt.length))) {
                Tensor logits = session.prefill(input);
                try {
                    for (int step = 0; step < generated.length; step++) {
                        float[] actual;
                        try (var row = Ops.slice(logits, 1, logits.shape().dimension(1) - 1, logits.shape().dimension(1))) {
                            actual = row.toFloatArray();
                        }
                        if (dump != null) for (float f : actual) dump.writeInt(Integer.reverseBytes(Float.floatToRawIntBits(f)));
                        float[] expected = new float[vocabulary];
                        logitsBuffer.get(rows[step] * vocabulary, expected);
                        long bad = 0;
                        double largest = 0;
                        int best = 0;
                        for (int i = 0; i < vocabulary; i++) {
                            double error = Math.abs((double) actual[i] - expected[i]);
                            if (!(error <= .03 + .003 * Math.abs(expected[i]))) bad++;
                            largest = Math.max(largest, error);
                            sumSquares += error * error; sumAbs += error;
                            if (actual[i] > actual[best]) best = i;
                        }
                        if (best != generated[step]) greedy = false;
                        violations += bad;
                        compared += vocabulary;
                        maximum = Math.max(maximum, largest);
                        if (bad > 0) perStep.add(step + ":" + bad);
                        if (step + 1 < generated.length) {
                            try (var token = context.tensor(new int[]{generated[step]}, Shape.of(1, 1))) {
                                Tensor next = session.decode(token);
                                logits.close();
                                logits = next;
                            }
                        }
                    }
                } finally {
                    logits.close();
                }
            }
        }
        if (dump != null) dump.close();
        System.out.printf(Locale.ROOT, "provider=%s policy=%s reference=%s compared=%d violations=%d max_abs=%.6f greedy=%s steps=%s rms=%.7f mean_abs=%.7f%n",
                provider, policy, reference.getFileName(), compared, violations, maximum, greedy, perStep, Math.sqrt(sumSquares / compared), sumAbs / compared);
    }

    static int[] ints(Object value) throws Exception {
        var list = JsonDocuments.array(value, "ints");
        int[] result = new int[list.size()];
        for (int i = 0; i < result.length; i++) result[i] = Math.toIntExact(((Number) list.get(i)).longValue());
        return result;
    }
}

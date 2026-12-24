package org.dynamisengine.nn.tokenizers.burrtoken;

import org.dynamisengine.nn.tokenizers.EncodeOptions;
import org.dynamisengine.nn.tokenizers.Tokenizer;
import org.dynamisengine.nn.tokenizers.TokenizerAssets;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Opt-in parity with the replaced encoder on the real SmolLM2-135M file. NNJava's own BPE encoder was removed when
 * BurrToken became the only encoder; its output survives as a frozen fixture: the oracle exchange file written by
 * {@link SmolLm2ParityTest} at d5203c2, where the replaced encoder and BurrToken agreed on all 4,132 inputs in both
 * modes and Hugging Face tokenizers 0.22.2 agreed on every input it encoded. The fixture is pinned by SHA-256 and is
 * never regenerated from the code under test.
 * <p>
 * {@code -Dnnjava.smollm2.tokenizer=PATH} names the pinned tokenizer.json and {@code -Dnnjava.legacy.exchange=PATH}
 * the frozen file. Both encoders now in NNJava are checked: the built-in loader (TokenizerAssets.huggingFace, used by
 * TextModel and the fine-tuning route by default) and the pinned burrtoken provider.
 */
@EnabledIfSystemProperty(named = "nnjava.legacy.exchange", matches = ".+")
class FrozenEncoderParityTest {
    /** SHA-256 of smollm2-oracle-exchange-{scalar,vector}.jsonl from the d5203c2 qualification (identical files). */
    static final String FROZEN_SHA256 = "cf31d9187dc197353ff594fd6b567e51b1408a48bd1dd330b40d49a8c7d1b4c9";

    record Expected(int index, String category, String text, int[] plain, int[] special) {
    }

    @Test
    void theBuiltInLoaderAndTheProviderReproduceTheReplacedEncoderExactly() throws IOException {
        byte[] bytes = Files.readAllBytes(Path.of(System.getProperty("nnjava.legacy.exchange")));
        assertEquals(FROZEN_SHA256, BurrTokenTokenizer.sha256(bytes), "the frozen fixture must be the reviewed one");
        var expected = new ArrayList<Expected>();
        for (String line : new String(bytes, StandardCharsets.UTF_8).split("\n")) {
            expected.add(parse(line));
        }
        assertEquals(4132, expected.size());
        try (var builtIn = TokenizerAssets.huggingFace(SmolLm2ParityTest.tokenizerFile(), TokenizerAssets.Options.gpt2());
             var provider = SmolLm2ParityTest.burrtoken()) {
            assertEquals(Profile.SMOLLM2_135M.definitionId(), builtIn.provenance().get("definition_id"),
                    "the built-in loader converts the pinned file to the definition BurrToken qualified");
            assertEquals("smollm", builtIn.provenance().get("family"));
            boolean vector = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent();
            assertEquals(vector ? "VECTOR" : "SCALAR", builtIn.provenance().get("encoder_path"));
            String[] controls = builtIn.vocabulary().specialTokens().keySet().toArray(String[]::new);
            var special = EncodeOptions.plain().allowSpecial(controls);
            var mismatches = new ArrayList<String>();
            long ids = 0;
            int encoded = 0, refused = 0;
            for (var record : expected) {
                for (Tokenizer tokenizer : List.of(builtIn, provider)) {
                    String name = tokenizer == builtIn ? "built-in" : "provider";
                    ids += check(name + " plain", record, record.plain, outcome(tokenizer, record.text, EncodeOptions.plain()), mismatches);
                    ids += check(name + " special", record, record.special, outcome(tokenizer, record.text, special), mismatches);
                }
                if (record.plain == null) {
                    refused++;
                } else {
                    encoded++;
                }
            }
            assertEquals(List.of(), mismatches.subList(0, Math.min(20, mismatches.size())), mismatches.size() + " mismatches");
            // Counts of the frozen fixture itself: 360 inputs the replaced encoder refused in both modes.
            assertEquals(3772, encoded);
            assertEquals(360, refused);
            assertEquals(2 * 303_593, ids, "IDs compared over both routes");
        }
    }

    private static int[] outcome(Tokenizer tokenizer, String text, EncodeOptions options) {
        try {
            return tokenizer.encode(text, options);
        } catch (IllegalArgumentException refusedInput) {
            return null;
        }
    }

    private static long check(String route, Expected record, int[] want, int[] got, List<String> mismatches) {
        if (!Arrays.equals(want, got)) {
            mismatches.add(route + " #" + record.index + " " + record.category + ": want "
                    + (want == null ? "refusal" : want.length + " IDs") + ", got " + (got == null ? "refusal" : got.length + " IDs"));
        }
        return want == null ? 0 : want.length;
    }

    /** One line as SmolLm2ParityTest writes it: {"index":N,"category":"…","text":"…","plain":[…]|null,"special":[…]|null}. */
    static Expected parse(String line) {
        var cursor = new int[]{0};
        expect(line, cursor, "{\"index\":");
        int index = Integer.parseInt(until(line, cursor, ','));
        expect(line, cursor, ",\"category\":");
        String category = string(line, cursor);
        expect(line, cursor, ",\"text\":");
        String text = string(line, cursor);
        expect(line, cursor, ",\"plain\":");
        int[] plain = ids(line, cursor);
        expect(line, cursor, ",\"special\":");
        int[] special = ids(line, cursor);
        expect(line, cursor, "}");
        assertEquals(line.length(), cursor[0], "trailing data");
        return new Expected(index, category, text, plain, special);
    }

    private static void expect(String line, int[] cursor, String literal) {
        assertTrue(line.startsWith(literal, cursor[0]), () -> "expected " + literal + " at " + cursor[0]);
        cursor[0] += literal.length();
    }

    private static String until(String line, int[] cursor, char end) {
        int stop = line.indexOf(end, cursor[0]);
        String value = line.substring(cursor[0], stop);
        cursor[0] = stop;
        return value;
    }

    private static int[] ids(String line, int[] cursor) {
        if (line.startsWith("null", cursor[0])) {
            cursor[0] += 4;
            return null;
        }
        expect(line, cursor, "[");
        int stop = line.indexOf(']', cursor[0]);
        String body = line.substring(cursor[0], stop);
        cursor[0] = stop + 1;
        return body.isEmpty() ? new int[0] : Arrays.stream(body.split(",")).mapToInt(Integer::parseInt).toArray();
    }

    /** A JSON string; escaped unpaired surrogates are kept as they are, since some inputs exist to be refused. */
    private static String string(String line, int[] cursor) {
        expect(line, cursor, "\"");
        var text = new StringBuilder();
        while (true) {
            char ch = line.charAt(cursor[0]++);
            if (ch == '"') {
                return text.toString();
            }
            if (ch != '\\') {
                text.append(ch);
                continue;
            }
            char escape = line.charAt(cursor[0]++);
            switch (escape) {
                case '"', '\\', '/' -> text.append(escape);
                case 'b' -> text.append('\b');
                case 'f' -> text.append('\f');
                case 'n' -> text.append('\n');
                case 'r' -> text.append('\r');
                case 't' -> text.append('\t');
                case 'u' -> {
                    text.append((char) Integer.parseInt(line.substring(cursor[0], cursor[0] + 4), 16));
                    cursor[0] += 4;
                }
                default -> fail("bad escape \\" + escape);
            }
        }
    }
}

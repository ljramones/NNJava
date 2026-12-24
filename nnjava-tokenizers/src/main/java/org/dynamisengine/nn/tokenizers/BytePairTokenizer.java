package org.dynamisengine.nn.tokenizers;

import org.dynamisengine.burrtoken.TokenizerDefinition;
import org.dynamisengine.burrtoken.TokenizerFailure;

import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.regex.Pattern;

/**
 * Byte-level BPE encoded by BurrToken. NNJava owns the vocabulary, the special-token policy (including subsets of
 * allowed spellings), optional normalization, BOS/EOS framing and decoding; BurrToken owns splitting, under a named
 * family, and ranked merging. Defaults to a complete byte alphabet and the {@code gpt-2} family.
 */
public final class BytePairTokenizer implements Tokenizer {
    /** The splitting families BurrToken 2.0.0 accepts for a byte-level BPE definition. */
    public static final Set<String> FAMILIES = Set.of("gpt-2", "smollm", "qwen2", "gpt-4o");
    private static final org.dynamisengine.burrtoken.EncodeOptions ORDINARY = new org.dynamisengine.burrtoken.EncodeOptions(false, false, false);
    private static final String[] SYMBOLS = byteSymbols();

    private final org.dynamisengine.burrtoken.Tokenizer engine;
    private final Vocabulary vocabulary;
    private final TextNormalization normalization;
    private final Map<String, String> provenance;

    private BytePairTokenizer(Builder builder) {
        int[] byteIds = builder.byteIds.clone();
        var rules = List.copyOf(builder.rules);
        normalization = Objects.requireNonNull(builder.normalization);
        int alphabetSize = 0;
        for (int id : byteIds) {
            if (id < -1) {
                throw new IllegalArgumentException("Byte IDs must be nonnegative or -1 for an absent byte");
            }
            if (id >= 0) {
                alphabetSize++;
            }
        }
        int size = Math.addExact(alphabetSize, Math.addExact(rules.size(), builder.specials.size()));
        byte[][] pieces = new byte[size][];
        var normalPieces = new HashMap<String, Integer>();
        var pairs = new HashSet<Long>();
        for (int b = 0; b < 256; b++) {
            if (byteIds[b] >= 0) {
                define(pieces, byteIds[b], new byte[]{(byte) b}, normalPieces);
            }
        }
        String[] merges = new String[rules.size()];
        for (int rank = 0; rank < rules.size(); rank++) {
            var rule = rules.get(rank);
            int left = Objects.checkIndex(rule.left, size), right = Objects.checkIndex(rule.right, size);
            if (pieces[left] == null || pieces[right] == null) {
                throw new IllegalArgumentException("Merge components must be bytes or earlier merged tokens");
            }
            byte[] merged = Arrays.copyOf(pieces[left], Math.addExact(pieces[left].length, pieces[right].length));
            System.arraycopy(pieces[right], 0, merged, pieces[left].length, pieces[right].length);
            define(pieces, rule.result, merged, normalPieces);
            if (!pairs.add((long) left << 32 | Integer.toUnsignedLong(right))) {
                throw new IllegalArgumentException("Duplicate BPE merge pair");
            }
            merges[rank] = symbols(pieces[left]) + " " + symbols(pieces[right]);
        }
        builder.specials.forEach((id, text) -> {
            Objects.checkIndex(id, size);
            TextNormalization.requireScalarText(text);
            if (text.isEmpty() || pieces[id] != null) {
                throw new IllegalArgumentException("Invalid or duplicate special token ID");
            }
            pieces[id] = text.getBytes(StandardCharsets.UTF_8);
        });
        vocabulary = new Vocabulary(pieces, builder.specials, builder.bos, builder.eos);
        String[] tokens = new String[size];
        int[] types = new int[size];
        for (int id = 0; id < size; id++) {
            boolean control = vocabulary.isSpecial(id);
            tokens[id] = control ? builder.specials.get(id) : symbols(pieces[id]);
            types[id] = control ? 3 : 1;
        }
        try {
            engine = org.dynamisengine.burrtoken.Tokenizer.prepare(
                    new TokenizerDefinition("gpt2", builder.family, Map.of(), tokens, types, merges, builder.bos, builder.eos));
        } catch (IllegalArgumentException refused) {
            throw new IllegalArgumentException("BurrToken refused the tokenizer definition: " + describe(refused), refused);
        }
        var record = new TreeMap<String, String>();
        record.put("encoder", "burrtoken");
        record.put("family", builder.family);
        record.put("definition_id", engine.definitionId());
        record.put("encoder_path", engine.encoderPath().name());
        record.put("normalization", normalization.name());
        provenance = Collections.unmodifiableSortedMap(record);
    }

    private static void define(byte[][] pieces, int id, byte[] bytes, Map<String, Integer> seen) {
        Objects.checkIndex(id, pieces.length);
        if (pieces[id] != null || seen.put(new String(bytes, StandardCharsets.ISO_8859_1), id) != null) {
            throw new IllegalArgumentException("Duplicate normal token ID or byte spelling");
        }
        pieces[id] = bytes;
    }

    public static Builder builder() {
        return new Builder();
    }

    @Override
    public Vocabulary vocabulary() {
        return vocabulary;
    }

    @Override
    public TokenDecoder newDecoder(DecodeOptions options) {
        return new Utf8TokenDecoder(vocabulary, options);
    }

    /** The encoder, family, BurrToken definition identity (computed at load) and encoder route. */
    @Override
    public Map<String, String> provenance() {
        return provenance;
    }

    @Override
    public int[] encode(String text, EncodeOptions options) {
        Objects.requireNonNull(text);
        Objects.requireNonNull(options);
        TextNormalization.requireScalarText(text);
        if (!vocabulary.specialTokens().keySet().containsAll(options.allowedSpecial())) {
            throw new IllegalArgumentException("Unknown allowed special token spelling");
        }
        var result = new ArrayList<Integer>();
        int bos = options.addBos() ? vocabulary.bosTokenId().orElseThrow(() -> new IllegalArgumentException("No BOS token configured")) : -1;
        int eos = options.addEos() ? vocabulary.eosTokenId().orElseThrow(() -> new IllegalArgumentException("No EOS token configured")) : -1;
        if (bos != -1) {
            result.add(bos);
        }
        int start = 0;
        if (!options.allowedSpecial().isEmpty()) {
            String pattern = String.join("|", options.allowedSpecial().stream().sorted(Comparator.comparingInt(String::length).reversed().thenComparing(Comparator.naturalOrder())).map(Pattern::quote).toList());
            var matcher = Pattern.compile(pattern).matcher(text);
            while (matcher.find()) {
                ordinary(text.substring(start, matcher.start()), result);
                result.add(vocabulary.specialTokens().get(matcher.group()));
                start = matcher.end();
            }
        }
        ordinary(text.substring(start), result);
        if (eos != -1) {
            result.add(eos);
        }
        return result.stream().mapToInt(Integer::intValue).toArray();
    }

    /** Text between allowed specials: normalized here, then split and merged by BurrToken with controls as plain text. */
    private void ordinary(String text, ArrayList<Integer> result) {
        String normalized = normalization.apply(text);
        if (normalized.isEmpty()) {
            return;
        }
        try {
            for (int id : engine.encode(normalized, ORDINARY)) {
                result.add(id);
            }
        } catch (IllegalArgumentException refused) {
            throw new IllegalArgumentException("BurrToken refused the text: " + describe(refused), refused);
        }
    }

    private static String describe(RuntimeException failure) {
        if (failure instanceof TokenizerFailure detail) {
            String place = detail.position() >= 0 ? " at " + detail.unit() + " " + detail.position() : "";
            return detail.code() + place + ": " + failure.getMessage();
        }
        return failure.getMessage();
    }

    private static String symbols(byte[] bytes) {
        var text = new StringBuilder(bytes.length);
        for (byte b : bytes) {
            text.append(SYMBOLS[b & 255]);
        }
        return text.toString();
    }

    // GPT-2's reversible bytes_to_unicode alphabet, the spelling BurrToken definitions use for byte-level tokens.
    static String[] byteSymbols() {
        String[] symbols = new String[256];
        int extra = 0;
        for (int b = 0; b < 256; b++) {
            boolean direct = b >= 33 && b <= 126 || b >= 161 && b <= 172 || b >= 174;
            symbols[b] = Character.toString(direct ? b : 256 + extra++);
        }
        return symbols;
    }

    private record Rule(int left, int right, int result) {
    }

    public static final class Builder {
        private final List<Rule> rules = new ArrayList<>();
        private final Map<Integer, String> specials = new LinkedHashMap<>();
        private int[] byteIds = java.util.stream.IntStream.range(0, 256).toArray();
        private int bos = -1, eos = -1;
        private TextNormalization normalization = TextNormalization.NONE;
        private String family = "gpt-2";

        private Builder() {
        }

        /**
         * A 256-entry byte-to-ID table; -1 explicitly marks an unavailable byte, which fails encoding.
         */
        public Builder byteTokenIds(int... ids) {
            if (ids.length != 256) {
                throw new IllegalArgumentException("Exactly 256 byte IDs required");
            }
            byteIds = ids.clone();
            return this;
        }

        public Builder merge(int left, int right, int result) {
            rules.add(new Rule(left, right, result));
            return this;
        }

        public Builder specialToken(int id, String spelling) {
            if (specials.putIfAbsent(id, Objects.requireNonNull(spelling)) != null) {
                throw new IllegalArgumentException("Duplicate special token ID");
            }
            return this;
        }

        public Builder bosTokenId(int value) {
            bos = value;
            return this;
        }

        public Builder eosTokenId(int value) {
            eos = value;
            return this;
        }

        public Builder normalization(TextNormalization value) {
            normalization = Objects.requireNonNull(value);
            return this;
        }

        /**
         * BurrToken's splitting family, one of {@link #FAMILIES}; merges never cross the pieces it produces.
         */
        public Builder family(String value) {
            if (!FAMILIES.contains(Objects.requireNonNull(value))) {
                throw new IllegalArgumentException("Unsupported splitting family " + value + "; supported: " + new TreeSet<>(FAMILIES));
            }
            family = value;
            return this;
        }

        public BytePairTokenizer build() {
            return new BytePairTokenizer(this);
        }
    }
}

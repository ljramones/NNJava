package org.dynamisengine.nn.tokenizers.burrtoken;

import org.dynamisengine.burrtoken.TokenizerFailure;
import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.tokenizers.DecodeOptions;
import org.dynamisengine.nn.tokenizers.EncodeOptions;
import org.dynamisengine.nn.tokenizers.TokenDecoder;
import org.dynamisengine.nn.tokenizers.Tokenizer;
import org.dynamisengine.nn.tokenizers.TokenizerAssets;
import org.dynamisengine.nn.tokenizers.Vocabulary;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.jar.JarFile;

/**
 * BurrToken encodes; NNJava's own reading of the same pinned file supplies the vocabulary and the decoder. Loading
 * fails unless the two agree on every ID's bytes, every control and BOS/EOS, so callers keep NNJava's vocabulary and
 * decoding contract and only the encoder changes. Encoding is strict: missing bytes and unpaired surrogates are
 * refused, special spellings are parsed only when all of them are allowed, BOS is added only on request and EOS is
 * appended by NNJava. Immutable and safe to share; each call has its own encoder scratch space.
 */
final class BurrTokenTokenizer implements Tokenizer {
    /** The reviewed BurrToken release this adapter is qualified with. */
    static final String QUALIFIED_VERSION = "2.0.0";

    private final org.dynamisengine.burrtoken.Tokenizer burr;
    private final Tokenizer reference;
    private final Vocabulary vocabulary;
    private final int eos;
    private final Map<String, String> provenance;

    private BurrTokenTokenizer(org.dynamisengine.burrtoken.Tokenizer burr, Tokenizer reference, Map<String, String> provenance) {
        this.burr = burr;
        this.reference = reference;
        this.vocabulary = reference.vocabulary();
        this.eos = vocabulary.eosTokenId().orElseThrow();
        this.provenance = java.util.Collections.unmodifiableSortedMap(new java.util.TreeMap<>(provenance)); // stable key order
    }

    static BurrTokenTokenizer load(Profile profile, Path file) throws IOException {
        var artifact = artifact();
        String version = artifact.remove("library_version");
        if (!QUALIFIED_VERSION.equals(version)) {
            throw new IOException("BurrToken " + version + " is not the qualified " + QUALIFIED_VERSION);
        }
        byte[] bytes = readBounded(file);
        String fileHash = sha256(bytes);
        if (!profile.fileSha256().equals(fileHash)) {
            throw new IOException("Tokenizer file differs from the pinned " + profile.name() + " file: sha256 " + fileHash);
        }
        var document = JsonDocuments.parse(bytes);
        org.dynamisengine.burrtoken.Tokenizer burr;
        try {
            burr = org.dynamisengine.burrtoken.Tokenizer.prepare(profile.definition(document), profile.definitionId());
        } catch (IllegalArgumentException failure) {
            throw new IOException("BurrToken refused the " + profile.name() + " definition: " + describe(failure), failure);
        }
        var reference = TokenizerAssets.huggingFace(file, TokenizerAssets.Options.gpt2());
        try {
            if (!fileHash.equals(sha256(readBounded(file)))) {
                throw new IOException("Tokenizer file changed while loading");
            }
            requireSameTable(burr, reference.vocabulary());
            var provenance = new LinkedHashMap<String, String>();
            provenance.put("provider", BurrTokenProvider.ID);
            provenance.put("profile", profile.name());
            provenance.put("library", "org.dynamisengine:burrtoken");
            provenance.put("library_version", version);
            provenance.putAll(artifact);
            provenance.put("definition_id", burr.definitionId());
            provenance.put("tokenizer_file_sha256", fileHash);
            provenance.put("encoder_path", burr.encoderPath().name());
            provenance.put("options", "strict: missing bytes and unpaired surrogates refused; specials parsed only when all are allowed;"
                    + " BOS only on request; EOS appended by NNJava");
            return new BurrTokenTokenizer(burr, reference, provenance);
        } catch (IOException | RuntimeException failure) {
            reference.close();
            throw failure;
        }
    }

    /** Every ID: identical bytes, the same control flag, and the same BOS and EOS. */
    private static void requireSameTable(org.dynamisengine.burrtoken.Tokenizer burr, Vocabulary vocabulary) throws IOException {
        if (burr.vocabularySize() != vocabulary.size()) {
            throw new IOException("Vocabulary sizes differ: BurrToken " + burr.vocabularySize() + ", NNJava " + vocabulary.size());
        }
        for (int id = 0; id < vocabulary.size(); id++) {
            byte[] rendered = burr.tokenBytes(id, true);
            boolean control = !Arrays.equals(rendered, burr.tokenBytes(id, false));
            if (!Arrays.equals(rendered, vocabulary.tokenBytes(id)) || control != vocabulary.isSpecial(id)) {
                throw new IOException("BurrToken and NNJava disagree on token ID " + id);
            }
        }
        if (vocabulary.bosTokenId().orElse(-1) != burr.bosTokenId() || vocabulary.eosTokenId().orElse(-1) != burr.eosTokenId()) {
            throw new IOException("BurrToken and NNJava disagree on BOS or EOS");
        }
    }

    @Override
    public Vocabulary vocabulary() {
        return vocabulary;
    }

    @Override
    public int[] encode(String text, EncodeOptions options) {
        Objects.requireNonNull(text);
        Objects.requireNonNull(options);
        requireScalarText(text);
        var specials = vocabulary.specialTokens().keySet();
        if (!specials.containsAll(options.allowedSpecial())) {
            throw new IllegalArgumentException("Unknown allowed special token spelling");
        }
        boolean parseSpecial = !options.allowedSpecial().isEmpty();
        if (parseSpecial && !options.allowedSpecial().equals(specials)) {
            throw new IllegalArgumentException("BurrToken parses all " + specials.size()
                    + " control spellings or none; a subset of allowed specials is unsupported");
        }
        int[] ids;
        try {
            ids = burr.encode(text, new org.dynamisengine.burrtoken.EncodeOptions(options.addBos(), parseSpecial, false));
        } catch (IllegalArgumentException | IndexOutOfBoundsException failure) {
            if (failure instanceof TokenizerFailure) {
                throw new IllegalArgumentException("BurrToken refused the text: " + describe(failure), failure);
            }
            throw failure;
        }
        if (options.addEos()) {
            ids = Arrays.copyOf(ids, ids.length + 1);
            ids[ids.length - 1] = eos;
        }
        return ids;
    }

    @Override
    public TokenDecoder newDecoder(DecodeOptions options) {
        return reference.newDecoder(options);
    }

    @Override
    public Map<String, String> provenance() {
        return provenance;
    }

    /** The BurrToken encoder route actually taken: VECTOR, SCALAR or REFERENCE. */
    String encoderPath() {
        return burr.encoderPath().name();
    }

    String definitionId() {
        return burr.definitionId();
    }

    @Override
    public void close() {
        reference.close();
    }

    private static String describe(RuntimeException failure) {
        if (failure instanceof TokenizerFailure detail) {
            String place = detail.position() >= 0 ? " at " + detail.unit() + " " + detail.position() : "";
            return detail.code() + place + ": " + failure.getMessage();
        }
        return failure.toString();
    }

    /** NNJava's rule: Unicode scalar text only, so both encoders refuse the same inputs at the same boundary. */
    private static void requireScalarText(String text) {
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (Character.isHighSurrogate(c)) {
                if (++i == text.length() || !Character.isLowSurrogate(text.charAt(i))) {
                    throw new IllegalArgumentException("Unpaired UTF-16 surrogate at UTF-16 index " + (i - 1));
                }
            } else if (Character.isLowSurrogate(c)) {
                throw new IllegalArgumentException("Unpaired UTF-16 surrogate at UTF-16 index " + i);
            }
        }
    }

    private static byte[] readBounded(Path file) throws IOException {
        try (InputStream input = Files.newInputStream(file)) {
            byte[] bytes = input.readNBytes(JsonDocuments.MAX_BYTES + 1);
            if (bytes.length > JsonDocuments.MAX_BYTES) {
                throw new IOException("Tokenizer file exceeds " + JsonDocuments.MAX_BYTES + " bytes");
            }
            return bytes;
        }
    }

    /**
     * The BurrToken artifact actually loaded: its version, its location's SHA-256 and its recorded source revision.
     * BurrToken's libraryVersion() reads the package's Implementation-Version, which Java defines only on the class
     * path; in a named or automatic module it is empty, so the version then comes from the loaded JAR's own manifest.
     * The source of the version is recorded; nothing is inferred from a file or module name.
     */
    private static Map<String, String> artifact() {
        var result = new LinkedHashMap<String, String>();
        var packaged = org.dynamisengine.burrtoken.Tokenizer.libraryVersion();
        result.put("library_version", packaged.orElse("unknown"));
        result.put("library_version_source", packaged.isPresent() ? "package" : "unavailable");
        try {
            var source = org.dynamisengine.burrtoken.Tokenizer.class.getProtectionDomain().getCodeSource();
            Path location = source == null ? null : Path.of(source.getLocation().toURI());
            if (location != null && Files.isRegularFile(location)) {
                result.put("library_artifact_sha256", sha256(Files.readAllBytes(location)));
                try (var jar = new JarFile(location.toFile())) {
                    var manifest = jar.getManifest();
                    var attributes = manifest == null ? null : manifest.getMainAttributes();
                    String revision = attributes == null ? null : attributes.getValue("Burr-Source-Revision");
                    String declared = attributes == null ? null : attributes.getValue("Implementation-Version");
                    result.put("library_source_revision", revision == null ? "unrecorded" : revision);
                    if (packaged.isEmpty() && declared != null) {
                        result.put("library_version", declared);
                        result.put("library_version_source", "jar-manifest");
                    }
                }
                return result;
            }
        } catch (IOException | java.net.URISyntaxException | SecurityException | IllegalArgumentException unavailable) {
            // Reported below: provenance never guesses an artifact.
        }
        result.put("library_artifact_sha256", "unavailable");
        result.put("library_source_revision", "unavailable");
        return result;
    }

    static String sha256(byte[] bytes) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException(impossible);
        }
    }
}

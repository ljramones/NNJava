package org.dynamisengine.nn.tokenizers.burrtoken;

import org.dynamisengine.nn.formats.JsonDocuments;
import org.dynamisengine.nn.tokenizers.EncodeOptions;
import org.dynamisengine.nn.tokenizers.Tokenizer;
import org.dynamisengine.nn.tokenizers.TokenizerAssets;
import org.dynamisengine.nn.tokenizers.TokenizerProviders;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executors;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Always runs: wiring, exact configuration, pins and refusals, on an invented SmolLM2-shaped tokenizer file. Real
 * SmolLM2-135M parity is {@link SmolLm2ParityTest} (opt-in, needs the pinned local tokenizer.json).
 */
class BurrTokenProviderTest {
    @TempDir
    Path directory;

    /** The synthetic file pinned the way a real profile is: by its bytes and BurrToken's definition identity. */
    private Profile synthetic(Path file) throws IOException {
        var unpinned = new Profile("synthetic", "", "", "smollm", "<|endoftext|>");
        var document = JsonDocuments.read(file);
        String definitionId = org.dynamisengine.burrtoken.Tokenizer.prepare(unpinned.definition(document)).definitionId();
        return new Profile("synthetic", BurrTokenTokenizer.sha256(Files.readAllBytes(file)), definitionId, "smollm", "<|endoftext|>");
    }

    @Test
    void providerIsRegisteredBesideTheBuiltInProvidersAndChosenOnlyById() {
        assertTrue(TokenizerProviders.available().containsAll(List.of("burrtoken", "utf8-bytes")));
        assertFalse(TokenizerProviders.available().contains("gpt2-files"), "removed with the old encoder");
    }

    @Test
    void configurationIsExactAndProfilesAreNeverGuessedFromAFamilyName() throws IOException {
        Path file = SyntheticTokenizer.write(directory);
        String path = file.toString();
        assertThrows(IllegalArgumentException.class, () -> TokenizerProviders.create("burrtoken", Map.of()));
        assertThrows(IllegalArgumentException.class, () -> TokenizerProviders.create("burrtoken", Map.of("profile", "smollm2-135m")));
        assertThrows(IllegalArgumentException.class, () -> TokenizerProviders.create("burrtoken",
                Map.of("profile", "smollm2-135m", "tokenizer", path, "skipMissingBytes", "true")));
        for (String name : List.of("smollm2", "SmolLM2-135M", "smollm", "gpt2", "")) {
            var failure = assertThrows(IllegalArgumentException.class,
                    () -> TokenizerProviders.create("burrtoken", Map.of("profile", name, "tokenizer", path)));
            assertTrue(failure.getMessage().contains("Unsupported burrtoken profile"), failure::getMessage);
        }
        assertThrows(IllegalArgumentException.class, () -> TokenizerProviders.create("burr-token", Map.of()));
    }

    @Test
    void theRealProfileRefusesAnyFileButThePinnedOneWithoutFallingBack() throws IOException {
        Path file = SyntheticTokenizer.write(directory);
        var failure = assertThrows(UncheckedIOException.class,
                () -> TokenizerProviders.create("burrtoken", Map.of("profile", "smollm2-135m", "tokenizer", file.toString())));
        assertTrue(failure.getCause().getMessage().contains("differs from the pinned smollm2-135m file"), failure::getMessage);
    }

    @Test
    void alteredMergeOrderOrTokenIdIsRefusedByTheDefinitionPin() throws IOException {
        Path original = SyntheticTokenizer.write(directory);
        var pinned = synthetic(original);
        // Same tokens, two merge ranks exchanged: the file pin is satisfied, BurrToken's identity is not.
        Path merges = SyntheticTokenizer.write(Files.createDirectory(directory.resolve("merges")), SyntheticTokenizer.swappedMerges(0, 1), Map.of());
        var mergeProfile = new Profile("synthetic", BurrTokenTokenizer.sha256(Files.readAllBytes(merges)), pinned.definitionId(), "smollm", "<|endoftext|>");
        var mergeFailure = assertThrows(IOException.class, () -> BurrTokenTokenizer.load(mergeProfile, merges));
        assertTrue(mergeFailure.getMessage().contains("IDENTITY_MISMATCH"), mergeFailure::getMessage);
        // Two token IDs exchanged.
        Path ids = SyntheticTokenizer.write(Files.createDirectory(directory.resolve("ids")), SyntheticTokenizer.MERGES, Map.of(10, 11, 11, 10));
        var idProfile = new Profile("synthetic", BurrTokenTokenizer.sha256(Files.readAllBytes(ids)), pinned.definitionId(), "smollm", "<|endoftext|>");
        var idFailure = assertThrows(IOException.class, () -> BurrTokenTokenizer.load(idProfile, ids));
        assertTrue(idFailure.getMessage().contains("IDENTITY_MISMATCH"), idFailure::getMessage);
        // A different BurrToken rule set for the same file is a different definition too.
        var wrongRules = new Profile("synthetic", pinned.fileSha256(), pinned.definitionId(), "gpt-2", "<|endoftext|>");
        assertThrows(IOException.class, () -> BurrTokenTokenizer.load(wrongRules, original));
        // The original still loads.
        try (var tokenizer = BurrTokenTokenizer.load(pinned, original)) {
            assertEquals(pinned.definitionId(), tokenizer.definitionId());
        }
    }

    @Test
    void parityWithNNJavaOnEveryInputCategoryAndEncodeMode() throws IOException {
        Path file = SyntheticTokenizer.write(directory);
        try (var legacy = TokenizerAssets.huggingFace(file, TokenizerAssets.Options.gpt2());
             var candidate = BurrTokenTokenizer.load(synthetic(file), file)) {
            var inputs = new ArrayList<>(ParityInputs.fixed());
            inputs.addAll(ParityInputs.generated(1500));
            var summary = ParityHarness.compare(legacy, candidate, inputs, null);
            assertEquals(List.of(), summary.divergences, () -> ParityHarness.report(summary));
            assertEquals(0, summary.reconstructionFailures);
            assertTrue(summary.encoded() > 5000 && summary.refused() > 50, () -> ParityHarness.report(summary));
            // Exactly the two inputs holding the absent bytes 0x04 and 0x7F are refused by both, never skipped.
            assertEquals(2, summary.counts.get("control-or-missing-byte|plain")[1]);
            assertEquals(6, summary.counts.get("control-or-missing-byte|plain")[0]);
            assertEquals(30, summary.counts.get("unpaired-surrogate|plain")[1] + summary.counts.get("unpaired-surrogate|bos")[1]
                    + summary.counts.get("unpaired-surrogate|eos")[1] + summary.counts.get("unpaired-surrogate|bos+eos")[1]
                    + summary.counts.get("unpaired-surrogate|special")[1] + summary.counts.get("unpaired-surrogate|special+bos")[1]);
        }
    }

    @Test
    void specialsAreAllOrNoneBosIsExplicitAndDuplicatesAreVisible() throws IOException {
        Path file = SyntheticTokenizer.write(directory);
        try (var legacy = TokenizerAssets.huggingFace(file, TokenizerAssets.Options.gpt2());
             var candidate = BurrTokenTokenizer.load(synthetic(file), file)) {
            int bos = candidate.vocabulary().bosTokenId().orElseThrow();
            assertNotEquals(bos, candidate.encode("<|endoftext|>hello")[0], "plain text never gains a BOS or a control");
            var subset = assertThrows(IllegalArgumentException.class,
                    () -> candidate.encode("<|im_start|>x", EncodeOptions.plain().allowSpecial("<|im_start|>")));
            assertTrue(subset.getMessage().contains("subset"), subset::getMessage);
            legacy.encode("<|im_start|>x", EncodeOptions.plain().allowSpecial("<|im_start|>")); // legacy alone can, by design
            assertThrows(IllegalArgumentException.class, () -> candidate.encode("x", EncodeOptions.plain().allowSpecial("<unknown>")));
            var all = EncodeOptions.plain().allowSpecial(SyntheticTokenizer.CONTROLS.toArray(String[]::new)).withBos();
            int[] doubled = candidate.encode("<|endoftext|>hello", all);
            assertArrayEquals(legacy.encode("<|endoftext|>hello", all), doubled);
            assertEquals(List.of(bos, bos), List.of(doubled[0], doubled[1]), "a requested BOS is never merged with a literal one");
        }
    }

    @Test
    void decodingIsNNJavasOwnAndProvenanceNamesTheArtifactActuallyLoaded() throws IOException {
        Path file = SyntheticTokenizer.write(directory);
        var profile = synthetic(file);
        try (var legacy = TokenizerAssets.huggingFace(file, TokenizerAssets.Options.gpt2());
             var candidate = BurrTokenTokenizer.load(profile, file)) {
            String text = "hello world<|im_end|> caf\u00e9 \ud83d\ude00";
            var all = EncodeOptions.plain().allowSpecial(SyntheticTokenizer.CONTROLS.toArray(String[]::new));
            int[] ids = candidate.encode(text, all);
            assertEquals(legacy.decode(ids), candidate.decode(ids));
            assertEquals(legacy.decode(ids, new org.dynamisengine.nn.tokenizers.DecodeOptions(false)),
                    candidate.decode(ids, new org.dynamisengine.nn.tokenizers.DecodeOptions(false)));
            var provenance = candidate.provenance();
            assertEquals("burrtoken", provenance.get("provider"));
            assertEquals("2.0.0", provenance.get("library_version"));
            // Surefire runs on the class path, where the package carries the version; the module-path route records jar-manifest.
            assertEquals("package", provenance.get("library_version_source"));
            assertEquals(List.copyOf(new java.util.TreeSet<>(provenance.keySet())), List.copyOf(provenance.keySet()), "stable key order");
            assertEquals(profile.definitionId(), provenance.get("definition_id"));
            assertEquals(profile.fileSha256(), provenance.get("tokenizer_file_sha256"));
            // The invented vocabulary does not fit BurrToken's packed layout, so it takes the reference path; the real
            // profile's packed scalar and vector routes are checked in SmolLm2ParityTest.
            assertEquals(candidate.encoderPath(), provenance.get("encoder_path"));
            assertEquals("REFERENCE", provenance.get("encoder_path"));
            // The built-in loader encodes with BurrToken too, and must convert the same file to the same definition.
            assertEquals("burrtoken", legacy.provenance().get("encoder"));
            assertEquals(profile.definitionId(), legacy.provenance().get("definition_id"));
        }
    }

    /** Resolved from Maven: the reviewed release binary, not a rebuild or a similarly named artifact. */
    @Test
    void theBurrTokenArtifactOnTheClasspathIsTheReviewedRelease() throws IOException {
        Path file = SyntheticTokenizer.write(directory);
        try (var candidate = BurrTokenTokenizer.load(synthetic(file), file)) {
            assertEquals("9d17ff6dbfd8dbecbaad040815b66d820c5384f31f84605a64e792c93e2692e4", candidate.provenance().get("library_artifact_sha256"));
            assertEquals("5f89191fe3cada30c327599b179fd2a2f04aced7", candidate.provenance().get("library_source_revision"));
        }
    }

    private static String outcome(Tokenizer tokenizer, String text) {
        try {
            return java.util.Arrays.toString(tokenizer.encode(text));
        } catch (IllegalArgumentException refused) {
            return "refused: " + refused.getMessage();
        }
    }

    @Test
    void sharedTokenizerIsDeterministicUnderParallelEncoding() throws Exception {
        Path file = SyntheticTokenizer.write(directory);
        var inputs = ParityInputs.generated(800);
        try (Tokenizer candidate = BurrTokenTokenizer.load(synthetic(file), file); var pool = Executors.newFixedThreadPool(8)) {
            var serial = new ArrayList<String>();
            for (var input : inputs) {
                serial.add(outcome(candidate, input.text()));
            }
            var futures = inputs.stream().map(input -> pool.submit(() -> outcome(candidate, input.text()))).toList();
            for (int i = 0; i < inputs.size(); i++) {
                assertEquals(serial.get(i), futures.get(i).get(), "input " + i);
            }
        }
    }
}

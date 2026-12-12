package org.dynamisengine.nn.bench;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.*;

import org.dynamisengine.nn.formats.JsonDocuments;

/**
 * Checks identity, provenance and complete vocabulary rows before any benchmark can be reported.
 */
final class BenchmarkReference {
    final Map<String, Object> document;
    final List<Case> cases;
    final int vocabulary, capacity;
    final String digest;
    final boolean quantized;
    final String weightDigest;
    /** Whether this is the declared precision-matched reference of the exact tier's Q4_0/FP16 gate. */
    final boolean precisionMatched;
    private final ByteBuffer logits;
    BenchmarkReference(Path model, Path reference) throws Exception {
        this(model, reference, null);
    }
    BenchmarkReference(Path model, Path reference, Path gguf) throws Exception {
        this(model, reference, gguf, false);
    }

    /**
     * @param exactTierQuantizedPaged whether the worker runs the exact tier (DynamisGPU reproducible mode) with Q4_0
     *                                weights and the paged FP16 cache; only then may a declared precision-matched
     *                                reference replace the original FP32-attention oracle
     */
    BenchmarkReference(Path model, Path reference, Path gguf, boolean exactTierQuantizedPaged) throws Exception {
        document = JsonDocuments.read(reference);
        Map<String, Object> manifest;
        try (var input = BenchmarkReference.class.getResourceAsStream("/smollm2-135m.json")) {
            if (input == null) {
                throw new IOException("Missing pinned model manifest");
            }
            manifest = JsonDocuments.parse(input.readAllBytes());
        }
        if (number(document, "schema") != 1 || !Objects.equals(manifest.get("model"), document.get("model"))
                || !Objects.equals(manifest.get("revision"), document.get("revision")) || !manifest.get("files").equals(document.get("files"))) {
            throw new IOException("Benchmark reference differs from pinned model identity");
        }
        for (var entry : object(manifest, "files").entrySet()) {
            checkHash(model.resolve(entry.getKey()), (String) entry.getValue());
        }
        weightDigest = verifyWeights(document, gguf);
        quantized = gguf != null;
        var provenance = object(document, "reference");
        precisionMatched = verifyAcceptanceOracle(document, exactTierQuantizedPaged && quantized);
        if (!"cpu".equals(provenance.get("device")) || !"float32".equals(provenance.get("dtype")) || !"eager".equals(provenance.get("attention"))) {
            throw new IOException("Expected independent FP32 eager CPU reference");
        }
        vocabulary = number(provenance, "vocabulary_size");
        int rows = number(provenance, "rows");
        String file = (String) provenance.get("logits_file");
        if (!"benchmark-logits.f32".equals(file) || vocabulary < 1 || rows < 1 || (long) rows * vocabulary * 4 > 64 * 1024 * 1024) {
            throw new IOException("Invalid reference payload dimensions");
        }
        Path payload = reference.toAbsolutePath().getParent().resolve(file);
        digest = (String) provenance.get("logits_sha256");
        checkHash(payload, digest);
        byte[] bytes = Files.readAllBytes(payload);
        if (bytes.length != (long) rows * vocabulary * 4) {
            throw new IOException("Reference payload length mismatch");
        }
        logits = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        var parsed = new ArrayList<Case>();
        int cap = 0;
        var lengths = new HashSet<Integer>();
        for (var value : JsonDocuments.array(document.get("cases"), "cases")) {
            var item = JsonDocuments.object(value, "case");
            int[] prompt = ints(item.get("ids")), generated = ints(item.get("generated_ids")), indices = ints(item.get("rows"));
            if (prompt.length < 1 || prompt.length != number(item, "prompt_tokens") || !lengths.add(prompt.length)
                    || generated.length < 2 || generated.length != number(document, "new_tokens") || indices.length != generated.length) {
                throw new IOException("Invalid benchmark trajectory");
            }
            for (int id : prompt) {
                if (id < 0 || id >= vocabulary) {
                    throw new IOException("Prompt token out of range");
                }
            }
            for (int id : generated) {
                if (id < 0 || id >= vocabulary) {
                    throw new IOException("Generated token out of range");
                }
            }
            for (int index : indices) {
                if (index < 0 || index >= rows) {
                    throw new IOException("Reference row out of range");
                }
            }
            parsed.add(new Case(prompt, generated, indices));
            cap = Math.max(cap, Math.addExact(prompt.length, generated.length - 1));
        }
        if (parsed.isEmpty()) {
            throw new IOException("Reference has no cases");
        }
        cases = List.copyOf(parsed);
        capacity = cap;
        // Fixed policy gates cannot be widened through an input file.
        for (var policy : List.of("fp32", "paged-fp16")) {
            var gate = object(object(document, "precision_gates"), policy);
            double absolute = policy.equals("fp32") ? .003 : .03, relative = policy.equals("fp32") ? .0003 : .003;
            if (((Number) gate.get("absolute")).doubleValue() != absolute || ((Number) gate.get("relative")).doubleValue() != relative) {
                throw new IOException("Reference precision gate differs from benchmark policy");
            }
        }
    }

    static void verifyAcceptanceOracle(Map<String, Object> document) throws IOException {
        verifyAcceptanceOracle(document, false);
    }

    /**
     * Accepts the original FP32-attention oracle everywhere. A precision-matched reference is accepted only when it
     * declares itself the exact tier's reference (FP16 Q/K/V inputs, FP32 probabilities, no diagnostic marker) and the
     * caller runs that tier's Q4_0/FP16 paged gate; it can never stand in for the throughput tier's oracle.
     *
     * @return whether the accepted reference is the declared precision-matched exact-tier reference
     */
    static boolean verifyAcceptanceOracle(Map<String, Object> document, boolean exactTierQuantizedPaged) throws IOException {
        var provenance = object(document, "reference");
        Object inputs = provenance.getOrDefault("attention_inputs", "fp32");
        Object declared = document.get("acceptance");
        if (Boolean.TRUE.equals(document.get("diagnostic_only")) || !"fp32".equals(inputs) && declared == null) {
            throw new IOException("Diagnostic/precision-matched references cannot replace the FP32 acceptance oracle");
        }
        if (declared == null) {
            return false;
        }
        var acceptance = object(document, "acceptance");
        if (!EXACT_TIER.equals(acceptance.get("tier")) || !"fp16-qkv".equals(inputs) || !"fp32".equals(provenance.get("probabilities"))) {
            throw new IOException("Unknown reference acceptance declaration");
        }
        if (!exactTierQuantizedPaged) {
            throw new IOException("A precision-matched reference is accepted only for the exact tier's Q4_0 paged FP16 gate");
        }
        return true;
    }

    /** The tier a precision-matched reference must declare: DynamisGPU's fixed-order reproducible mode. */
    static final String EXACT_TIER = "exact";
    /**
     * The quantized reference's accumulation contract: DynamisMLKernels 0.2.0's contract v2 C2.1 (16 accumulators up to
     * 16 rows). References written for v1 (0.1.x, 32 lanes) no longer match the kernels bit for bit and are refused.
     */
    static final String QUANTIZED_CONTRACT = "q4_0-fp16-input-fixed-block-sums-v2";

    static String verifyWeights(Map<String, Object> document, Path gguf) throws Exception {
        if (gguf == null) {
            if (document.containsKey("weights")) { throw new IOException("Quantized reference requires --gguf"); }
            return (String) object(document, "files").get("model.safetensors");
        }
        var weights = object(document, "weights");
        if (!"gguf-q4_0".equals(weights.get("format"))
                || !QUANTIZED_CONTRACT.equals(weights.get("contract"))) {
            throw new IOException("Expected the independent Q4_0 activation/accumulation contract");
        }
        String digest = (String) weights.get("sha256");
        checkHash(gguf, digest);
        return digest;
    }

    static int number(Map<String, Object> map, String name) {
        return Math.toIntExact(((Number) map.get(name)).longValue());
    }

    static Map<String, Object> object(Map<String, Object> map, String name) throws IOException {
        return JsonDocuments.object(map.get(name), name);
    }

    static int[] ints(Object value) throws IOException {
        var list = JsonDocuments.array(value, "integers");
        int[] result = new int[list.size()];
        for (int i = 0; i < result.length; i++) {
            result[i] = Math.toIntExact(((Number) list.get(i)).longValue());
        }
        return result;
    }

    static String hash(Path path) throws Exception {
        var digest = MessageDigest.getInstance("SHA-256");
        byte[] block = new byte[1024 * 1024];
        try (var input = Files.newInputStream(path)) {
            for (int count; (count = input.read(block)) != -1; ) {
                digest.update(block, 0, count);
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    static void checkHash(Path path, String expected) throws Exception {
        if (!hash(path).equals(expected)) {
            throw new IOException("SHA-256 mismatch: " + path);
        }
    }

    float[] row(int index) {
        float[] result = new float[vocabulary];
        logits.asFloatBuffer().get(index * vocabulary, result);
        return result;
    }

    record Case(int[] prompt, int[] generated, int[] rows) {
    }
}

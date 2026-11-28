package org.dynamisengine.nn.io;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.*;
import org.dynamisengine.nn.nn.Lora;
import org.dynamisengine.nn.nn.Module;
import org.dynamisengine.nn.nn.ParameterInitialization;
import org.dynamisengine.nn.state.TensorSnapshot;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.TensorAccess;

/** Adapter-only, CRC-checked weights bound to the exact FP32 base checkpoint. Full resume uses Trainer checkpoints. */
public final class LoraAdapters {
    private LoraAdapters() { }
    public static void save(Path path, Lora adaptation) throws IOException {
        adaptation.requireUnmerged(); var tensors = new LinkedHashMap<String,TensorSnapshot>();
        adaptation.adapterParameters().forEach((name,parameter) -> {
            try (var value = parameter.value()) { TensorAccess.validateTrainability(value); tensors.put(name,TensorSnapshot.capture(value)); }
        });
        var metadata = Map.of("kind","nnjava.lora-adapter.v1","base.sha256",fingerprint(adaptation.model(),adaptation.definition()));
        var state = new StateDict(tensors,Map.of(),Map.of(),adaptation.definition().metadata());
        StateArchive.write(path,new StateArchive.Loaded(state,null,metadata));
    }
    public static Loaded read(Path path) throws IOException {
        var archive = StateArchive.read(path);
        try {
            if (archive.auxiliary() != null || !archive.model().aliases().isEmpty() || !archive.model().trainingState().isEmpty()
                    || !archive.metadata().keySet().equals(Set.of("kind","base.sha256")) || !"nnjava.lora-adapter.v1".equals(archive.metadata().get("kind"))
                    || !archive.metadata().get("base.sha256").matches("[0-9a-f]{64}")) { throw new IllegalArgumentException("Not a version-1 adapter-only archive"); }
            var definition = Lora.Definition.fromMetadata(archive.model().configuration());
            if (archive.model().tensors().values().stream().anyMatch(value -> value.dtype() != DType.FP32)) { throw new IllegalArgumentException("Adapters require FP32 tensors"); }
            return new Loaded(definition,archive.model().tensors(),archive.metadata().get("base.sha256"));
        } catch (RuntimeException error) { throw new IOException("Invalid LoRA adapter archive",error); }
    }

    public record Loaded(Lora.Definition definition, Map<String,TensorSnapshot> tensors, String baseFingerprint) {
        public Loaded { Objects.requireNonNull(definition); tensors = Map.copyOf(tensors); Objects.requireNonNull(baseFingerprint); }
        private void validateBase(Module model) {
            model.validatePersistentState(); var shapes = definition.adapterShapes(model);
            if (!tensors.keySet().equals(shapes.keySet())) { throw new IllegalArgumentException("Adapter tensor names differ from targets"); }
            tensors.forEach((name,value) -> {
                if (value.dtype() != DType.FP32 || !value.shape().equals(shapes.get(name))) { throw new IllegalArgumentException("Adapter shape/type mismatch: "+name); }
            });
            if (!baseFingerprint.equals(fingerprint(model,definition))) { throw new IllegalArgumentException("Adapter base checkpoint fingerprint mismatch"); }
        }
        /** Constructs zero storage, then loads every adapter tensor; no random initializer is required. */
        public Lora attachTo(Module model) {
            validateBase(model);
            var adaptation = definition.applyTo(model,ParameterInitialization.ZEROS);
            assign(adaptation); return adaptation;
        }
        public void restore(Lora adaptation) {
            adaptation.requireUnmerged();
            if (!definition.equals(adaptation.definition())) { throw new IllegalArgumentException("LoRA definition mismatch"); }
            validateBase(adaptation.model()); assign(adaptation);
        }
        private void assign(Lora adaptation) {
            var parameters = adaptation.adapterParameters();
            parameters.forEach((name,parameter) -> {
                try (var value = parameter.value()) { TensorAccess.validateTrainability(value); tensors.get(name).validate(value); }
            });
            var contexts = new HashSet<org.dynamisengine.nn.runtime.ExecutionContext>();
            parameters.forEach((name,parameter) -> {
                try (var value = parameter.value()) { tensors.get(name).assignTo(value); parameter.clearGradient(); contexts.add(value.context()); }
            });
            contexts.forEach(org.dynamisengine.nn.runtime.ExecutionContext::synchronize);
        }
    }

    /** Reads at most one base parameter at a time; excludes adapter weights, modes and optimizer state. */
    private static String fingerprint(Module model, Lora.Definition definition) {
        try {
            var digest = MessageDigest.getInstance("SHA-256"); var owners = new HashMap<Long,String>();
            var prefixes = definition.targets().stream().map(Lora::prefix).toList();
            java.util.function.Predicate<String> adapter = name -> prefixes.stream().anyMatch(name::startsWith);
            for (var entry : new TreeMap<>(model.configuration()).entrySet()) {
                if (!adapter.test(entry.getKey())) { text(digest,entry.getKey()); text(digest,entry.getValue()); }
            }
            for (var entry : new TreeMap<>(model.namedParameters()).entrySet()) {
                if (adapter.test(entry.getKey())) { continue; }
                try (var value = entry.getValue().value()) {
                    TensorAccess.validateTrainability(value);
                    text(digest,entry.getKey()); text(digest,value.dtype()+":"+value.shape());
                    String previous = owners.putIfAbsent(value.id(),entry.getKey()); text(digest,previous == null ? entry.getKey() : previous);
                    if (previous == null) {
                        ByteBuffer block = ByteBuffer.allocate(16*1024);
                        for (float item : value.toFloatArray()) {
                            if (block.remaining() < 4) { digest.update(block.array(),0,block.position()); block.clear(); }
                            block.putInt(Float.floatToRawIntBits(item));
                        }
                        digest.update(block.array(),0,block.position());
                    }
                }
            }
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException impossible) { throw new IllegalStateException(impossible); }
    }
    private static void text(MessageDigest digest, String value) {
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8); digest.update(ByteBuffer.allocate(4).putInt(bytes.length).array()); digest.update(bytes);
    }
}

package org.dynamisengine.nn.examples;

import org.dynamisengine.nn.data.DataLoader;
import org.dynamisengine.nn.data.SupervisedTokenDataset;
import org.dynamisengine.nn.io.LoraAdapters;
import org.dynamisengine.nn.io.ModelDefinitions;
import org.dynamisengine.nn.io.StateArchive;
import org.dynamisengine.nn.io.StateDict;
import org.dynamisengine.nn.nn.Lora;
import org.dynamisengine.nn.nn.Parameters;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.training.Optimizers;
import org.dynamisengine.nn.training.Trainer;
import org.dynamisengine.nn.transformer.CausalLanguageModel;

import java.nio.file.Files;
import java.util.List;

/**
 * Application-owned response masks, selective SFT or LoRA, full resume and adapter portability.
 */
public final class FineTuningExample {
    private FineTuningExample() {
    }

    public static void main(String[] args) throws Exception {
        run(args.length > 0 && args[0].equals("lora"));
    }

    public static void run(boolean adapters) throws Exception {
        run(adapters, false);
    }

    public static void run(boolean adapters, boolean checkpointed) throws Exception {
        run(adapters, checkpointed, false);
    }

    public static void run(boolean adapters, boolean checkpointed, boolean selected) throws Exception {
        var definition = CausalLanguageModel.builder().name("fine-tuning-example").vocabularySize(10).modelWidth(8).blockCount(2).contextLength(8)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryPositions()).feedForward(f -> f.hiddenWidth(12).swiGlu())
                .tieInputOutputEmbeddings(false).seed(42).define();
        var directory = Files.createTempDirectory("nnjava-finetuning-");
        var basePath = directory.resolve("base.nnj");
        var description = directory.resolve("model.nnjd");
        var adapterPath = directory.resolve("adapter.nnj");
        var partial = directory.resolve("partial.nnj");
        var finalA = directory.resolve("a.nnj");
        var finalB = directory.resolve("b.nnj");
        try {
            ModelDefinitions.write(description, definition.specification());
            try (var context = ExecutionContext.cpu(); var model = definition.build(context);
                 var copy = CausalLanguageModel.Definition.fromSpec(ModelDefinitions.read(description)).build(context);
                 var data = SupervisedTokenDataset.builder().vocabularySize(10).sequenceLength(4).selectedTargets(selected)
                         .example(new int[]{1, 2}, new int[]{3, 4, 9}).example(new int[]{4, 5}, new int[]{6, 7, 9}).example(new int[]{2}, new int[]{3, 9}).build();
                 var training = DataLoader.builder(context, data).batchSize(1).shuffle(true).seed(123).build();
                 var resumed = DataLoader.builder(context, data).batchSize(1).shuffle(true).seed(123).build()) {
                model.training(false);
                copy.training(false);
                StateArchive.saveWeights(basePath, model);
                var base = StateDict.capture(model);
                Lora plan = null;
                if (adapters) {
                    plan = Lora.builder(model).targetSuffixes("attention.query", "attention.value").targets("output").rank(2).alpha(4).dropout(.1f).seed(123).apply();
                    plan.definition().applyTo(copy);
                } else {
                    Parameters.trainOnly(model, "output.weight");
                    Parameters.trainOnly(copy, "output.weight");
                }
                if (checkpointed) {
                    model.activationCheckpointing(org.dynamisengine.nn.transformer.ActivationCheckpointing.everyBlock());
                    copy.activationCheckpointing(org.dynamisengine.nn.transformer.ActivationCheckpointing.everyBlock());
                }
                try (var trainer = trainer(model, selected); var restored = trainer(copy, selected)) {
                    var before = trainer.evaluate(training);
                    trainer.fit(training, null, 30, 2);
                    trainer.save(partial, training);
                    trainer.fit(training, 30);
                    trainer.save(finalA, training);
                    restored.restore(partial, resumed);
                    restored.fit(resumed, 30);
                    restored.save(finalB, resumed);
                    var after = trainer.evaluate(training);
                    if (after.loss() >= before.loss() * .8 || after.weight() != 8 || Files.mismatch(finalA, finalB) != -1) {
                        throw new AssertionError("Fine-tuning or exact resume failed");
                    }
                    base.tensors().forEach((name, value) -> {
                        var parameter = model.namedParameters().get(name);
                        if (!parameter.isTrainable()) {
                            try (var tensor = parameter.value()) {
                                if (!java.util.Arrays.equals(value.floats(), tensor.toFloatArray()) || tensor.hasGradient()) {
                                    throw new AssertionError("Frozen base changed: " + name);
                                }
                            }
                        }
                    });
                    if (adapters) {
                        LoraAdapters.save(adapterPath, plan);
                        try (var loaded = definition.build(context); var tokens = context.tensor(new int[]{1, 2, 3}, Shape.of(1, 3))) {
                            StateArchive.read(basePath).restoreModel(loaded);
                            LoraAdapters.read(adapterPath).attachTo(loaded);
                            loaded.training(false);
                            try (var expected = model.forward(tokens); var actual = loaded.forward(tokens)) {
                                close(expected.toFloatArray(), actual.toFloatArray(), 2e-6f);
                            }
                            try (var expected = model.forward(tokens)) {
                                plan.merge();
                                try (var merged = model.forward(tokens)) {
                                    close(expected.toFloatArray(), merged.toFloatArray(), 3e-5f);
                                }
                                plan.unmerge();
                                try (var unmerged = model.forward(tokens)) {
                                    close(expected.toFloatArray(), unmerged.toFloatArray(), 0);
                                }
                            }
                        }
                    }
                    long trainable = model.trainableParameters().values().stream().mapToLong(parameter -> {
                        try (var value = parameter.value()) {
                            return value.shape().elements();
                        }
                    }).sum();
                    System.out.printf("%s response-only perplexity: %.3f -> %.3f; trainable values: %d; frozen base unchanged; exact resume%s%n",
                            (selected ? "Selected " : "") + (checkpointed ? "Checkpointed " : "") + (adapters ? "LoRA" : "SFT"), before.perplexity(), after.perplexity(), trainable, adapters ? "; adapter reload/merge/unmerge verified" : "");
                }
            }
        } finally {
            for (var path : List.of(basePath, description, adapterPath, partial, finalA, finalB)) {
                Files.deleteIfExists(path);
            }
            Files.deleteIfExists(directory);
        }
    }

    private static void close(float[] a, float[] b, float tolerance) {
        if (a.length != b.length) {
            throw new AssertionError("Adapter output length differs");
        }
        for (int i = 0; i < a.length; i++) {
            if (!Float.isFinite(a[i]) || !Float.isFinite(b[i]) || Math.abs(a[i] - b[i]) > tolerance) {
                throw new AssertionError("Adapter inference differs at " + i);
            }
        }
    }

    private static Trainer trainer(CausalLanguageModel model, boolean selected) {
        return Trainer.builder().model(model).fields("tokens", selected ? "selected_labels" : "labels").accumulationSteps(2)
                .forward(selected ? "sft-selected:v1" : "sft-packed:v1", batch -> {
                    try (var t = batch.get("tokens"); var m = batch.get("allowed"); var p = batch.get("positions")) {
                        if (selected) try (var indexes = batch.get("selected_indices")) { return model.forwardSelected(t, m, p, indexes); }
                        return model.forward(t, m, p);
                    }
                })
                .optimizer(Optimizers.adamW().learningRate(.025f).epsilon(1e-4f).define()).clipGlobalNorm(1).build();
    }
}

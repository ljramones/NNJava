package org.dynamisengine.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Arrays;
import java.util.List;

import org.dynamisengine.nn.model.ComponentSpec;
import org.dynamisengine.nn.runtime.ExecutionContext;
import org.dynamisengine.nn.tensor.Shape;
import org.dynamisengine.nn.transformer.CausalLanguageModel;
import org.dynamisengine.nn.transformer.MultiHeadAttention;
import org.junit.jupiter.api.Test;

/** Rotary frequency factors in attention configuration, model specifications and forward evaluation. */
class RotaryFactorsModelTest {
    private static CausalLanguageModel.Definition definition(float... factors) {
        return CausalLanguageModel.builder().vocabularySize(16).modelWidth(16).blockCount(2).contextLength(8).seed(7)
                .attention(a -> a.queryHeads(2).keyValueHeads(1).rotaryBase(500_000).rotaryFrequencyFactors(factors))
                .feedForward(f -> f.hiddenWidth(32).swiGlu()).define();
    }

    private static ComponentSpec attention(ComponentSpec model) {
        if (model.type().equals("nnjava.selfAttention")) {
            return model;
        }
        return model.children().stream().map(RotaryFactorsModelTest::attention).filter(java.util.Objects::nonNull).findFirst().orElse(null);
    }

    @Test
    void specificationsKeepSchemaOneWithoutFactorsAndRoundTripSchemaTwo() {
        var plain = definition();
        assertEquals(1, attention(plain.specification()).version());
        assertEquals(plain, CausalLanguageModel.Definition.fromSpec(plain.specification()));

        var scaled = definition(1, 1.5f, 4, 8);
        var spec = attention(scaled.specification());
        assertEquals(2, spec.version());
        assertEquals(List.of(1f, 1.5f, 4f, 8f), scaled.block().attention().rotaryFactors());
        assertEquals(scaled, CausalLanguageModel.Definition.fromSpec(scaled.specification()));
    }

    @Test
    void unitFactorsReproduceTheStandardModelAndOtherFactorsChangeIt() {
        try (var c = ExecutionContext.cpu(); var tokens = c.tensor(new int[]{1, 5, 9, 2, 7, 3}, Shape.of(1, 6));
             var plain = definition().build(c); var unit = definition(1, 1, 1, 1).build(c); var scaled = definition(1, 2, 8, 32).build(c);
             var a = plain.forward(tokens); var b = unit.forward(tokens); var d = scaled.forward(tokens)) {
            assertArrayEquals(a.toFloatArray(), b.toFloatArray());
            assertFalse(Arrays.equals(a.toFloatArray(), d.toFloatArray()));
        }
    }

    @Test
    void rejectsFactorsThatDoNotMatchTheHeadPairs() {
        assertThrows(IllegalArgumentException.class, () -> definition(1, 2, 3));
        assertThrows(IllegalArgumentException.class, () -> new MultiHeadAttention.Config(16, 2, 1, false, false, 10_000, 0, List.of(1f, 1f, 1f, 1f)));
        assertThrows(IllegalArgumentException.class, () -> new MultiHeadAttention.Config(16, 2, 1, false, true, 10_000, 0, List.of(1f, 0f, 1f, 1f)));
    }
}

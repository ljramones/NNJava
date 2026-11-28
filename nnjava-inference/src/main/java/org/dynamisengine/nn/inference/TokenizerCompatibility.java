package org.dynamisengine.nn.inference;

import org.dynamisengine.nn.pretrained.LlamaConfig;
import org.dynamisengine.nn.tokenizers.Tokenizer;
import org.dynamisengine.nn.tokenizers.Vocabulary;

/**
 * Structural checks only: matching sizes/control IDs do not prove an identical token-to-weight mapping.
 */
public final class TokenizerCompatibility {
    private TokenizerCompatibility() {
    }

    public static void validate(int modelVocabulary, Tokenizer tokenizer) {
        if (modelVocabulary != java.util.Objects.requireNonNull(tokenizer).vocabulary().size()) {
            throw new IllegalArgumentException("Tokenizer vocabulary size differs from model: expected " + modelVocabulary);
        }
    }

    public static void validate(LlamaConfig config, Tokenizer tokenizer) {
        validate(config.vocabularySize(), tokenizer);
        Vocabulary vocabulary = tokenizer.vocabulary();
        if (config.bosToken() != null && (vocabulary.bosTokenId().isEmpty() || vocabulary.bosTokenId().getAsInt() != config.bosToken())) {
            throw new IllegalArgumentException("Tokenizer BOS ID differs from checkpoint");
        }
        for (int eos : config.eosTokenIds()) {
            if (!vocabulary.isSpecial(eos)) {
                throw new IllegalArgumentException("Checkpoint EOS ID is not a tokenizer special token: " + eos);
            }
        }
        if (!config.eosTokenIds().isEmpty() && (vocabulary.eosTokenId().isEmpty()
                || !config.eosTokenIds().contains(vocabulary.eosTokenId().getAsInt()))) {
            throw new IllegalArgumentException("Tokenizer EOS ID differs from checkpoint");
        }
    }
}

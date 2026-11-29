package org.dynamisengine.nn.examples;

import org.junit.jupiter.api.Test;

/**
 * These small fixtures exercise the runnable public-API workflows, including temporary-file cleanup.
 */
class ExamplesSmokeTest {
    @Test
    void selectedReadoutTrainsReloadsAndResumes() throws Exception {
        Examples.main(new String[]{"selected-readout"});
    }

    @Test
    void checkpointedLoraTrainsReloadsAndResumes() throws Exception {
        Examples.main(new String[]{"activation-checkpointing"});
    }

    @Test
    void supervisedFineTuningMasksResponsesAndResumes() throws Exception {
        Examples.main(new String[]{"sft"});
    }

    @Test
    void loraTrainsReloadsMergesAndResumes() throws Exception {
        Examples.main(new String[]{"lora"});
    }

    @Test
    void corpusPretrainingEvaluatesAndResumesExactly() throws Exception {
        Examples.main(new String[]{"lm-pretraining"});
    }

    @Test
    void textGenerationTrainsSamplesAndStreamsUnicode() throws Exception {
        Examples.main(new String[]{"text-generation"});
    }

    @Test
    void rnnTrainsValidatesAndResumes() throws Exception {
        Examples.main(new String[]{"rnn"});
    }

    @Test
    void lstmTrainsValidatesAndResumes() throws Exception {
        Examples.main(new String[]{"lstm"});
    }

    @Test
    void gruTrainsValidatesAndResumes() throws Exception {
        Examples.main(new String[]{"gru"});
    }

    @Test
    void cnnTrainsValidatesAndResumes() throws Exception {
        Examples.main(new String[]{"cnn"});
    }

    @Test
    void autoencoderTrainsAndResumes() throws Exception {
        Examples.main(new String[]{"autoencoder"});
    }

    @Test
    void fluentMlpTrainsAndRestores() throws Exception {
        Examples.main(new String[]{"mlp-xor"});
    }

    @Test
    void fluentDecoderTrainsRestoresAndUsesItsCache() throws Exception {
        Examples.main(new String[]{"causal-lm"});
    }
}

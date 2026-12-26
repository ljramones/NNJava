package org.dynamisengine.nn.step10;

import org.dynamisengine.gpu.primitives.QuantizedGemm;

/** Step 12 entry point, compiled only against the experimental fused primitive. */
public final class FusionMain {
    private FusionMain() {}

    public static void main(String[] args) throws Exception {
        Main.serve(args, QuantizedGemm::encodeFusedQ4kUpGate);
    }
}

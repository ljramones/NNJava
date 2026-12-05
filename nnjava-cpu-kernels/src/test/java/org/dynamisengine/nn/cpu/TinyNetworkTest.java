package org.dynamisengine.nn.cpu;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TinyNetworkTest {
    @Test
    void networkLearnsTheCircle() {
        TinyNetwork.Result r = TinyNetwork.run();
        assertTrue(r.lastLoss() < r.firstLoss() / 5, r.firstLoss() + " -> " + r.lastLoss());
        assertTrue(r.testAccuracy() > 0.95f, "accuracy " + r.testAccuracy());
    }
}

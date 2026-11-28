package org.dynamisengine.nn.training;

import org.dynamisengine.nn.data.Batch;
import org.dynamisengine.nn.tensor.Tensor;

/**
 * Binds explicit model inputs such as attention masks/positions, without a transformer dependency.
 */
@FunctionalInterface
public interface BatchForward {
    /**
     * Borrows the batch and returns owned predictions. Implementations must not change model/loader state.
     */
    Tensor forward(Batch batch);
}

package org.dynamisengine.nn.training;

import org.dynamisengine.nn.nn.Parameter;

import java.util.Map;

/**
 * Creates an owned optimizer while borrowing the model's named parameters.
 */
@FunctionalInterface
public interface OptimizerFactory {
    Optimizer build(Map<String, Parameter> parameters);
}

/**
 * Optional text workflow; no concrete numerical provider, training or data dependency.
 */
module org.dynamisengine.nn.inference {
    requires transitive org.dynamisengine.nn.pretrained;
    requires transitive org.dynamisengine.nn.generation;
    requires transitive org.dynamisengine.nn.tokenizers;
    exports org.dynamisengine.nn.inference;
}

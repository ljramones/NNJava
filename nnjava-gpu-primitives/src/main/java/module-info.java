/** Neural-network kernels, conformance contracts and routes on DynamisGPU. */
module org.dynamisengine.nn.gpu.primitives {
    requires transitive org.dynamisengine.gpu.api;
    requires transitive org.dynamisengine.gpu.kernels;
    requires org.dynamisengine.vectrix.ml;
    exports org.dynamisengine.nn.gpu.primitives;
    opens org.dynamisengine.nn.gpu.primitives.kernels to org.dynamisengine.gpu.api;
}

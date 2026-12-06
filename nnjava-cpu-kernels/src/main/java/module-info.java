/** CPU neural-network kernels with optional Vector API acceleration. */
module org.dynamisengine.nn.cpu {
    requires org.dynamisengine.vectrix;
    requires static jdk.incubator.vector;
    exports org.dynamisengine.nn.cpu;
}

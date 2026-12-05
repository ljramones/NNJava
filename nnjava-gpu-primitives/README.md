# NNJava GPU primitives

This example records a fixed-order GEMM, submits it and reads back its output.

<!-- snippet: UsageExampleTest#usage -->
```java
var usage = EnumSet.of(BufferUsage.STORAGE, BufferUsage.TRANSFER_SOURCE, BufferUsage.TRANSFER_DESTINATION);
try (GpuGemmf gemm = new GpuGemmf(device); // compiles the kernel: create once per device and reuse
        GpuBuffer ga = device.allocate(new BufferDescriptor(4L * m * k, usage, Placement.PRIVATE));
        GpuBuffer gb = device.allocate(new BufferDescriptor(4L * k * n, usage, Placement.PRIVATE));
        GpuBuffer gc = device.allocate(new BufferDescriptor(4L * m * n, usage, Placement.PRIVATE));
        GpuCommandEncoder encoder = device.encoder()) {
    encoder.upload(ga, littleEndian(a)).upload(gb, littleEndian(b));
    gemm.gemm(encoder, false, false, m, n, k, 1f, ga, 0, k, gb, 0, n, 0f, gc, 0, n); // C = A·B
    GpuReadback c = encoder.download(gc);
    try (GpuSubmission done = device.queue().submit(encoder)) {
        done.await(Duration.ofSeconds(10));
    }
    return floats(c.bytes()); // the bits Gemmf.gemm computes on the CPU
}
```

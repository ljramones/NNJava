package org.dynamisengine.nn.gpu.primitives;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.function.Consumer;
import org.dynamisengine.gpu.api.compute.DispatchTiming;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuDevice;

/** A whole uploaded decode token, alternating ordinary and instrumented submissions at the same occupied position. */
final class TokenTraceProbe {
    private TokenTraceProbe() { }

    private record Interval(long begin, long end) { }
    private record Sample(int round, int order, boolean profile, long gpu, long wall,
            List<DispatchTiming> durations, List<Interval> intervals) { }

    static void sample(GpuDevice device, Consumer<GpuCommandEncoder> token, int layers, int uploadBytes, String window) {
        int rounds = Integer.getInteger("block.profileRounds", 12);
        assertTrue(rounds >= 2 && rounds % 2 == 0);
        boolean metal = device.adapter().backend().name().equals("METAL");
        try (var arena = Arena.ofConfined()) {
            MethodHandle hook = null;
            int capacity = Math.multiplyExact(64, layers);
            MemorySegment capture = MemorySegment.NULL;
            if (metal) {
                String path = System.getProperty("dynamisgpu.metal.library");
                if (path == null) throw new IllegalArgumentException("Set dynamisgpu.metal.library to the Step 7 instrumented bridge");
                var symbols = SymbolLookup.libraryLookup(Path.of(path), arena);
                hook = Linker.nativeLinker().downcallHandle(symbols.find("dg_step7_set_intervals").orElseThrow(),
                        FunctionDescriptor.ofVoid(ADDRESS, JAVA_INT));
                capture = arena.allocate(JAVA_LONG, 1L + 2L * capacity);
            }
            var samples = new ArrayList<Sample>(2 * rounds);
            for (int round = -1; round < rounds; round++) {  // one discarded complete pair to warm the profiling path
                for (int pos = 0; pos < 2; pos++) {
                    boolean profile = (round + pos) % 2 == 0;
                    if (profile && metal) arm(hook, capture, capacity);
                    try {
                        long start = System.nanoTime();
                        try (var encoder = device.encoder()) {
                            if (profile) encoder.profile();
                            token.accept(encoder);
                            try (var sub = device.queue().submit(encoder)) {
                                assertTrue(sub.await(Duration.ofSeconds(120)));
                                long wall = System.nanoTime() - start;
                                long gpu = sub.gpuTime().orElseThrow().toNanos();
                                assertTrue(gpu > 0);
                                var durations = sub.dispatchTimings();
                                assertEquals(profile, !durations.isEmpty(), "dispatch timing collection");
                                if (round >= 0) samples.add(new Sample(round, pos, profile, gpu, wall, durations,
                                        metal && profile ? intervals(capture, capacity, durations) : List.of()));
                            }
                        }
                    } finally {
                        if (profile && metal) arm(hook, MemorySegment.NULL, 0);
                    }
                }
            }
            String backend = device.adapter().backend().name();
            var records = new StringBuilder();
            BenchRaw.header("token-trace", "backend|window|round|order|arm|context|layers|upload_bytes|gpu_ns|wall_ns|dispatches|sum_ns|union_ns|hull_ns");
            BenchRaw.header("token-dispatch", "backend|window|round|dispatch|label|ns|begin_ns|end_ns");
            for (var s : samples) {
                long sum = s.durations.stream().mapToLong(d -> d.time().toNanos()).sum();
                long union = 0, hull = 0;
                if (!s.intervals.isEmpty()) {
                    var ordered = s.intervals.stream().sorted(Comparator.comparingLong(Interval::begin)).toList();
                    long end = ordered.getFirst().begin;
                    for (var i : ordered) {
                        union += Math.max(0, i.end - Math.max(end, i.begin));
                        end = Math.max(end, i.end);
                    }
                    hull = end - ordered.getFirst().begin;
                }
                BenchRaw.line(records, "token-trace", backend, window, s.round, s.order, s.profile ? "profile" : "plain",
                        4096, layers, uploadBytes, s.gpu, s.wall, s.durations.size(), s.profile ? sum : "",
                        s.intervals.isEmpty() ? "" : union, s.intervals.isEmpty() ? "" : hull);
                for (var d : s.durations) {
                    var i = s.intervals.isEmpty() ? null : s.intervals.get(d.dispatch());
                    BenchRaw.line(records, "token-dispatch", backend, window, s.round, d.dispatch(), d.label(), d.time().toNanos(),
                            i == null ? "" : i.begin, i == null ? "" : i.end);
                }
            }
            BenchRaw.flush(records);
        }
    }

    private static void arm(MethodHandle hook, MemorySegment dst, int capacity) {
        try {
            hook.invokeExact(dst, capacity);
        } catch (Throwable exc) {
            throw new AssertionError("Unable to arm Metal interval capture", exc);
        }
    }

    private static List<Interval> intervals(MemorySegment capture, int capacity, List<DispatchTiming> durations) {
        int count = Math.toIntExact(capture.getAtIndex(JAVA_LONG, 0));
        assertEquals(durations.size(), count, "native counter pairs for this submission");
        assertTrue(count > 0 && count <= capacity);
        var intervals = new ArrayList<Interval>(count);
        for (int k = 0; k < count; k++) {
            long begin = capture.getAtIndex(JAVA_LONG, 1L + 2L * k);
            long end = capture.getAtIndex(JAVA_LONG, 2L + 2L * k);
            assertTrue(begin >= 0 && end >= begin);
            assertTrue(Math.abs(end - begin - durations.get(k).time().toNanos()) <= 1, "interval/dispatch calibration differs");
            intervals.add(new Interval(begin, end));
        }
        return intervals;
    }
}

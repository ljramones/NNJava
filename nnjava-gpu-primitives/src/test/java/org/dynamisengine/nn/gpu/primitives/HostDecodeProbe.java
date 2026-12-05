package org.dynamisengine.nn.gpu.primitives;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.function.Consumer;
import java.util.function.IntConsumer;
import java.util.function.Supplier;
import org.dynamisengine.gpu.api.compute.GpuCommandEncoder;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.GpuRecording;
import org.dynamisengine.gpu.api.compute.GpuSubmission;

/** Step 8 ordinary synchronous decode. All four arms upload the same bytes and overwrite the same fixed KV slot. */
final class HostDecodeProbe {
    private static final String[] ARMS = {"fresh-control", "fresh-trace", "mapped-fresh", "mapped-replay"};
    private static final Duration WAIT = Duration.ofSeconds(120);
    private static final long MINUTE = 60_000_000_000L;
    private static final int QUARTETS = 8;
    private static final int TOKENS = QUARTETS * ARMS.length;

    private HostDecodeProbe() { }

    // Missing spans are recorded as blank. All host timestamps are from System.nanoTime().
    private record Token(long start, long created, long submitEnter, long submitReturn, long done, long gpu, long checked) { }

    private record Matched(Consumer<GpuCommandEncoder> body, GpuRecording recording, ReplayErrorReports errors) { }

    static void run(GpuDevice device, Consumer<GpuCommandEncoder> decode, Consumer<GpuCommandEncoder> otherInput,
                    Consumer<GpuCommandEncoder> prefill, Supplier<short[]> output, IntConsumer setPosition,
                    int uploadBytes, int layers, int context, int minutes) {
        assertEquals("METAL", device.adapter().backend().name());
        assertEquals(8192, uploadBytes);
        var raw = new StringBuilder();
        String backend = device.adapter().backend().name();
        BenchRaw.header("s8-host-setup", "backend|record_ns|dispatches|context|layers|upload_bytes");
        BenchRaw.header("s8-host-check", "backend|phase|arm|outputs|hash");
        BenchRaw.header("s8-host-fault", "backend|arm|reports|faults");
        BenchRaw.header("s8-host-prefill", "backend|cycle|start_ns|end_ns|gpu_ns");
        BenchRaw.header("s8-host", "backend|cycle|quartet|order|index|arm|minute|context|layers|upload_bytes|dispatches"
                + "|start_ns|created_ns|submit_enter_ns|submit_return_ns|wait_done_ns|gpu_ns|checked_ns");
        BenchRaw.header("s8-host-total", "backend|cycles|tokens|elapsed_ns");

        try (var errors = new ReplayErrorReports(device, 2 * layers)) {
            var mapped = errors.redirect(decode);
            long recordStart = System.nanoTime();
            GpuRecording recording;
            try (var e = device.encoder()) {
                mapped.accept(e);
                recording = e.record();
            }
            long recordNanos = System.nanoTime() - recordStart;
            try (recording) {
                var matched = new Matched(mapped, recording, errors);
                int dispatches = recording.dispatches();
                assertTrue(dispatches > layers);
                BenchRaw.line(raw, "s8-host-setup", backend, recordNanos, dispatches, context, layers, uploadBytes);
                fresh(device, decode, false);
                short[] expected = output.get();
                assertEquals(TransformerBlockConformance.D, expected.length);
                for (short half : expected) assertTrue(Float.isFinite(Float.float16ToFloat(half)));
                fresh(device, otherInput, false);
                assertFalse(Arrays.equals(expected, output.get()), "different input must change the checked destination");
                // Each injected fault follows a successful run, ensuring every slot was zero before it.
                // Restore the original occupied position and verify every slot clears on the next valid run.
                for (int arm = 2; arm < 4; arm++) {
                    token(device, decode, matched, arm, false);
                    try {
                        setPosition.accept(-1);
                        token(device, decode, matched, arm, true);
                        BenchRaw.line(raw, "s8-host-fault", backend, ARMS[arm], 2 * layers, 2 * layers);
                    } finally {
                        setPosition.accept(context - 1);
                    }
                    token(device, decode, matched, arm, false);
                }
                check(device, decode, matched, otherInput, output, expected, backend, "before", raw);
                BenchRaw.flush(raw);

                int[][] orders = GpuBenchmark.orders(ARMS.length);
                Token[] samples = new Token[TOKENS];
                int cycle = 0;
                long begin = System.nanoTime();
                long elapsed;
                do {
                    var p = fresh(device, prefill, false);
                    for (int i = 0; i < TOKENS; i++) {
                        int arm = orders[(i / ARMS.length) % orders.length][i % ARMS.length];
                        samples[i] = token(device, decode, matched, arm, false);
                    }
                    BenchRaw.line(raw, "s8-host-prefill", backend, cycle, p.start, p.done, p.gpu);
                    for (int i = 0; i < TOKENS; i++) {
                        int quartet = i / ARMS.length, order = i % ARMS.length;
                        int arm = orders[quartet % orders.length][order];
                        var s = samples[i];
                        BenchRaw.line(raw, "s8-host", backend, cycle, quartet, order, i, ARMS[arm],
                                1 + (s.start - begin) / MINUTE, context, layers, uploadBytes, dispatches,
                                s.start, arm == 1 || arm == 2 ? s.created : "", arm != 0 ? s.submitEnter : "",
                                arm != 0 ? s.submitReturn : "", s.done, s.gpu, s.checked);
                    }
                    BenchRaw.flush(raw);
                    cycle++;
                    elapsed = System.nanoTime() - begin;
                } while (elapsed < minutes * MINUTE);
                check(device, decode, matched, otherInput, output, expected, backend, "after", raw);
                BenchRaw.line(raw, "s8-host-total", backend, cycle, (long) cycle * TOKENS, elapsed);
                BenchRaw.flush(raw);
            }
        }
    }

    /** Perturb the actual destination and last KV entry before each checked arm. Downloads occur outside the load. */
    private static void check(GpuDevice device, Consumer<GpuCommandEncoder> decode, Matched matched,
                              Consumer<GpuCommandEncoder> otherInput, Supplier<short[]> output, short[] expected,
                              String backend, String phase, StringBuilder raw) {
        for (int arm = 0; arm < ARMS.length; arm++) {
            fresh(device, otherInput, false);
            token(device, decode, matched, arm, false);
            short[] actual = output.get();
            assertArrayEquals(expected, actual, "full stack output on " + ARMS[arm]);
            BenchRaw.line(raw, "s8-host-check", backend, phase, ARMS[arm], actual.length, hash(actual));
        }
    }

    private static String hash(short[] output) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(TransformerBlockConformance.bytes(output)));
        } catch (NoSuchAlgorithmException exc) {
            throw new AssertionError(exc);
        }
    }

    private static Token token(GpuDevice device, Consumer<GpuCommandEncoder> decode, Matched matched, int arm, boolean fault) {
        if (arm < 2) return fresh(device, decode, arm == 1);
        Runnable check = () -> matched.errors.verify(fault);
        if (arm == 2) return fresh(device, matched.body, true, check);
        // The complete fixed-position token, including its upload, was recorded outside the measurement.
        var queue = device.queue();
        long start = System.nanoTime();
        try (var sub = queue.submit(matched.recording)) {
            long submitted = System.nanoTime();
            return finish(sub, start, 0, start, submitted, check);
        }
    }

    private static Token fresh(GpuDevice device, Consumer<GpuCommandEncoder> body, boolean trace) {
        return fresh(device, body, trace, null);
    }

    private static Token fresh(GpuDevice device, Consumer<GpuCommandEncoder> body, boolean trace, Runnable check) {
        var queue = device.queue();
        long start = System.nanoTime();
        try (var encoder = device.encoder()) {
            long created = trace ? System.nanoTime() : 0;
            body.accept(encoder);
            long enter = trace ? System.nanoTime() : 0;
            try (var sub = queue.submit(encoder)) {
                long submitted = trace ? System.nanoTime() : 0;
                return finish(sub, start, created, enter, submitted, check);
            }
        }
    }

    private static Token finish(GpuSubmission sub, long start, long created, long enter, long submitted, Runnable check) {
        boolean completed = sub.await(WAIT);
        long done = System.nanoTime();
        assertTrue(completed);
        long checked = done;
        if (check != null) {
            check.run();
            checked = System.nanoTime();
        }
        long gpu = sub.gpuTime().orElseThrow().toNanos();
        assertTrue(gpu > 0);
        return new Token(start, created, enter, submitted, done, gpu, checked);
    }
}

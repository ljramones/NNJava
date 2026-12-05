package org.dynamisengine.nn.gpu.primitives;

import java.util.Locale;

/**
 * Raw benchmark records (1.15 step 5): one line per accepted arm per round, {@code raw-<kind>|run|...}, printed after
 * the timed section that produced them. {@code raw-header|<kind>|<columns>} names the columns once per kind. The legacy
 * summary lines ({@code perf|}, {@code block|}) are unchanged.
 */
final class BenchRaw {
    /** The run ID: {@code -Dbench.runId}, or the class-load instant. */
    static final String RUN = System.getProperty("bench.runId", java.time.Instant.now().toString());
    private static final java.util.Set<String> HEADERS = new java.util.HashSet<>();

    private BenchRaw() { }

    static synchronized void header(String kind, String columns) {
        if (HEADERS.add(kind)) System.out.println("raw-header|" + kind + "|run|" + columns);
    }

    static String fmt(double v) { return String.format(Locale.ROOT, "%.3f", v); }

    /** One record; the fields are joined with '|'. */
    static void line(StringBuilder out, String kind, Object... fields) {
        out.append("raw-").append(kind).append('|').append(RUN);
        for (Object f : fields) out.append('|').append(f instanceof Double d ? fmt(d) : String.valueOf(f));
        out.append('\n');
    }

    static void flush(StringBuilder out) {
        if (!out.isEmpty()) { System.out.print(out); System.out.flush(); out.setLength(0); }
    }
}

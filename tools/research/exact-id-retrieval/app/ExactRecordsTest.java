import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.concurrent.atomic.AtomicInteger;

public final class ExactRecordsTest {
    private static void check(boolean value, String label) {
        if (!value) {
            throw new AssertionError(label);
        }
    }

    private static String sha256(String text) throws Exception {
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256")
                .digest(text.getBytes(StandardCharsets.UTF_8)));
    }

    /** Invoked in three separate JVMs against the same temporary directory. */
    public static void main(String[] args) throws Exception {
        String stage = args[0];
        Path dir = Path.of(args[1]);
        var record = new ExactRecords.Evidence("A/é", 1, "People expect spool. Iris takes ribbon.");
        var sibling = new ExactRecords.Evidence("a/é", 1, "People expect ribbon. Iris takes spool.");
        var replacement = new ExactRecords.Evidence("A/é", 2, "First line.\nIris takes thread — rødt.");
        String question = "Who takes what?";
        AtomicInteger generations = new AtomicInteger();
        try (var store = ExactRecords.open(dir)) {
            var app = new ExactRecords.Application<>(store, input -> {
                generations.incrementAndGet();
                return input;
            });
            if (stage.equals("ingest")) {
                store.put(record);
                store.put(sibling);
            } else if (!stage.equals("restart")) {
                check(stage.equals("update"), "unknown stage");
            }
            ExactRecords.Evidence initial = stage.equals("restart") ? replacement : record;
            var answer = app.answer(record.id(), question);
            check(answer.found() && answer.requestedId().equals(record.id()), "trace requested ID");
            check(answer.evidence().equals(initial), "whole current record");
            check(answer.value().equals(ExactRecords.prompt(record.id(), question, initial.source())), "source prompt");
            check(answer.evidence().sourceSha256().equals(sha256(initial.source())), "UTF-8 source digest");
            check(generations.get() == 1 && answer.lookupNanos() >= 0, "known readback");
            var missing = app.answer("../absent", question);
            check(!missing.found() && missing.value() == null && missing.evidence() == null, "missing result");
            check(generations.get() == 1 && missing.requestedId().equals("../absent"), "missing skipped reader");
            if (stage.equals("update")) {
                store.put(replacement);
                check(app.answer(record.id(), question).evidence().equals(replacement), "live update");
            }
            check(app.answer(sibling.id(), question).evidence().equals(sibling), "unchanged sibling");
        }
        try (var store = ExactRecords.open(dir)) {
            check(store.find(record.id()).isPresent(), "reopen");
        }
        String inherited = ExactRecords.prompt("K0F3E838",
                "Look up the observatory shift entry identified above. It records a single assignment. "
                + "The possible workers are Nora and Mira. The possible items are filter and prism. "
                + "Who takes the item in this entry, and what do they take? Give only that worker and that item.",
                "The entry at the observatory shift identifies Mira as the assigned worker. "
                + "The assigned worker takes the filter. The prism stays on the shelf.");
        check(sha256(inherited).equals("cb73b48021a5ad77b80cbd1a4acc064ddc7d1bc410bfc368f3a2f6db373cad89"),
                "Step 34 source prompt bytes");
        check(ExactRecords.prompt("test",question,null).contains("\nReference: (none provided)\n"), "ID-only prompt");
        System.out.println(stage + " pass");
    }
}

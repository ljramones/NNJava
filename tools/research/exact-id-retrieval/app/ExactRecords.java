import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Objects;
import java.util.Optional;

/** Local single-writer, exact-ID evidence store and source-backed question entry point. */
public final class ExactRecords implements AutoCloseable {
    private static final int MAGIC = 0x4e4e5231; // NNR1
    private final Path directory;
    private boolean closed;

    public record Evidence(String id, int revision, String source) {
        public Evidence {
            if (id.isEmpty() || source.isEmpty() || revision < 1) {
                throw new IllegalArgumentException("An evidence record needs an ID, a positive revision and text");
            }
        }

        public String sourceSha256() {
            return digest(source.getBytes(StandardCharsets.UTF_8));
        }
    }

    @FunctionalInterface
    public interface Reader<T> {
        T generate(String renderedPrompt) throws Exception;
    }

    public record Answer<T>(String requestedId, Evidence evidence, T value, long lookupNanos) {
        public boolean found() {
            return evidence != null;
        }
    }

    public static final class Application<T> {
        private final ExactRecords store;
        private final Reader<T> reader;

        public Application(ExactRecords store, Reader<T> reader) {
            this.store = Objects.requireNonNull(store);
            this.reader = Objects.requireNonNull(reader);
        }

        public Answer<T> answer(String id, String question) throws Exception {
            long start = System.nanoTime();
            Evidence evidence = store.find(id).orElse(null);
            long nanos = System.nanoTime() - start;
            if (evidence == null) {
                return new Answer<>(id, null, null, nanos);
            }
            String input = prompt(id, question, evidence.source());
            return new Answer<>(id, evidence, reader.generate(input), nanos);
        }
    }

    private ExactRecords(Path directory) {
        this.directory = directory;
    }

    public static ExactRecords open(Path directory) throws IOException {
        Files.createDirectories(directory);
        return new ExactRecords(directory);
    }

    /** All three experimental routes use the frozen Step 34 message format. */
    public static String prompt(String requestedId, String question, String source) {
        Objects.requireNonNull(requestedId);
        Objects.requireNonNull(question);
        return "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                + "Follow the requested answer format. Give only the answer."
                + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nDocument ID: " + requestedId
                + "\nReference: " + (source == null ? "(none provided)" : source)
                + "\nQuestion: " + question + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    }

    private static String digest(byte[] bytes) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException e) {
            throw new AssertionError(e);
        }
    }

    private Path recordPath(String id) {
        if (closed) {
            throw new IllegalStateException("Record store is closed");
        }
        return directory.resolve(digest(id.getBytes(StandardCharsets.UTF_8)) + ".record");
    }

    /** Read one whole committed record on every request, including its embedded identity. */
    public Optional<Evidence> find(String id) throws IOException {
        Path file = recordPath(id);
        byte[] bytes;
        try {
            bytes = Files.readAllBytes(file);
        } catch (NoSuchFileException e) {
            return Optional.empty();
        }
        ByteBuffer data = ByteBuffer.wrap(bytes);
        if (data.remaining() < 12 || data.getInt() != MAGIC) {
            throw new IOException("Invalid evidence record header: " + file);
        }
        int revision = data.getInt();
        int idSize = data.getInt();
        if (revision < 1 || idSize < 1 || idSize >= data.remaining()) {
            throw new IOException("Invalid evidence record length or revision: " + file);
        }
        String storedId = StandardCharsets.UTF_8.newDecoder().decode(data.slice(data.position(), idSize)).toString();
        if (!storedId.equals(id)) {
            throw new IOException("Exact-ID index and stored ID disagree: " + file);
        }
        data.position(data.position() + idSize);
        String source = StandardCharsets.UTF_8.newDecoder().decode(data).toString();
        return Optional.of(new Evidence(storedId, revision, source));
    }

    /** Publish the ID, revision and text in one atomic replacement. Readers see one complete version. */
    public void put(Evidence evidence) throws IOException {
        Path destination = recordPath(evidence.id());
        byte[] id = evidence.id().getBytes(StandardCharsets.UTF_8);
        byte[] source = evidence.source().getBytes(StandardCharsets.UTF_8);
        ByteBuffer data = ByteBuffer.allocate(Math.addExact(12, Math.addExact(id.length, source.length)));
        data.putInt(MAGIC).putInt(evidence.revision()).putInt(id.length).put(id).put(source).flip();
        Path temp = Files.createTempFile(directory, ".pending-", ".record");
        try {
            try (FileChannel channel = FileChannel.open(temp, StandardOpenOption.WRITE)) {
                while (data.hasRemaining()) {
                    channel.write(data);
                }
                channel.force(true);
            }
            Files.move(temp, destination, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(temp);
        }
    }

    @Override
    public void close() {
        closed = true;
    }
}

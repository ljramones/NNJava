package org.dynamisengine.nn.data;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;
import java.util.Objects;

/**
 * Immutable token documents, either copied into memory or read by bounded positional file reads.
 * File-backed corpora own their channel; the application must keep the file immutable while open.
 * Tokenization and any BOS/EOS insertion belong to the caller.
 */
public final class TokenCorpus implements AutoCloseable {
    private static final long MAGIC = 0x4e4e4a544f4b3031L; // NNJTOK01, big-endian integers
    private static final int HEADER = 12;
    private final int[][] documents;
    private final FileChannel channel;
    private final long[] offsets;
    private final int[] lengths;
    private final String identity;
    private final long fileSize;
    private boolean closed;

    private TokenCorpus(int[][] documents, FileChannel channel, long[] offsets, int[] lengths, String identity, long fileSize) {
        this.documents = documents;
        this.channel = channel;
        this.offsets = offsets;
        this.lengths = lengths;
        this.identity = identity;
        this.fileSize = fileSize;
    }

    public static TokenCorpus of(List<int[]> documents) {
        Objects.requireNonNull(documents);
        int[][] copy = new int[documents.size()][];
        int[] lengths = new int[copy.length];
        MessageDigest digest = digest();
        digest.update(ByteBuffer.allocate(HEADER).putLong(MAGIC).putInt(copy.length).array());
        ByteBuffer integer = ByteBuffer.allocate(4);
        for (int i = 0; i < copy.length; i++) {
            copy[i] = Objects.requireNonNull(documents.get(i)).clone();
            lengths[i] = copy[i].length;
            hashInt(digest, integer, lengths[i]);
            for (int token : copy[i]) {
                if (token < 0) {
                    throw new IllegalArgumentException("Token IDs must be nonnegative");
                }
                hashInt(digest, integer, token);
            }
        }
        return new TokenCorpus(copy, null, null, lengths, hex(digest), 0);
    }

    /**
     * Streams documents to an atomically replaced version-1 corpus, without retaining token data.
     */
    public static void write(Path path, Iterable<int[]> documents) throws IOException {
        Path destination = Objects.requireNonNull(path).toAbsolutePath();
        Path temporary = Files.createTempFile(destination.getParent(), ".nnjava-tokens-", ".tmp");
        try {
            int count = 0;
            try (var output = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(temporary)))) {
                output.writeLong(MAGIC);
                output.writeInt(0);
                for (int[] document : Objects.requireNonNull(documents)) {
                    Objects.requireNonNull(document);
                    count = Math.incrementExact(count);
                    output.writeInt(document.length);
                    for (int token : document) {
                        if (token < 0) {
                            throw new IllegalArgumentException("Token IDs must be nonnegative");
                        }
                        output.writeInt(token);
                    }
                }
            }
            try (var file = FileChannel.open(temporary, StandardOpenOption.WRITE)) {
                ByteBuffer header = ByteBuffer.allocate(4).putInt(count).flip();
                while (header.hasRemaining()) {
                    file.write(header, 8L + header.position());
                }
                file.force(true);
            }
            Files.move(temporary, destination, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(temporary);
        }
    }

    /**
     * Validates the entire file and fingerprints its contents once; token payloads stay on disk.
     */
    public static TokenCorpus open(Path path) throws IOException {
        FileChannel channel = FileChannel.open(path, StandardOpenOption.READ);
        try {
            long size = channel.size();
            ByteBuffer header = ByteBuffer.allocate(HEADER);
            readFully(channel, header, 0);
            header.flip();
            if (header.getLong() != MAGIC) {
                throw new IOException("Unsupported token corpus format");
            }
            int count = header.getInt();
            if (count < 0 || count > (size - HEADER) / 4) {
                throw new IOException("Invalid document count");
            }
            long[] offsets = new long[count];
            int[] lengths = new int[count];
            long position = HEADER;
            ByteBuffer chunk = ByteBuffer.allocate(16 * 1024);
            for (int i = 0; i < count; i++) {
                chunk.clear().limit(4);
                readFully(channel, chunk, position);
                chunk.flip();
                int length = chunk.getInt();
                position += 4;
                if (length < 0 || length > (size - position) / 4) {
                    throw new IOException("Invalid document length");
                }
                offsets[i] = position;
                lengths[i] = length;
                long end = position + (long) length * 4;
                while (position < end) {
                    chunk.clear().limit((int) Math.min(chunk.capacity(), end - position));
                    readFully(channel, chunk, position);
                    position += chunk.position();
                    chunk.flip();
                    while (chunk.hasRemaining()) {
                        if (chunk.getInt() < 0) {
                            throw new IOException("Negative token ID");
                        }
                    }
                }
            }
            if (position != size) {
                throw new IOException("Trailing token corpus bytes");
            }
            MessageDigest digest = digest();
            position = 0;
            while (position < size) {
                chunk.clear().limit((int) Math.min(chunk.capacity(), size - position));
                readFully(channel, chunk, position);
                position += chunk.position();
                chunk.flip();
                digest.update(chunk);
            }
            return new TokenCorpus(null, channel, offsets, lengths, hex(digest), size);
        } catch (IOException | RuntimeException | Error error) {
            channel.close();
            throw error;
        }
    }

    private static void readFully(FileChannel channel, ByteBuffer buffer, long position) throws IOException {
        while (buffer.hasRemaining()) {
            int count = channel.read(buffer, position + buffer.position());
            if (count < 0) {
                throw new IOException("Truncated token corpus");
            }
        }
    }

    private static MessageDigest digest() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException(error);
        }
    }

    private static void hashInt(MessageDigest digest, ByteBuffer integer, int value) {
        integer.clear().putInt(value);
        digest.update(integer.array());
    }

    private static String hex(MessageDigest digest) {
        return "sha256:" + HexFormat.of().formatHex(digest.digest());
    }

    public int documentCount() {
        ensureOpen();
        return lengths.length;
    }

    public int documentLength(int document) {
        ensureOpen();
        return lengths[Objects.checkIndex(document, lengths.length)];
    }

    public String identity() {
        ensureOpen();
        return identity;
    }

    /**
     * Returns a new bounded slice; no corpus storage is exposed.
     */
    public int[] read(int document, int offset, int length) {
        int available = documentLength(document);
        Objects.checkFromIndexSize(offset, length, available);
        int[] result = new int[length];
        if (documents != null) {
            System.arraycopy(documents[document], offset, result, 0, length);
            return result;
        }
        try {
            if (channel.size() != fileSize) {
                throw new IOException("Open corpus file changed size");
            }
            ByteBuffer data = ByteBuffer.allocate(Math.multiplyExact(length, 4));
            readFully(channel, data, offsets[document] + (long) offset * 4);
            data.flip();
            data.asIntBuffer().get(result);
            return result;
        } catch (IOException error) {
            throw new UncheckedIOException(error);
        }
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("Token corpus is closed");
        }
    }

    @Override
    public void close() throws IOException {
        if (!closed) {
            closed = true;
            if (channel != null) {
                channel.close();
            }
        }
    }
}

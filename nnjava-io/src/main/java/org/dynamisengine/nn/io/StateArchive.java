package org.dynamisengine.nn.io;

import org.dynamisengine.nn.nn.Module;
import org.dynamisengine.nn.state.ComponentState;
import org.dynamisengine.nn.state.TensorSnapshot;
import org.dynamisengine.nn.tensor.DType;
import org.dynamisengine.nn.tensor.Shape;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.TreeSet;
import java.util.zip.CRC32;
import java.util.zip.CheckedInputStream;
import java.util.zip.CheckedOutputStream;

/**
 * Versioned model archives and neutral component state; preserves checkpoint format v1.
 */
public final class StateArchive {
    private static final int MAGIC = 0x4e4e4a43;
    private static final int VERSION = 1;
    private static final int PAYLOAD_BLOCK_BYTES = 64 * 1024;

    private StateArchive() {
    }

    public static void saveWeights(Path path, Module model) throws IOException {
        write(path, new Loaded(StateDict.capture(model), null, Map.of()));
    }

    public static void write(Path path, Loaded checkpoint) throws IOException {
        Path absolute = path.toAbsolutePath();
        Path parent = absolute.getParent();
        Files.createDirectories(parent);
        Path temporary = Files.createTempFile(parent, ".nnjava-", ".tmp");
        try {
            try (var stream = new CheckedOutputStream(new BufferedOutputStream(Files.newOutputStream(temporary),64*1024), new CRC32()); var out = new DataOutputStream(stream)) {
                out.writeInt(MAGIC);
                out.writeInt(VERSION);
                var block = ByteBuffer.allocate(PAYLOAD_BLOCK_BYTES).order(ByteOrder.BIG_ENDIAN);
                writeTensors(out, checkpoint.model.tensors(), block);
                writeStrings(out, checkpoint.model.aliases());
                writeLongs(out, checkpoint.model.trainingState());
                writeStrings(out, checkpoint.model.configuration());
                out.writeBoolean(checkpoint.auxiliary != null);
                if (checkpoint.auxiliary != null) {
                    out.writeUTF(checkpoint.auxiliary.kind());
                    writeStrings(out, checkpoint.auxiliary.configuration());
                    writeLongs(out, checkpoint.auxiliary.counters());
                    writeTensors(out, checkpoint.auxiliary.tensors(), block);
                }
                writeStrings(out, checkpoint.metadata);
                long crc = stream.getChecksum().getValue();
                out.writeLong(crc);
            }
            try {
                Files.move(temporary, absolute, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            } catch (AtomicMoveNotSupportedException unsupported) {
                Files.move(temporary, absolute, StandardCopyOption.REPLACE_EXISTING);
            }
        } finally {
            Files.deleteIfExists(temporary);
        }
    }

    public static Loaded read(Path path) throws IOException {
        long size = Files.size(path);
        // Buffer below the counter/checksum so read-ahead does not change logical remaining bytes or CRC boundaries.
        try (var counted = new CountedInput(new BufferedInputStream(Files.newInputStream(path),64*1024), size);
             var checked = new CheckedInputStream(counted, new CRC32()); var in = new DataInputStream(checked)) {
            if (in.readInt() != MAGIC || in.readInt() != VERSION) {
                throw new IOException("Unsupported NNJava checkpoint header/version");
            }
            var block = ByteBuffer.allocate(PAYLOAD_BLOCK_BYTES).order(ByteOrder.BIG_ENDIAN);
            StateDict model = new StateDict(readTensors(in, counted, block), readStrings(in), readLongs(in), readStrings(in));
            ComponentState auxiliary = null;
            if (in.readBoolean()) {
                auxiliary = new ComponentState(in.readUTF(), readStrings(in), readLongs(in), readTensors(in, counted, block));
            }
            Map<String, String> metadata = readStrings(in);
            long actual = checked.getChecksum().getValue();
            if (actual != in.readLong()) {
                throw new IOException("Checkpoint checksum mismatch");
            }
            if (in.read() != -1) {
                throw new IOException("Trailing checkpoint data");
            }
            return new Loaded(model, auxiliary, metadata);
        } catch (IllegalArgumentException | ArithmeticException error) {
            throw new IOException("Invalid checkpoint contents", error);
        }
    }

    private static void writeTensors(DataOutputStream out, Map<String, TensorSnapshot> tensors, ByteBuffer block) throws IOException {
        out.writeInt(tensors.size());
        for (String name : new TreeSet<>(tensors.keySet())) {
            TensorSnapshot tensor = tensors.get(name);
            if (tensor.shape().rank() > 64) {
                throw new IOException("Checkpoint format supports ranks up to 64");
            }
            out.writeUTF(name);
            out.writeByte(tensor.dtype().ordinal());
            out.writeInt(tensor.shape().rank());
            for (long dimension : tensor.shape().dimensions()) {
                out.writeLong(dimension);
            }
            out.writeInt(Math.toIntExact(tensor.shape().elements()));
            writePayload(out, tensor, block);
        }
    }

    /** One bounded buffer per archive; snapshot copies and v1 NaN canonicalization remain unchanged. */
    private static void writePayload(DataOutputStream out, TensorSnapshot tensor, ByteBuffer block) throws IOException {
        Object data = tensor.valuesCopy();
        int length = Math.toIntExact(tensor.shape().elements()), stride = tensor.dtype().bytes();
        for (int offset = 0; offset < length; ) {
            int count = Math.min(length - offset, block.capacity() / stride);
            block.clear();
            switch (tensor.dtype()) {
                case FP32 -> {
                    var values = (float[]) data;
                    for (int i = 0; i < count; i++) block.putInt(Float.floatToIntBits(values[offset + i]));
                }
                case INT32 -> {
                    var values = (int[]) data;
                    for (int i = 0; i < count; i++) block.putInt(values[offset + i]);
                }
                case BOOL -> {
                    var values = (boolean[]) data;
                    for (int i = 0; i < count; i++) block.put((byte) (values[offset + i] ? 1 : 0));
                }
                case FP16, BF16 -> {
                    var values = (short[]) data;
                    for (int i = 0; i < count; i++) block.putShort(values[offset + i]);
                }
            }
            out.write(block.array(), 0, count * stride);
            offset += count;
        }
    }

    private static Map<String, TensorSnapshot> readTensors(DataInputStream in, CountedInput counted, ByteBuffer block) throws IOException {
        int count = count(in);
        Map<String, TensorSnapshot> result = new LinkedHashMap<>();
        for (int i = 0; i < count; i++) {
            String name = in.readUTF();
            int type = in.readUnsignedByte();
            int rank = in.readInt();
            if (type >= DType.values().length || rank < 0 || rank > 64) {
                throw new IOException("Invalid tensor type/rank");
            }
            long[] dimensions = new long[rank];
            for (int axis = 0; axis < rank; axis++) {
                dimensions[axis] = in.readLong();
            }
            Shape shape = Shape.of(dimensions);
            int n = count(in);
            DType dtype = DType.values()[type];
            if (shape.elements() != n || Math.multiplyExact((long) n, dtype.bytes()) > counted.remaining() - Long.BYTES) {
                throw new IOException("Invalid/truncated tensor payload");
            }
            TensorSnapshot tensor = readPayload(in, shape, dtype, n, block);
            if (result.putIfAbsent(name, tensor) != null) {
                throw new IOException("Duplicate tensor name");
            }
        }
        return result;
    }

    private static TensorSnapshot readPayload(DataInputStream in, Shape shape, DType dtype, int length, ByteBuffer block) throws IOException {
        Object data = switch (dtype) {
            case FP32 -> new float[length];
            case INT32 -> new int[length];
            case BOOL -> new boolean[length];
            case FP16, BF16 -> new short[length];
        };
        int stride = dtype.bytes();
        for (int offset = 0; offset < length; ) {
            int count = Math.min(length - offset, block.capacity() / stride);
            in.readFully(block.array(), 0, count * stride);
            block.clear();
            switch (dtype) {
                case FP32 -> {
                    var values = (float[]) data;
                    for (int i = 0; i < count; i++) values[offset + i] = Float.intBitsToFloat(block.getInt());
                }
                case INT32 -> {
                    var values = (int[]) data;
                    for (int i = 0; i < count; i++) values[offset + i] = block.getInt();
                }
                case BOOL -> {
                    var values = (boolean[]) data;
                    for (int i = 0; i < count; i++) values[offset + i] = block.get() != 0;
                }
                case FP16, BF16 -> {
                    var values = (short[]) data;
                    for (int i = 0; i < count; i++) values[offset + i] = block.getShort();
                }
            }
            offset += count;
        }
        return switch (dtype) {
            case FP32 -> new TensorSnapshot(shape, (float[]) data);
            case INT32 -> new TensorSnapshot(shape, (int[]) data);
            case BOOL -> new TensorSnapshot(shape, (boolean[]) data);
            case FP16, BF16 -> new TensorSnapshot(shape, dtype, (short[]) data);
        };
    }

    private static int count(DataInputStream in) throws IOException {
        int n = in.readInt();
        if (n < 0) {
            throw new IOException("Negative checkpoint count");
        }
        return n;
    }

    private static void writeStrings(DataOutputStream out, Map<String, String> values) throws IOException {
        out.writeInt(values.size());
        for (String key : new TreeSet<>(values.keySet())) {
            out.writeUTF(key);
            out.writeUTF(values.get(key));
        }
    }

    private static Map<String, String> readStrings(DataInputStream in) throws IOException {
        int count = count(in);
        Map<String, String> result = new LinkedHashMap<>();
        for (int i = 0; i < count; i++) {
            if (result.putIfAbsent(in.readUTF(), in.readUTF()) != null) {
                throw new IOException("Duplicate metadata key");
            }
        }
        return result;
    }

    private static void writeLongs(DataOutputStream out, Map<String, Long> values) throws IOException {
        out.writeInt(values.size());
        for (String key : new TreeSet<>(values.keySet())) {
            out.writeUTF(key);
            out.writeLong(values.get(key));
        }
    }

    private static Map<String, Long> readLongs(DataInputStream in) throws IOException {
        int count = count(in);
        Map<String, Long> result = new LinkedHashMap<>();
        for (int i = 0; i < count; i++) {
            if (result.putIfAbsent(in.readUTF(), in.readLong()) != null) {
                throw new IOException("Duplicate counter key");
            }
        }
        return result;
    }

    public record Loaded(StateDict model, ComponentState auxiliary, Map<String, String> metadata) {
        public Loaded {
            metadata = Map.copyOf(metadata);
        }

        public void restoreModel(Module target) {
            model.applyTo(target);
        }
    }

    private static final class CountedInput extends FilterInputStream {
        private final long size;
        private long count;

        CountedInput(InputStream input, long size) {
            super(input);
            this.size = size;
        }

        long remaining() {
            return size - count;
        }

        @Override
        public int read() throws IOException {
            int value = in.read();
            if (value >= 0) {
                count++;
            }
            return value;
        }

        @Override
        public int read(byte[] buffer, int offset, int length) throws IOException {
            int n = in.read(buffer, offset, length);
            if (n > 0) {
                count += n;
            }
            return n;
        }
    }
}

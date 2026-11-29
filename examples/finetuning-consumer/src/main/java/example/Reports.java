package example;

import com.fasterxml.jackson.core.JsonFactory;
import com.fasterxml.jackson.core.JsonGenerator;

import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;

final class Reports {
    private Reports() {
    }

    static Map<String, Object> map(Object... pairs) {
        var result = new LinkedHashMap<String, Object>();
        for (int i = 0; i < pairs.length; i += 2) {
            result.put((String) pairs[i], pairs[i + 1]);
        }
        return result;
    }

    static String hash(Path path) throws Exception {
        var digest = MessageDigest.getInstance("SHA-256");
        byte[] bytes = new byte[1024 * 1024];
        try (var input = Files.newInputStream(path)) {
            for (int n; (n = input.read(bytes)) != -1; ) {
                digest.update(bytes, 0, n);
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    static void write(Path path, Map<String, Object> values) throws Exception {
        try (var out = new JsonFactory().createGenerator(Files.newOutputStream(path, StandardOpenOption.CREATE_NEW))) {
            out.useDefaultPrettyPrinter();
            value(out, values);
        }
    }

    private static void value(JsonGenerator out, Object value) throws Exception {
        if (value == null) {
            out.writeNull();
        } else if (value instanceof Map<?, ?> map) {
            out.writeStartObject();
            for (var e : map.entrySet()) {
                out.writeFieldName((String) e.getKey());
                value(out, e.getValue());
            }
            out.writeEndObject();
        } else if (value instanceof Iterable<?> list) {
            out.writeStartArray();
            for (var item : list) {
                value(out, item);
            }
            out.writeEndArray();
        } else if (value instanceof int[] array) {
            out.writeArray(array, 0, array.length);
        } else if (value instanceof long[] array) {
            out.writeArray(array, 0, array.length);
        } else if (value instanceof boolean[] array) {
            out.writeStartArray();
            for (boolean flag : array) out.writeBoolean(flag);
            out.writeEndArray();
        } else if (value instanceof Boolean flag) {
            out.writeBoolean(flag);
        } else if (value instanceof Float || value instanceof Double) {
            double number = ((Number) value).doubleValue();
            if (!Double.isFinite(number)) {
                throw new IllegalArgumentException("Nonfinite report number");
            }
            out.writeNumber(number);
        } else if (value instanceof Number number) {
            out.writeNumber(number.longValue());
        } else {
            out.writeString(value.toString());
        }
    }
}

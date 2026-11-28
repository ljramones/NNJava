package org.dynamisengine.nn.bench;

import com.fasterxml.jackson.core.JsonFactory;
import com.fasterxml.jackson.core.JsonGenerator;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

final class BenchmarkReports {
    private BenchmarkReports() {
    }

    static Map<String, Object> map(Object... pairs) {
        var result = new LinkedHashMap<String, Object>();
        for (int i = 0; i < pairs.length; i += 2) {
            result.put((String) pairs[i], pairs[i + 1]);
        }
        return result;
    }

    static void write(Path path, Map<String, Object> document) throws IOException {
        try (var out = new JsonFactory().createGenerator(Files.newOutputStream(path))) {
            out.useDefaultPrettyPrinter();
            value(out, document);
        }
    }

    private static void value(JsonGenerator out, Object value) throws IOException {
        if (value == null) {
            out.writeNull();
        } else if (value instanceof Map<?, ?> map) {
            out.writeStartObject();
            for (var entry : map.entrySet()) {
                out.writeFieldName((String) entry.getKey());
                value(out, entry.getValue());
            }
            out.writeEndObject();
        } else if (value instanceof Iterable<?> values) {
            out.writeStartArray();
            for (var item : values) {
                value(out, item);
            }
            out.writeEndArray();
        } else if (value instanceof int[] values) {
            out.writeArray(values, 0, values.length);
        } else if (value instanceof long[] values) {
            out.writeArray(values, 0, values.length);
        } else if (value instanceof Boolean flag) {
            out.writeBoolean(flag);
        } else if (value instanceof Float || value instanceof Double) {
            out.writeNumber(((Number) value).doubleValue());
        } else if (value instanceof Number number) {
            out.writeNumber(number.longValue());
        } else {
            out.writeString(value.toString());
        }
    }
}

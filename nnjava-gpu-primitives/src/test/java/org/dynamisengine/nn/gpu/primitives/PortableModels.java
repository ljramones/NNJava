package org.dynamisengine.nn.gpu.primitives;

import java.nio.ByteBuffer;
import java.util.Map;
import org.dynamisengine.gpu.kernels.Cast;
import org.dynamisengine.gpu.kernels.Elementwise;
import org.dynamisengine.nn.cpu.Softmax;
import org.dynamisengine.vectrix.core.ReproducibleMath;

/** Scalar reference for the shared kernels used by the fixed-order parity suite. */
final class PortableModels {
    private final Map<String, Long> params;
    private final Map<Integer, ByteBuffer> slots;

    private PortableModels(Map<String, Long> params, Map<Integer, ByteBuffer> slots) {
        this.params = params;
        this.slots = slots;
    }

    static void dispatch(String name, Map<Integer, Integer> spec, Map<String, Long> u,
            Map<String, Float> f, Map<Integer, ByteBuffer> slots) {
        var model = new PortableModels(u, slots);
        int op = spec.getOrDefault(0, 0);
        int variant = spec.getOrDefault(1, 0);
        switch (name) {
            case "cast" -> model.cast(Cast.Type.values()[op], Cast.Type.values()[variant]);
            case "ew_binary" -> model.binary(Elementwise.Binary.values()[op], variant);
            case "ew_unary_exact" -> model.unary(Elementwise.Unary.values()[op], variant);
            case "reduce_lse_exact" -> model.logSumExp();
            case "cross_entropy" -> model.crossEntropy(f.get("scale"), op != 0);
            default -> throw new AssertionError(name);
        }
    }

    private int param(String key) { return Math.toIntExact(params.get(key)); }

    private void cast(Cast.Type from, Cast.Type to) {
        ByteBuffer x = slots.get(0), y = slots.get(1);
        for (int i = 0; i < param("elements"); i++) {
            int in = (param("xOffset") + i * param("xStride3")) * from.bytes();
            int out = (param("yOffset") + i * param("yStride3")) * to.bytes();
            int value = Cast.reference(from, to, from.bytes() == 2 ? x.getShort(in) : x.getInt(in));
            if (to.bytes() == 2) y.putShort(out, (short) value);
            else y.putInt(out, value);
        }
    }

    private void unary(Elementwise.Unary op, int inPlace) {
        ByteBuffer y = slots.get(1);
        for (int i = 0; i < param("count"); i++) {
            int at = 4 * (param("yOffset") + i * param("yStride3"));
            float x = inPlace != 0 ? y.getFloat(at) : slots.get(0).getFloat(4 * (param("xOffset") + i * param("xStride3")));
            float value = switch (op) {
                case EXP -> ReproducibleMath.exp(x);
                case LOG -> ReproducibleMath.log(x);
                case TANH -> ReproducibleMath.tanh(x);
                default -> Elementwise.apply(op, x);
            };
            y.putFloat(at, value);
        }
    }

    private void binary(Elementwise.Binary op, int inPlace) {
        ByteBuffer y = slots.get(2);
        for (int i = 0; i < param("count"); i++) {
            int at = 4 * (param("yOffset") + i * param("yStride3"));
            float a = (inPlace & 1) != 0 ? y.getFloat(at) : slots.get(0).getFloat(4 * (param("aOffset") + i * param("aStride3")));
            float b = (inPlace & 2) != 0 ? y.getFloat(at) : slots.get(1).getFloat(4 * (param("bOffset") + i * param("bStride3")));
            y.putFloat(at, Elementwise.apply(op, a, b));
        }
    }

    private void logSumExp() {
        float[] x = new float[param("xExtent3")], scratch = new float[x.length];
        for (int r = 0; r < param("rows"); r++) {
            int start = param("xOffset") + r * param("xStride2");
            for (int j = 0; j < x.length; j++) x[j] = slots.get(0).getFloat(4 * (start + j * param("xStride3")));
            slots.get(1).putFloat(4 * (param("yOffset") + r * param("yStride2")), Softmax.logSumExp(x, 0, x.length, scratch, 0));
        }
    }

    private void crossEntropy(float scale, boolean precomputed) {
        int vocab = param("vocab");
        for (int r = 0; r < param("rows"); r++) {
            int target = slots.get(1).getInt(4 * (param("targetOff") + r));
            boolean ignored = target == CrossEntropy.IGNORE;
            if (!ignored && Integer.compareUnsigned(target, vocab) >= 0) {
                ByteBuffer errors = slots.get(5);
                errors.putInt(0, errors.getInt(0) | 1);
                if (errors.getInt(8) == 0) errors.putInt(4, ~r);
                errors.putInt(8, errors.getInt(8) + 1);
                continue;
            }
            int base = param("logitsOff") + r * param("ld");
            ByteBuffer logits = slots.get(param("inPlace") != 0 ? 4 : 0);
            float lse = slots.get(2).getFloat(r * 4);
            slots.get(3).putFloat(4 * (param("lossOff") + r), ignored ? 0f : lse - logits.getFloat(4 * (base + target)));
            if (param("grad") == 0) continue;
            for (int j = 0; j < vocab; j++) {
                float p = precomputed ? slots.get(6).getFloat(4 * (r * vocab + j))
                        : (float) Math.exp(logits.getFloat(4 * (base + j)) - lse);
                float gradient = ignored ? 0f : scale * (p - (j == target ? 1f : 0f));
                slots.get(4).putFloat(4 * (param("gradientOff") + r * param("lddl") + j), gradient);
            }
        }
    }
}

package org.dynamisengine.nn.gpu.primitives;

import java.util.List;
import org.dynamisengine.gpu.api.compute.GpuDevice;
import org.dynamisengine.gpu.api.compute.kit.AccuracyContract;
import org.dynamisengine.gpu.api.compute.kit.AccuracyContract.*;
import org.dynamisengine.gpu.kernels.StridedElementwise;

/** FP32 activations and their backward operations on strided views. */
public final class Activations extends StridedElementwise<Activations.Unary, Activations.Binary> {
    public enum Unary {
        RELU, SILU, GELU, SIGMOID;

        public boolean exact() { return this == RELU; }
    }

    public enum Binary {
        SWIGLU, RELU_BACKWARD, SILU_BACKWARD, GELU_BACKWARD, SIGMOID_BACKWARD, TANH_BACKWARD;

        public boolean exact() { return this == RELU_BACKWARD; }
    }

    private Activations(GpuDevice device) {
        super(device, GemmF16.KERNELS, "activation_unary", "activation_binary", Unary.class, Binary.class);
    }

    public static Activations create(GpuDevice device) { return new Activations(device); }

    /** The CPU result: bit for bit the GPU's for {@link Unary#exact()} operations; Java's {@code Math} otherwise. */
    public static float apply(Unary op, float x) {
        return switch (op) {
            case RELU -> x < 0 ? 0f : x;
            case SILU -> x / (1f + (float) Math.exp(-x));
            case GELU -> {
                float u = GemmF16.GELU_SCALE * (x + GemmF16.GELU_CUBIC * x * x * x);
                yield 0.5f * x * (1f + (1f - 2f / ((float) Math.exp(2f * u) + 1f)));
            }
            case SIGMOID -> 1f / (1f + (float) Math.exp(-x));
        };
    }

    /** The CPU result: bit for bit the GPU's for {@link Binary#exact()} operations; the correctly rounded quotient for DIV. */
    public static float apply(Binary op, float a, float b) {
        return switch (op) {
            case SWIGLU -> a / (1f + (float) Math.exp(-a)) * b;
            case RELU_BACKWARD -> a > 0 ? b : 0f;
            case SILU_BACKWARD -> {
                float s = 1f / (1f + (float) Math.exp(-a));
                yield b * (s * (1f + a * (1f - s)));
            }
            case GELU_BACKWARD -> {
                float u = GemmF16.GELU_SCALE * (a + GemmF16.GELU_CUBIC * a * a * a);
                float t = 1f - 2f / ((float) Math.exp(2f * u) + 1f);
                float du = GemmF16.GELU_SCALE * (1f + 3f * GemmF16.GELU_CUBIC * a * a);
                yield b * (0.5f * (1f + t) + 0.5f * a * (1f - t * t) * du);
            }
            case SIGMOID_BACKWARD -> {
                double e = Math.exp(-Math.abs((double) a));
                yield (float) (b * (e / ((1 + e) * (1 + e))));
            }
            case TANH_BACKWARD -> {
                double e = Math.exp(-2 * Math.abs((double) a));
                yield (float) (b * (4 * e / ((1 + e) * (1 + e))));
            }
        };
    }

    /** The accuracy contract of {@code op}. */
    public static AccuracyContract contract(Unary op) {
        String name = "Activations " + op;
        if (op.exact()) {
            return new AccuracyContract(name, List.of("FP32"), "none", "FP32", Order.FIXED, Bound.exact(), "Activations.apply");
        }
        Bound bound = switch (op) {
            case SILU -> Bound.formula("(7 + 2|x|) ULP: exp's (3 + 2|x| on Vulkan) through 1 + e and a 2.5 ULP division");
            case GELU -> Bound.formula("(8 + 4|u|) ULP of y plus |x| 2^-22 absolute, u = sqrt(2/pi)(x + 0.044715 x^3): exp's error, and "
                    + "the cancellation of 1 + tanh(u) for x below about -3");
            case SIGMOID -> Bound.formula("(6 + 2|x|) ULP: exp's (3 + 2|x| on Vulkan) through 1 + e and a 2.5 ULP division");
            case RELU -> throw new AssertionError(op);
        };
        return new AccuracyContract(name, List.of("FP32"), "none", "FP32", Order.DEVICE, bound, "");
    }

    /** The accuracy contract of {@code op}. */
    public static AccuracyContract contract(Binary op) {
        String name = "Activations " + op;
        if (op.exact()) {
            return new AccuracyContract(name, List.of("FP32", "FP32"), "none", "FP32, correctly rounded", Order.FIXED,
                    Bound.exact(), "Activations.apply");
        }
        if (op == Binary.SWIGLU) {
            return new AccuracyContract(name, List.of("FP32", "FP32"), "none", "FP32", Order.DEVICE,
                    Bound.formula("(8 + 2|a|) ULP: SiLU's (7 + 2|a|), then one rounded product"), "");
        }
        if (op == Binary.SILU_BACKWARD) {
            return new AccuracyContract(name, List.of("FP32", "FP32"), "none", "FP32", Order.DEVICE,
                    Bound.formula("absolute, |dy| times the error of s (1 + x (1 - s)) carried through each step from sigmoid's "
                            + "(7 + 2|x|) ULP, each step's rounding relative to the magnitude of its terms (the derivative "
                            + "crosses zero near x = -1.28, where a relative bound cannot hold)"), "");
        }
        if (op == Binary.SIGMOID_BACKWARD || op == Binary.TANH_BACKWARD) {
            String e = op == Binary.SIGMOID_BACKWARD ? "exp(-|x|)'s (3 + 2|x|)" : "exp(-2|x|)'s (3 + 4|x|)";
            return new AccuracyContract(name, List.of("FP32", "FP32"), "none", "FP32", Order.DEVICE,
                    Bound.formula("(9 + " + (op == Binary.SIGMOID_BACKWARD ? "2" : "4") + "|x|) ULP of dx: " + e + " ULP, three roundings, a 2.5 ULP "
                            + "division and the product with dy; relative everywhere (no cancellation). Where the exponential is below 2^-126 (|x| above "
                            + "about 87, or 43.6 for tanh) a device that flushes subnormals may give 0"), "");
        }
        if (op == Binary.GELU_BACKWARD) {
            return new AccuracyContract(name, List.of("FP32", "FP32"), "none", "FP32", Order.DEVICE,
                    Bound.formula("absolute, |dy| times the error of 0.5 (1 + t) + 0.5 x (1 - t^2) du carried through each step "
                            + "from exp(2u)'s (4 + 4|u|) ULP and the rounding of u, relative to the magnitudes of the terms"), "");
        }
        throw new AssertionError(op);
    }

}

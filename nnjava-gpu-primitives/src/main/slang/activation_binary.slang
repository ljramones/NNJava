#include "dynamis/elementwise_params.slang"

float binary(float a, float b)
{
    switch (OP)
    {
    case 0: return a / (1.0f + exp(-a)) * b;                // SWIGLU (1.10.0): silu(a) * b
    case 1: return a > 0.0f ? b : 0.0f;                     // RELU_BACKWARD: dy where x > 0, else 0 (NaN x gives 0)
    case 2:                                                 // SILU_BACKWARD: dy s (1 + x (1 - s)), s = sigmoid(x)
    {
        float s = 1.0f / (1.0f + exp(-a));
        return b * (s * (1.0f + a * (1.0f - s)));
    }
    case 3:                                                 // GELU_BACKWARD, the tanh form's derivative
    {
        float u = 0.7978845608f * (a + 0.044715f * a * a * a);
        float t = 1.0f - 2.0f / (exp(2.0f * u) + 1.0f);
        float du = 0.7978845608f * (1.0f + 3.0f * 0.044715f * a * a);
        return b * (0.5f * (1.0f + t) + 0.5f * a * (1.0f - t * t) * du);
    }
    case 4:                                                // SIGMOID_BACKWARD: dy s (1 - s) = dy e / (1 + e)^2
    {
        float e = exp(-asfloat(asuint(a) & 0x7FFFFFFFu));
        return b * (e / ((1.0f + e) * (1.0f + e)));
    }
    default:                                                // TANH_BACKWARD: dy (1 - t^2) = dy 4e / (1 + e)^2
    {
        float e = exp(-2.0f * asfloat(asuint(a) & 0x7FFFFFFFu));
        return b * (4.0f * e / ((1.0f + e) * (1.0f + e)));
    }
    }
}

#define DG_ELEMENTWISE_ENTRY activation_binary
#include "dynamis/elementwise_binary.slang"

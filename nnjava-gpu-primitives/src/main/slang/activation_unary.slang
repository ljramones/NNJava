#include "dynamis/elementwise_params.slang"

float unary(float x)
{
    switch (OP)
    {
    case 0: return x < 0.0f ? 0.0f : x;                     // RELU: NaN passes through, -0 stays -0
    case 1: return x / (1.0f + exp(-x));                    // SILU (1.10.0)
    case 2:                                                // GELU, its tanh form (1.10.0): as GemmF16's epilogue
    {
        float u = 0.7978845608f * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + (1.0f - 2.0f / (exp(2.0f * u) + 1.0f)));
    }
    default: return 1.0f / (1.0f + exp(-x));                // SIGMOID (1.14.0)
    }
}

#define DG_ELEMENTWISE_ENTRY activation_unary
#include "dynamis/elementwise_unary.slang"

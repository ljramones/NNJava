#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
float readHalf_0(uint x_0)
{
    return (as_type<half>((ushort)((x_0 & 65535U))));
}

float activationSum8_0(uint4 av_0, float sum_0)
{
    return sum_0 + readHalf_0(av_0[0U]) + readHalf_0((av_0[0U]) >> 16U) + readHalf_0(av_0[1U]) + readHalf_0((av_0[1U]) >> 16U) + readHalf_0(av_0[2U]) + readHalf_0((av_0[2U]) >> 16U) + readHalf_0(av_0[3U]) + readHalf_0((av_0[3U]) >> 16U);
}

float dot8_0(uint4 av_1, uint low_0, uint high_0, float sum_1)
{
    return fma(readHalf_0((av_1[3U]) >> 16U), float(int((low_0 >> 28U) & 15U)), fma(readHalf_0((av_1[3U]) >> 0U), float(int((low_0 >> 24U) & 15U)), fma(readHalf_0((av_1[2U]) >> 16U), float(int((low_0 >> 20U) & 15U)), fma(readHalf_0((av_1[2U]) >> 0U), float(int((low_0 >> 16U) & 15U)), fma(readHalf_0((av_1[1U]) >> 16U), float(int((low_0 >> 12U) & 15U)), fma(readHalf_0((av_1[1U]) >> 0U), float(int((low_0 >> 8U) & 15U)), fma(readHalf_0((av_1[0U]) >> 16U), float(int((low_0 >> 4U) & 15U)), fma(readHalf_0((av_1[0U]) >> 0U), float(int((low_0 >> 0U) & 15U)), sum_1))))))));
}

struct KernelContext_0
{
    uint4 device* activations_0;
    uint4 device* packedVectors_0;
    half device* output_0;
    half device* residual_0;
};

float contribute_0(uint row_0, uint unit_0, uint4 a0_0, uint4 a1_0, uint4 a2_0, uint4 a3_0, float sumA_0, float acc_0, KernelContext_0 thread* kernelContext_0)
{
    uint address_0 = row_0 * 448U + unit_0;
    uint4 low_1 = kernelContext_0->packedVectors_0[address_0];
    uint sub_0 = unit_0 & 7U;
    uint4 param_0 = kernelContext_0->packedVectors_0[1835008U + address_0 / 8U];
    uint shift_0 = 8U * (sub_0 & 3U);
    uint s_0 = ((param_0.y) >> shift_0) & 255U;
    uint m_0 = ((param_0.z) >> shift_0) & 255U;
    uint sm_0 = ((param_0.w) >> shift_0) & 255U;
    bool _S1 = sub_0 < 4U;
    uint sc_0;
    if(_S1)
    {
        sc_0 = s_0 & 63U;
    }
    else
    {
        sc_0 = (sm_0 & 15U) | ((s_0 >> 6U) << 4U);
    }
    uint mn_0;
    if(_S1)
    {
        mn_0 = m_0 & 63U;
    }
    else
    {
        mn_0 = (sm_0 >> 4U) | ((m_0 >> 6U) << 4U);
    }
    uint _S2 = param_0.x;
    return acc_0 + (readHalf_0(_S2) * float(sc_0) * dot8_0(a3_0, low_1.w, 0U, dot8_0(a2_0, low_1.z, 0U, dot8_0(a1_0, low_1.y, 0U, dot8_0(a0_0, low_1.x, 0U, 0.0)))) - readHalf_0(_S2 >> 16U) * float(mn_0) * sumA_0);
}

[[kernel]] void step16_down_q4_r2(uint3 group_0 [[threadgroup_position_in_grid]], uint3 thread_0 [[thread_position_in_threadgroup]], uint4 device* activations_1 [[buffer(0)]], uint4 device* packedVectors_1 [[buffer(1)]], half device* output_1 [[buffer(4)]], half device* residual_1 [[buffer(3)]])
{
    thread KernelContext_0 kernelContext_1;
    (&kernelContext_1)->activations_0 = activations_1;
    (&kernelContext_1)->packedVectors_0 = packedVectors_1;
    (&kernelContext_1)->output_0 = output_1;
    (&kernelContext_1)->residual_0 = residual_1;
    uint _S3 = thread_0.x;
    uint lane_0 = _S3 & 31U;
    uint firstRow_0 = (group_0.x * 2U + _S3 / 32U) * 2U;
    float arow0_0 = 0.0;
    float arow1_0 = 0.0;
    uint unit_1 = lane_0;
    for(;;)
    {
        if(unit_1 < 448U)
        {
        }
        else
        {
            break;
        }
        uint _S4 = 4U * unit_1;
        uint4 a0_1 = (&kernelContext_1)->activations_0[_S4];
        uint4 a1_1 = (&kernelContext_1)->activations_0[_S4 + 1U];
        uint4 a2_1 = (&kernelContext_1)->activations_0[_S4 + 2U];
        uint4 a3_1 = (&kernelContext_1)->activations_0[_S4 + 3U];
        float sumA_1 = activationSum8_0(a3_1, activationSum8_0(a2_1, activationSum8_0(a1_1, activationSum8_0(a0_1, 0.0))));
        float _S5 = contribute_0(firstRow_0, unit_1, a0_1, a1_1, a2_1, a3_1, sumA_1, arow0_0, &kernelContext_1);
        float _S6 = contribute_0(firstRow_0 + 1U, unit_1, a0_1, a1_1, a2_1, a3_1, sumA_1, arow1_0, &kernelContext_1);
        uint unit_2 = unit_1 + 32U;
        arow0_0 = _S5;
        arow1_0 = _S6;
        unit_1 = unit_2;
    }
    int _S7 = int((lane_0 + 16U) & 31U);
    float _S8 = (simd_shuffle((arow0_0), ushort((_S7))));
    float arow0_1 = arow0_0 + _S8;
    float _S9 = (simd_shuffle((arow1_0), ushort((_S7))));
    float arow1_1 = arow1_0 + _S9;
    int _S10 = int((lane_0 + 8U) & 31U);
    float _S11 = (simd_shuffle((arow0_1), ushort((_S10))));
    float arow0_2 = arow0_1 + _S11;
    float _S12 = (simd_shuffle((arow1_1), ushort((_S10))));
    float arow1_2 = arow1_1 + _S12;
    int _S13 = int((lane_0 + 4U) & 31U);
    float _S14 = (simd_shuffle((arow0_2), ushort((_S13))));
    float arow0_3 = arow0_2 + _S14;
    float _S15 = (simd_shuffle((arow1_2), ushort((_S13))));
    float arow1_3 = arow1_2 + _S15;
    int _S16 = int((lane_0 + 2U) & 31U);
    float _S17 = (simd_shuffle((arow0_3), ushort((_S16))));
    float arow0_4 = arow0_3 + _S17;
    float _S18 = (simd_shuffle((arow1_3), ushort((_S16))));
    float arow1_4 = arow1_3 + _S18;
    int _S19 = int((lane_0 + 1U) & 31U);
    float _S20 = (simd_shuffle((arow0_4), ushort((_S19))));
    float arow0_5 = arow0_4 + _S20;
    float _S21 = (simd_shuffle((arow1_4), ushort((_S19))));
    float arow1_5 = arow1_4 + _S21;
    if(lane_0 == 0U)
    {
        *((&kernelContext_1)->output_0+firstRow_0) = half(arow0_5 + float((&kernelContext_1)->residual_0[firstRow_0]));
        uint _S22 = firstRow_0 + 1U;
        *((&kernelContext_1)->output_0+_S22) = half(arow1_5 + float((&kernelContext_1)->residual_0[_S22]));
    }
    return;
}


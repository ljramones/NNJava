#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
struct KernelContext_0
{
    uint device* activations_0;
    uint32_t device* weights_0;
    half device* output_0;
};

uint4 activationWords_0(uint chunk_0, KernelContext_0 thread* kernelContext_0)
{
    uint word_0 = chunk_0 * 4U;
    return uint4(kernelContext_0->activations_0[word_0], kernelContext_0->activations_0[word_0 + 1U], kernelContext_0->activations_0[word_0 + 2U], kernelContext_0->activations_0[word_0 + 3U]);
}

float readHalf_0(uint x_0)
{
    return (as_type<half>((ushort)((x_0 & 65535U))));
}

float activationSum8_0(uint4 av_0, float sum_0)
{
    return sum_0 + readHalf_0(av_0[0U]) + readHalf_0((av_0[0U]) >> 16U) + readHalf_0(av_0[1U]) + readHalf_0((av_0[1U]) >> 16U) + readHalf_0(av_0[2U]) + readHalf_0((av_0[2U]) >> 16U) + readHalf_0(av_0[3U]) + readHalf_0((av_0[3U]) >> 16U);
}

uint4 packedWords_0(uint byteAddress_0, KernelContext_0 thread* kernelContext_1)
{
    uint _S1 = as_type<uint>(kernelContext_1->weights_0[(uint(int(byteAddress_0)))>>2]);
    uint _S2 = as_type<uint>(kernelContext_1->weights_0[(uint(int(byteAddress_0 + 4U)))>>2]);
    uint _S3 = as_type<uint>(kernelContext_1->weights_0[(uint(int(byteAddress_0 + 8U)))>>2]);
    uint _S4 = as_type<uint>(kernelContext_1->weights_0[(uint(int(byteAddress_0 + 12U)))>>2]);
    return uint4(_S1, _S2, _S3, _S4);
}

float dot8_0(uint4 av_1, uint low_0, uint high_0, float sum_1)
{
    return fma(readHalf_0((av_1[3U]) >> 16U), float(int((low_0 >> 28U) & 15U)), fma(readHalf_0((av_1[3U]) >> 0U), float(int((low_0 >> 24U) & 15U)), fma(readHalf_0((av_1[2U]) >> 16U), float(int((low_0 >> 20U) & 15U)), fma(readHalf_0((av_1[2U]) >> 0U), float(int((low_0 >> 16U) & 15U)), fma(readHalf_0((av_1[1U]) >> 16U), float(int((low_0 >> 12U) & 15U)), fma(readHalf_0((av_1[1U]) >> 0U), float(int((low_0 >> 8U) & 15U)), fma(readHalf_0((av_1[0U]) >> 16U), float(int((low_0 >> 4U) & 15U)), fma(readHalf_0((av_1[0U]) >> 0U), float(int((low_0 >> 0U) & 15U)), sum_1))))))));
}

float contribute_0(uint row_0, uint unit_0, uint4 a0_0, uint4 a1_0, uint4 a2_0, uint4 a3_0, float sumA_0, float acc_0, KernelContext_0 thread* kernelContext_2)
{
    uint address_0 = row_0 * 128U + unit_0;
    uint4 _S5 = packedWords_0(16U * address_0, kernelContext_2);
    uint sub_0 = unit_0 & 7U;
    uint4 _S6 = packedWords_0(2097152U + address_0 / 8U * 16U, kernelContext_2);
    uint shift_0 = 8U * (sub_0 & 3U);
    uint s_0 = ((_S6.y) >> shift_0) & 255U;
    uint m_0 = ((_S6.z) >> shift_0) & 255U;
    uint sm_0 = ((_S6.w) >> shift_0) & 255U;
    bool _S7 = sub_0 < 4U;
    uint sc_0;
    if(_S7)
    {
        sc_0 = s_0 & 63U;
    }
    else
    {
        sc_0 = (sm_0 & 15U) | ((s_0 >> 6U) << 4U);
    }
    uint mn_0;
    if(_S7)
    {
        mn_0 = m_0 & 63U;
    }
    else
    {
        mn_0 = (sm_0 >> 4U) | ((m_0 >> 6U) << 4U);
    }
    uint _S8 = _S6.x;
    return acc_0 + (readHalf_0(_S8) * float(sc_0) * dot8_0(a3_0, _S5.w, 0U, dot8_0(a2_0, _S5.z, 0U, dot8_0(a1_0, _S5.y, 0U, dot8_0(a0_0, _S5.x, 0U, 0.0)))) - readHalf_0(_S8 >> 16U) * float(mn_0) * sumA_0);
}

[[kernel]] void gemm_q4k_kv(uint3 group_0 [[threadgroup_position_in_grid]], uint3 thread_0 [[thread_position_in_threadgroup]], uint device* activations_1 [[buffer(0)]], uint32_t device* weights_1 [[buffer(1)]], half device* output_1 [[buffer(2)]])
{
    thread KernelContext_0 kernelContext_3;
    (&kernelContext_3)->activations_0 = activations_1;
    (&kernelContext_3)->weights_0 = weights_1;
    (&kernelContext_3)->output_0 = output_1;
    uint _S9 = group_0.x;
    bool _S10;
    if(_S9 >= 512U)
    {
        _S10 = true;
    }
    else
    {
        _S10 = (group_0.y) != 0U;
    }
    if(_S10)
    {
        _S10 = true;
    }
    else
    {
        _S10 = (group_0.z) != 0U;
    }
    if(_S10)
    {
        return;
    }
    uint _S11 = thread_0.x;
    uint lane_0 = _S11 & 31U;
    uint row_1 = _S9 * 2U + _S11 / 32U;
    float acc_1 = 0.0;
    uint unit_1 = lane_0;
    for(;;)
    {
        if(unit_1 < 128U)
        {
        }
        else
        {
            break;
        }
        uint _S12 = 4U * unit_1;
        uint4 _S13 = activationWords_0(_S12, &kernelContext_3);
        uint4 _S14 = activationWords_0(_S12 + 1U, &kernelContext_3);
        uint4 _S15 = activationWords_0(_S12 + 2U, &kernelContext_3);
        uint4 _S16 = activationWords_0(_S12 + 3U, &kernelContext_3);
        float _S17 = contribute_0(row_1, unit_1, _S13, _S14, _S15, _S16, activationSum8_0(_S16, activationSum8_0(_S15, activationSum8_0(_S14, activationSum8_0(_S13, 0.0)))), acc_1, &kernelContext_3);
        uint unit_2 = unit_1 + 32U;
        acc_1 = _S17;
        unit_1 = unit_2;
    }
    float _S18 = (simd_shuffle((acc_1), ushort((int((lane_0 + 16U) & 31U)))));
    float acc_2 = acc_1 + _S18;
    float _S19 = (simd_shuffle((acc_2), ushort((int((lane_0 + 8U) & 31U)))));
    float acc_3 = acc_2 + _S19;
    float _S20 = (simd_shuffle((acc_3), ushort((int((lane_0 + 4U) & 31U)))));
    float acc_4 = acc_3 + _S20;
    float _S21 = (simd_shuffle((acc_4), ushort((int((lane_0 + 2U) & 31U)))));
    float acc_5 = acc_4 + _S21;
    float _S22 = (simd_shuffle((acc_5), ushort((int((lane_0 + 1U) & 31U)))));
    float acc_6 = acc_5 + _S22;
    if(lane_0 == 0U)
    {
        *((&kernelContext_3)->output_0+row_1) = half(acc_6);
    }
    return;
}


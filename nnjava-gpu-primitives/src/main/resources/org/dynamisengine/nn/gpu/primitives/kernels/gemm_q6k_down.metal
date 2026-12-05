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

float dot8_0(uint4 av_0, uint low_0, uint high_0, float sum_0)
{
    return fma(readHalf_0((av_0[3U]) >> 16U), float(int(((low_0 >> 28U) & 15U) | (((high_0 >> 14U) & 3U) << 4U)) - int(32)), fma(readHalf_0((av_0[3U]) >> 0U), float(int(((low_0 >> 24U) & 15U) | (((high_0 >> 12U) & 3U) << 4U)) - int(32)), fma(readHalf_0((av_0[2U]) >> 16U), float(int(((low_0 >> 20U) & 15U) | (((high_0 >> 10U) & 3U) << 4U)) - int(32)), fma(readHalf_0((av_0[2U]) >> 0U), float(int(((low_0 >> 16U) & 15U) | (((high_0 >> 8U) & 3U) << 4U)) - int(32)), fma(readHalf_0((av_0[1U]) >> 16U), float(int(((low_0 >> 12U) & 15U) | (((high_0 >> 6U) & 3U) << 4U)) - int(32)), fma(readHalf_0((av_0[1U]) >> 0U), float(int(((low_0 >> 8U) & 15U) | (((high_0 >> 4U) & 3U) << 4U)) - int(32)), fma(readHalf_0((av_0[0U]) >> 16U), float(int(((low_0 >> 4U) & 15U) | (((high_0 >> 2U) & 3U) << 4U)) - int(32)), fma(readHalf_0((av_0[0U]) >> 0U), float(int(((low_0 >> 0U) & 15U) | (((high_0 >> 0U) & 3U) << 4U)) - int(32)), sum_0))))))));
}

struct KernelContext_0
{
    uint4 device* activations_0;
    uint4 device* packedVectors_0;
    uint32_t device* weights_0;
    half device* output_0;
    half device* residual_0;
};

float contribute_0(uint row_0, uint unit_0, uint4 a0_0, uint4 a1_0, uint4 a2_0, uint4 a3_0, float sumA_0, float acc_0, KernelContext_0 thread* kernelContext_0)
{
    uint address_0 = row_0 * 448U + unit_0;
    uint4 low_1 = kernelContext_0->packedVectors_0[address_0];
    uint block_0 = address_0 / 8U;
    uint sub_0 = unit_0 & 7U;
    uint _S1 = 29360128U + 8U * address_0;
    uint _S2 = as_type<uint>(kernelContext_0->weights_0[(_S1)>>2]);
    uint _S3 = as_type<uint>(kernelContext_0->weights_0[(_S1 + 4U)>>2]);
    uint base_0 = 44040192U + 20U * block_0;
    uint _S4 = as_type<uint>(kernelContext_0->weights_0[(uint(int(base_0 + 4U + sub_0 / 2U * 4U)))>>2]);
    uint scales_0 = _S4 >> ((sub_0 & 1U) * 16U);
    int scale0_0 = int(scales_0 << 24U) >> 24U;
    int scale1_0 = int(scales_0 << 16U) >> 24U;
    uint _S5 = as_type<uint>(kernelContext_0->weights_0[(uint(int(base_0)))>>2]);
    float d_0 = readHalf_0(_S5);
    return acc_0 + d_0 * float(scale0_0) * dot8_0(a1_0, low_1.y, _S2 >> 16U, dot8_0(a0_0, low_1.x, _S2, 0.0)) + d_0 * float(scale1_0) * dot8_0(a3_0, low_1.w, _S3 >> 16U, dot8_0(a2_0, low_1.z, _S3, 0.0));
}

[[kernel]] void gemm_q6k_down(uint3 group_0 [[threadgroup_position_in_grid]], uint3 thread_0 [[thread_position_in_threadgroup]], uint4 device* activations_1 [[buffer(0)]], uint4 device* packedVectors_1 [[buffer(1)]], uint32_t device* weights_1 [[buffer(2)]], half device* output_1 [[buffer(4)]], half device* residual_1 [[buffer(3)]])
{
    thread KernelContext_0 kernelContext_1;
    (&kernelContext_1)->activations_0 = activations_1;
    (&kernelContext_1)->packedVectors_0 = packedVectors_1;
    (&kernelContext_1)->weights_0 = weights_1;
    (&kernelContext_1)->output_0 = output_1;
    (&kernelContext_1)->residual_0 = residual_1;
    uint _S6 = group_0.x;
    bool _S7;
    if(_S6 >= 2048U)
    {
        _S7 = true;
    }
    else
    {
        _S7 = (group_0.y) != 0U;
    }
    if(_S7)
    {
        _S7 = true;
    }
    else
    {
        _S7 = (group_0.z) != 0U;
    }
    if(_S7)
    {
        return;
    }
    uint _S8 = thread_0.x;
    uint lane_0 = _S8 & 31U;
    uint row_1 = _S6 * 2U + _S8 / 32U;
    float acc_1 = 0.0;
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
        uint _S9 = 4U * unit_1;
        float _S10 = contribute_0(row_1, unit_1, (&kernelContext_1)->activations_0[_S9], (&kernelContext_1)->activations_0[_S9 + 1U], (&kernelContext_1)->activations_0[_S9 + 2U], (&kernelContext_1)->activations_0[_S9 + 3U], 0.0, acc_1, &kernelContext_1);
        uint unit_2 = unit_1 + 32U;
        acc_1 = _S10;
        unit_1 = unit_2;
    }
    float _S11 = (simd_shuffle((acc_1), ushort((int((lane_0 + 16U) & 31U)))));
    float acc_2 = acc_1 + _S11;
    float _S12 = (simd_shuffle((acc_2), ushort((int((lane_0 + 8U) & 31U)))));
    float acc_3 = acc_2 + _S12;
    float _S13 = (simd_shuffle((acc_3), ushort((int((lane_0 + 4U) & 31U)))));
    float acc_4 = acc_3 + _S13;
    float _S14 = (simd_shuffle((acc_4), ushort((int((lane_0 + 2U) & 31U)))));
    float acc_5 = acc_4 + _S14;
    float _S15 = (simd_shuffle((acc_5), ushort((int((lane_0 + 1U) & 31U)))));
    float acc_6 = acc_5 + _S15;
    if(lane_0 == 0U)
    {
        *((&kernelContext_1)->output_0+row_1) = half(acc_6 + float((&kernelContext_1)->residual_0[row_1]));
    }
    return;
}


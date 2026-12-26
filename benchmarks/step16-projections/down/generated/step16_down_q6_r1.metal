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

[[kernel]] void step16_down_q6_r1(uint3 group_0 [[threadgroup_position_in_grid]], uint3 thread_0 [[thread_position_in_threadgroup]], uint4 device* activations_1 [[buffer(0)]], uint4 device* packedVectors_1 [[buffer(1)]], uint32_t device* weights_1 [[buffer(2)]], half device* output_1 [[buffer(4)]], half device* residual_1 [[buffer(3)]])
{
    thread KernelContext_0 kernelContext_1;
    (&kernelContext_1)->activations_0 = activations_1;
    (&kernelContext_1)->packedVectors_0 = packedVectors_1;
    (&kernelContext_1)->weights_0 = weights_1;
    (&kernelContext_1)->output_0 = output_1;
    (&kernelContext_1)->residual_0 = residual_1;
    uint _S6 = thread_0.x;
    uint lane_0 = _S6 & 31U;
    uint _S7 = group_0.x * 2U + _S6 / 32U;
    float arow0_0 = 0.0;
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
        uint _S8 = 4U * unit_1;
        float _S9 = contribute_0(_S7, unit_1, (&kernelContext_1)->activations_0[_S8], (&kernelContext_1)->activations_0[_S8 + 1U], (&kernelContext_1)->activations_0[_S8 + 2U], (&kernelContext_1)->activations_0[_S8 + 3U], 0.0, arow0_0, &kernelContext_1);
        uint unit_2 = unit_1 + 32U;
        arow0_0 = _S9;
        unit_1 = unit_2;
    }
    float _S10 = (simd_shuffle((arow0_0), ushort((int((lane_0 + 16U) & 31U)))));
    float arow0_1 = arow0_0 + _S10;
    float _S11 = (simd_shuffle((arow0_1), ushort((int((lane_0 + 8U) & 31U)))));
    float arow0_2 = arow0_1 + _S11;
    float _S12 = (simd_shuffle((arow0_2), ushort((int((lane_0 + 4U) & 31U)))));
    float arow0_3 = arow0_2 + _S12;
    float _S13 = (simd_shuffle((arow0_3), ushort((int((lane_0 + 2U) & 31U)))));
    float arow0_4 = arow0_3 + _S13;
    float _S14 = (simd_shuffle((arow0_4), ushort((int((lane_0 + 1U) & 31U)))));
    float arow0_5 = arow0_4 + _S14;
    if(lane_0 == 0U)
    {
        *((&kernelContext_1)->output_0+_S7) = half(arow0_5 + float((&kernelContext_1)->residual_0[_S7]));
    }
    return;
}


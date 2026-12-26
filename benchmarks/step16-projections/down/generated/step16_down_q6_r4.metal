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

[[kernel]] void step16_down_q6_r4(uint3 group_0 [[threadgroup_position_in_grid]], uint3 thread_0 [[thread_position_in_threadgroup]], uint4 device* activations_1 [[buffer(0)]], uint4 device* packedVectors_1 [[buffer(1)]], uint32_t device* weights_1 [[buffer(2)]], half device* output_1 [[buffer(4)]], half device* residual_1 [[buffer(3)]])
{
    thread KernelContext_0 kernelContext_1;
    (&kernelContext_1)->activations_0 = activations_1;
    (&kernelContext_1)->packedVectors_0 = packedVectors_1;
    (&kernelContext_1)->weights_0 = weights_1;
    (&kernelContext_1)->output_0 = output_1;
    (&kernelContext_1)->residual_0 = residual_1;
    uint _S6 = thread_0.x;
    uint lane_0 = _S6 & 31U;
    uint firstRow_0 = (group_0.x * 2U + _S6 / 32U) * 4U;
    float arow0_0 = 0.0;
    float arow1_0 = 0.0;
    float arow2_0 = 0.0;
    float arow3_0 = 0.0;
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
        uint _S7 = 4U * unit_1;
        uint4 a0_1 = (&kernelContext_1)->activations_0[_S7];
        uint4 a1_1 = (&kernelContext_1)->activations_0[_S7 + 1U];
        uint4 a2_1 = (&kernelContext_1)->activations_0[_S7 + 2U];
        uint4 a3_1 = (&kernelContext_1)->activations_0[_S7 + 3U];
        float _S8 = contribute_0(firstRow_0, unit_1, a0_1, a1_1, a2_1, a3_1, 0.0, arow0_0, &kernelContext_1);
        float _S9 = contribute_0(firstRow_0 + 1U, unit_1, a0_1, a1_1, a2_1, a3_1, 0.0, arow1_0, &kernelContext_1);
        float _S10 = contribute_0(firstRow_0 + 2U, unit_1, a0_1, a1_1, a2_1, a3_1, 0.0, arow2_0, &kernelContext_1);
        float _S11 = contribute_0(firstRow_0 + 3U, unit_1, a0_1, a1_1, a2_1, a3_1, 0.0, arow3_0, &kernelContext_1);
        uint unit_2 = unit_1 + 32U;
        arow0_0 = _S8;
        arow1_0 = _S9;
        arow2_0 = _S10;
        arow3_0 = _S11;
        unit_1 = unit_2;
    }
    int _S12 = int((lane_0 + 16U) & 31U);
    float _S13 = (simd_shuffle((arow0_0), ushort((_S12))));
    float arow0_1 = arow0_0 + _S13;
    float _S14 = (simd_shuffle((arow1_0), ushort((_S12))));
    float arow1_1 = arow1_0 + _S14;
    float _S15 = (simd_shuffle((arow2_0), ushort((_S12))));
    float arow2_1 = arow2_0 + _S15;
    float _S16 = (simd_shuffle((arow3_0), ushort((_S12))));
    float arow3_1 = arow3_0 + _S16;
    int _S17 = int((lane_0 + 8U) & 31U);
    float _S18 = (simd_shuffle((arow0_1), ushort((_S17))));
    float arow0_2 = arow0_1 + _S18;
    float _S19 = (simd_shuffle((arow1_1), ushort((_S17))));
    float arow1_2 = arow1_1 + _S19;
    float _S20 = (simd_shuffle((arow2_1), ushort((_S17))));
    float arow2_2 = arow2_1 + _S20;
    float _S21 = (simd_shuffle((arow3_1), ushort((_S17))));
    float arow3_2 = arow3_1 + _S21;
    int _S22 = int((lane_0 + 4U) & 31U);
    float _S23 = (simd_shuffle((arow0_2), ushort((_S22))));
    float arow0_3 = arow0_2 + _S23;
    float _S24 = (simd_shuffle((arow1_2), ushort((_S22))));
    float arow1_3 = arow1_2 + _S24;
    float _S25 = (simd_shuffle((arow2_2), ushort((_S22))));
    float arow2_3 = arow2_2 + _S25;
    float _S26 = (simd_shuffle((arow3_2), ushort((_S22))));
    float arow3_3 = arow3_2 + _S26;
    int _S27 = int((lane_0 + 2U) & 31U);
    float _S28 = (simd_shuffle((arow0_3), ushort((_S27))));
    float arow0_4 = arow0_3 + _S28;
    float _S29 = (simd_shuffle((arow1_3), ushort((_S27))));
    float arow1_4 = arow1_3 + _S29;
    float _S30 = (simd_shuffle((arow2_3), ushort((_S27))));
    float arow2_4 = arow2_3 + _S30;
    float _S31 = (simd_shuffle((arow3_3), ushort((_S27))));
    float arow3_4 = arow3_3 + _S31;
    int _S32 = int((lane_0 + 1U) & 31U);
    float _S33 = (simd_shuffle((arow0_4), ushort((_S32))));
    float arow0_5 = arow0_4 + _S33;
    float _S34 = (simd_shuffle((arow1_4), ushort((_S32))));
    float arow1_5 = arow1_4 + _S34;
    float _S35 = (simd_shuffle((arow2_4), ushort((_S32))));
    float arow2_5 = arow2_4 + _S35;
    float _S36 = (simd_shuffle((arow3_4), ushort((_S32))));
    float arow3_5 = arow3_4 + _S36;
    if(lane_0 == 0U)
    {
        *((&kernelContext_1)->output_0+firstRow_0) = half(arow0_5 + float((&kernelContext_1)->residual_0[firstRow_0]));
        uint _S37 = firstRow_0 + 1U;
        *((&kernelContext_1)->output_0+_S37) = half(arow1_5 + float((&kernelContext_1)->residual_0[_S37]));
        uint _S38 = firstRow_0 + 2U;
        *((&kernelContext_1)->output_0+_S38) = half(arow2_5 + float((&kernelContext_1)->residual_0[_S38]));
        uint _S39 = firstRow_0 + 3U;
        *((&kernelContext_1)->output_0+_S39) = half(arow3_5 + float((&kernelContext_1)->residual_0[_S39]));
    }
    return;
}


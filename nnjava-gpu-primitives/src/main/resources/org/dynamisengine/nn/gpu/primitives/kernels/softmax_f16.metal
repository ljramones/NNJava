#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
float jmax_0(float a_0, float b_0)
{
    if(a_0 != a_0)
    {
        return a_0;
    }
    bool _S1;
    if(a_0 == 0.0)
    {
        _S1 = b_0 == 0.0;
    }
    else
    {
        _S1 = false;
    }
    if(_S1)
    {
        _S1 = (as_type<uint>((a_0))) == 2147483648U;
    }
    else
    {
        _S1 = false;
    }
    if(_S1)
    {
        return b_0;
    }
    float _S2;
    if(a_0 >= b_0)
    {
        _S2 = a_0;
    }
    else
    {
        _S2 = b_0;
    }
    return _S2;
}

struct SoftmaxParams_0
{
    uint m_0;
    uint n_0;
    uint lds_0;
    uint ldy_0;
    uint causal_0;
    uint causalOffset_0;
    uint strideS_0;
    uint strideY_0;
    uint lengths_0;
    uint lengthGroup_0;
};

struct KernelContext_0
{
    SoftmaxParams_0 constant* p_0;
    uint device* lens_0;
    float device* s_0;
    half device* y_0;
    array<float, int(256)> threadgroup* red_0;
    float threadgroup* rowMax_0;
    float threadgroup* rowSum_0;
};

void reduce_0(uint t_0, bool isMax_0, KernelContext_0 thread* kernelContext_0)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float _S3;
    if(t_0 < 128U)
    {
        float a_1 = (*kernelContext_0->red_0)[t_0];
        float b_1 = (*kernelContext_0->red_0)[t_0 + 128U];
        if(isMax_0)
        {
            _S3 = jmax_0(a_1, b_1);
        }
        else
        {
            _S3 = a_1 + b_1;
        }
        (*kernelContext_0->red_0)[t_0] = _S3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 64U)
    {
        float a_2 = (*kernelContext_0->red_0)[t_0];
        float b_2 = (*kernelContext_0->red_0)[t_0 + 64U];
        if(isMax_0)
        {
            _S3 = jmax_0(a_2, b_2);
        }
        else
        {
            _S3 = a_2 + b_2;
        }
        (*kernelContext_0->red_0)[t_0] = _S3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 32U)
    {
        float a_3 = (*kernelContext_0->red_0)[t_0];
        float b_3 = (*kernelContext_0->red_0)[t_0 + 32U];
        if(isMax_0)
        {
            _S3 = jmax_0(a_3, b_3);
        }
        else
        {
            _S3 = a_3 + b_3;
        }
        (*kernelContext_0->red_0)[t_0] = _S3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 16U)
    {
        float a_4 = (*kernelContext_0->red_0)[t_0];
        float b_4 = (*kernelContext_0->red_0)[t_0 + 16U];
        if(isMax_0)
        {
            _S3 = jmax_0(a_4, b_4);
        }
        else
        {
            _S3 = a_4 + b_4;
        }
        (*kernelContext_0->red_0)[t_0] = _S3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 8U)
    {
        float a_5 = (*kernelContext_0->red_0)[t_0];
        float b_5 = (*kernelContext_0->red_0)[t_0 + 8U];
        if(isMax_0)
        {
            _S3 = jmax_0(a_5, b_5);
        }
        else
        {
            _S3 = a_5 + b_5;
        }
        (*kernelContext_0->red_0)[t_0] = _S3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 4U)
    {
        float a_6 = (*kernelContext_0->red_0)[t_0];
        float b_6 = (*kernelContext_0->red_0)[t_0 + 4U];
        if(isMax_0)
        {
            _S3 = jmax_0(a_6, b_6);
        }
        else
        {
            _S3 = a_6 + b_6;
        }
        (*kernelContext_0->red_0)[t_0] = _S3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 2U)
    {
        float a_7 = (*kernelContext_0->red_0)[t_0];
        float b_7 = (*kernelContext_0->red_0)[t_0 + 2U];
        if(isMax_0)
        {
            _S3 = jmax_0(a_7, b_7);
        }
        else
        {
            _S3 = a_7 + b_7;
        }
        (*kernelContext_0->red_0)[t_0] = _S3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t_0 < 1U)
    {
        float a_8 = (*kernelContext_0->red_0)[t_0];
        float b_8 = (*kernelContext_0->red_0)[t_0 + 1U];
        if(isMax_0)
        {
            _S3 = jmax_0(a_8, b_8);
        }
        else
        {
            _S3 = a_8 + b_8;
        }
        (*kernelContext_0->red_0)[t_0] = _S3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
}

constant uint fc_REPRODUCIBLE_MATH_0 [[function_constant(2)]];
constant uint REPRODUCIBLE_MATH_0 = is_function_constant_defined(fc_REPRODUCIBLE_MATH_0) ? fc_REPRODUCIBLE_MATH_0 : 0U;
float jmin_0(float a_9, float b_9)
{
    if(a_9 != a_9)
    {
        return a_9;
    }
    bool _S4;
    if(a_9 == 0.0)
    {
        _S4 = b_9 == 0.0;
    }
    else
    {
        _S4 = false;
    }
    if(_S4)
    {
        _S4 = (as_type<uint>((b_9))) == 2147483648U;
    }
    else
    {
        _S4 = false;
    }
    if(_S4)
    {
        return b_9;
    }
    float _S5;
    if(a_9 <= b_9)
    {
        _S5 = a_9;
    }
    else
    {
        _S5 = b_9;
    }
    return _S5;
}

float reproducibleExp_0(float x_0)
{
    float c_0 = jmin_0(jmax_0(x_0, -104.0), 89.0);
    float kf_0 = c_0 * 1.4426950216293335 + 1.2582912e+07 - 1.2582912e+07;
    float r_0 = fma(kf_0, 0.00021219444170129, fma(kf_0, -0.693359375, c_0));
    int k_0 = int(kf_0);
    int k1_0 = k_0 >> 1U;
    return (fma(fma(fma(fma(fma(fma(0.0001984127011383, r_0, 0.00138888892251998), r_0, 0.00833333376795053), r_0, 0.0416666679084301), r_0, 0.1666666716337204), r_0, 0.5), r_0 * r_0, r_0) + 1.0) * (as_type<float>((uint((k1_0 + int(127)) << 23U)))) * (as_type<float>((uint((k_0 - k1_0 + int(127)) << 23U))));
}

float attentionExp_0(float x_1)
{
    float _S6;
    if(REPRODUCIBLE_MATH_0 != 0U)
    {
        _S6 = reproducibleExp_0(x_1);
    }
    else
    {
        _S6 = exp(x_1);
    }
    return _S6;
}

[[kernel]] void softmax_f16(uint3 group_0 [[threadgroup_position_in_grid]], uint3 local_0 [[thread_position_in_threadgroup]], SoftmaxParams_0 constant* p_1 [[buffer(3)]], uint device* lens_1 [[buffer(2)]], float device* s_1 [[buffer(0)]], half device* y_1 [[buffer(1)]])
{
    thread KernelContext_0 kernelContext_1;
    (&kernelContext_1)->p_0 = p_1;
    (&kernelContext_1)->lens_0 = lens_1;
    (&kernelContext_1)->s_0 = s_1;
    (&kernelContext_1)->y_0 = y_1;
    threadgroup array<float, int(256)> red_1;
    (&kernelContext_1)->red_0 = &red_1;
    threadgroup float rowMax_1;
    (&kernelContext_1)->rowMax_0 = &rowMax_1;
    threadgroup float rowSum_1;
    (&kernelContext_1)->rowSum_0 = &rowSum_1;
    uint t_1 = local_0.x;
    uint r_1 = group_0.x;
    uint _S7 = group_0.z;
    uint _S8 = _S7 * p_1->strideS_0 + r_1 * p_1->lds_0;
    uint _S9 = _S7 * p_1->strideY_0 + r_1 * p_1->ldy_0;
    uint limit_0;
    if((p_1->causal_0) != 0U)
    {
        limit_0 = min((&kernelContext_1)->p_0->n_0, r_1 + (&kernelContext_1)->p_0->causalOffset_0 + 1U);
    }
    else
    {
        limit_0 = (&kernelContext_1)->p_0->n_0;
    }
    if(((&kernelContext_1)->p_0->lengths_0) != 0U)
    {
        uint _S10 = _S7 / (&kernelContext_1)->p_0->lengthGroup_0;
        limit_0 = min(limit_0, *((&kernelContext_1)->lens_0+_S10));
    }
    float _S11 = (as_type<float>((4286578688U)));
    uint j_0 = t_1;
    float local_1 = _S11;
    for(;;)
    {
        if(j_0 < limit_0)
        {
        }
        else
        {
            break;
        }
        float _S12 = jmax_0(local_1, *((&kernelContext_1)->s_0+(_S8 + j_0)));
        j_0 = j_0 + 256U;
        local_1 = _S12;
    }
    (*(&kernelContext_1)->red_0)[t_1] = local_1;
    reduce_0(t_1, true, &kernelContext_1);
    bool _S13 = t_1 == 0U;
    if(_S13)
    {
        *(&kernelContext_1)->rowMax_0 = (*(&kernelContext_1)->red_0)[int(0)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx_0 = *(&kernelContext_1)->rowMax_0;
    j_0 = t_1;
    local_1 = 0.0;
    for(;;)
    {
        if(j_0 < limit_0)
        {
        }
        else
        {
            break;
        }
        float local_2 = local_1 + attentionExp_0(*((&kernelContext_1)->s_0+(_S8 + j_0)) - mx_0);
        j_0 = j_0 + 256U;
        local_1 = local_2;
    }
    (*(&kernelContext_1)->red_0)[t_1] = local_1;
    reduce_0(t_1, false, &kernelContext_1);
    if(_S13)
    {
        *(&kernelContext_1)->rowSum_0 = (*(&kernelContext_1)->red_0)[int(0)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float _S14 = 1.0 / *(&kernelContext_1)->rowSum_0;
    bool _S15 = (as_type<uint>((mx_0))) == 4286578688U;
    j_0 = t_1;
    for(;;)
    {
        if(j_0 < ((&kernelContext_1)->p_0->n_0))
        {
        }
        else
        {
            break;
        }
        half device* _S16 = (&kernelContext_1)->y_0+(_S9 + j_0);
        bool _S17;
        if(j_0 < limit_0)
        {
            _S17 = !_S15;
        }
        else
        {
            _S17 = false;
        }
        if(_S17)
        {
            local_1 = attentionExp_0(*((&kernelContext_1)->s_0+(_S8 + j_0)) - mx_0) * _S14;
        }
        else
        {
            local_1 = 0.0;
        }
        *_S16 = half(local_1);
        j_0 = j_0 + 256U;
    }
    return;
}


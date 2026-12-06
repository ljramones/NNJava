#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
uint dg_linear_group_0(uint3 group_0, uint gridX_0)
{
    return group_0.y * gridX_0 + group_0.x;
}

float dg_negative_infinity_0()
{
    return (as_type<float>((4286578688U)));
}

bool dg_is_nan_0(float x_0)
{
    uint _S1 = (as_type<uint>((x_0)));
    bool _S2;
    if((_S1 & 2139095040U) == 2139095040U)
    {
        _S2 = (_S1 & 8388607U) != 0U;
    }
    else
    {
        _S2 = false;
    }
    return _S2;
}

float dg_max_0(float a_0, float b_0)
{
    if(dg_is_nan_0(a_0))
    {
        return a_0;
    }
    if(dg_is_nan_0(b_0))
    {
        return b_0;
    }
    bool _S3;
    if(a_0 == 0.0)
    {
        _S3 = b_0 == 0.0;
    }
    else
    {
        _S3 = false;
    }
    if(_S3)
    {
        return (as_type<float>(((as_type<uint>((a_0))) & (as_type<uint>((b_0))))));
    }
    float _S4;
    if(a_0 > b_0)
    {
        _S4 = a_0;
    }
    else
    {
        _S4 = b_0;
    }
    return _S4;
}

float dg_op_max_0(float a_1, float b_1)
{
    return dg_max_0(a_1, b_1);
}

constant uint fc_REPRODUCIBLE_MATH_0 [[function_constant(2)]];
constant uint REPRODUCIBLE_MATH_0 = is_function_constant_defined(fc_REPRODUCIBLE_MATH_0) ? fc_REPRODUCIBLE_MATH_0 : 0U;
float jmax_0(float a_2, float b_2)
{
    if(a_2 != a_2)
    {
        return a_2;
    }
    bool _S5;
    if(a_2 == 0.0)
    {
        _S5 = b_2 == 0.0;
    }
    else
    {
        _S5 = false;
    }
    if(_S5)
    {
        _S5 = (as_type<uint>((a_2))) == 2147483648U;
    }
    else
    {
        _S5 = false;
    }
    if(_S5)
    {
        return b_2;
    }
    float _S6;
    if(a_2 >= b_2)
    {
        _S6 = a_2;
    }
    else
    {
        _S6 = b_2;
    }
    return _S6;
}

float jmin_0(float a_3, float b_3)
{
    if(a_3 != a_3)
    {
        return a_3;
    }
    bool _S7;
    if(a_3 == 0.0)
    {
        _S7 = b_3 == 0.0;
    }
    else
    {
        _S7 = false;
    }
    if(_S7)
    {
        _S7 = (as_type<uint>((b_3))) == 2147483648U;
    }
    else
    {
        _S7 = false;
    }
    if(_S7)
    {
        return b_3;
    }
    float _S8;
    if(a_3 <= b_3)
    {
        _S8 = a_3;
    }
    else
    {
        _S8 = b_3;
    }
    return _S8;
}

float reproducibleExp_0(float x_1)
{
    float c_0 = jmin_0(jmax_0(x_1, -104.0), 89.0);
    float kf_0 = c_0 * 1.4426950216293335 + 1.2582912e+07 - 1.2582912e+07;
    float r_0 = fma(kf_0, 0.00021219444170129, fma(kf_0, -0.693359375, c_0));
    int k_0 = int(kf_0);
    int k1_0 = k_0 >> 1U;
    return (fma(fma(fma(fma(fma(fma(0.0001984127011383, r_0, 0.00138888892251998), r_0, 0.00833333376795053), r_0, 0.0416666679084301), r_0, 0.1666666716337204), r_0, 0.5), r_0 * r_0, r_0) + 1.0) * (as_type<float>((uint((k1_0 + int(127)) << 23U)))) * (as_type<float>((uint((k_0 - k1_0 + int(127)) << 23U))));
}

float attentionExp_0(float x_2)
{
    float _S9;
    if(REPRODUCIBLE_MATH_0 != 0U)
    {
        _S9 = reproducibleExp_0(x_2);
    }
    else
    {
        _S9 = exp(x_2);
    }
    return _S9;
}

float dg_op_add_0(float a_4, float b_4)
{
    return a_4 + b_4;
}

float logReduced_0(float f_0, int e_0)
{
    float s_0 = f_0 / (2.0 + f_0);
    float z_0 = s_0 * s_0;
    float ef_0 = float(e_0);
    return fma(ef_0, 0.693359375, fma(ef_0, -0.00021219444170129, 2.0 * fma(s_0, z_0 * fma(fma(fma(0.1111111119389534, z_0, 0.1428571492433548), z_0, 0.20000000298023224), z_0, 0.3333333432674408), s_0)));
}

float reproducibleLog_0(float x_3)
{
    bool _S10;
    if(!(x_3 > 0.0))
    {
        _S10 = true;
    }
    else
    {
        _S10 = x_3 == (as_type<float>((2139095040U)));
    }
    float m_0;
    if(_S10)
    {
        if(x_3 == 0.0)
        {
            m_0 = (as_type<float>((4286578688U)));
        }
        else
        {
            if(x_3 == (as_type<float>((2139095040U))))
            {
                m_0 = x_3;
            }
            else
            {
                m_0 = (as_type<float>((2143289344U)));
            }
        }
        return m_0;
    }
    int sub_0;
    if(x_3 < (as_type<float>((8388608U))))
    {
        float _S11 = x_3 * 8.388608e+06;
        sub_0 = int(23);
        m_0 = _S11;
    }
    else
    {
        sub_0 = int(0);
        m_0 = x_3;
    }
    int bits_0 = (as_type<int>((m_0)));
    int e_1 = (bits_0 >> 23U) - int(127) - sub_0;
    float m_1 = (as_type<float>((uint((bits_0 & int(8388607)) | int(1065353216)))));
    int e_2;
    if(m_1 > 1.41421353816986084)
    {
        int e_3 = e_1 + int(1);
        m_0 = m_1 * 0.5;
        e_2 = e_3;
    }
    else
    {
        m_0 = m_1;
        e_2 = e_1;
    }
    return logReduced_0(m_0 - 1.0, e_2);
}

float attentionLog_0(float x_4)
{
    float _S12;
    if(REPRODUCIBLE_MATH_0 != 0U)
    {
        _S12 = reproducibleLog_0(x_4);
    }
    else
    {
        _S12 = log(x_4);
    }
    return _S12;
}

uint attnAccBase_0(uint splits_0, uint rows_0)
{
    return 2U * splits_0 * rows_0;
}

uint qF32ToF16_0(float f_1)
{
    uint x_5 = (as_type<uint>((f_1)));
    uint sign_0 = (x_5 >> 16U) & 32768U;
    uint e_4 = (x_5 >> 23U) & 255U;
    uint mant_0 = x_5 & 8388607U;
    uint h_0;
    if(e_4 == 255U)
    {
        uint _S13 = sign_0 | 31744U;
        if(mant_0 != 0U)
        {
            h_0 = 512U | (mant_0 >> 13U);
        }
        else
        {
            h_0 = 0U;
        }
        return _S13 | h_0;
    }
    int exp_0 = int(e_4) - int(112);
    if(exp_0 >= int(31))
    {
        return sign_0 | 31744U;
    }
    bool _S14;
    if(exp_0 <= int(0))
    {
        if(exp_0 < int(-10))
        {
            return sign_0;
        }
        uint mant_1 = mant_0 | 8388608U;
        uint shift_0 = uint(int(14) - exp_0);
        uint h_1 = mant_1 >> shift_0;
        uint rem_0 = mant_1 & ((1U << shift_0) - 1U);
        uint halfway_0 = 1U << (shift_0 - 1U);
        if(rem_0 > halfway_0)
        {
            _S14 = true;
        }
        else
        {
            if(rem_0 == halfway_0)
            {
                _S14 = (h_1 & 1U) != 0U;
            }
            else
            {
                _S14 = false;
            }
        }
        if(_S14)
        {
            h_0 = h_1 + 1U;
        }
        else
        {
            h_0 = h_1;
        }
        return sign_0 | h_0;
    }
    uint h_2 = (uint(exp_0) << 10U) | (mant_0 >> 13U);
    uint rem_1 = mant_0 & 8191U;
    if(rem_1 > 4096U)
    {
        _S14 = true;
    }
    else
    {
        if(rem_1 == 4096U)
        {
            _S14 = (h_2 & 1U) != 0U;
        }
        else
        {
            _S14 = false;
        }
    }
    if(_S14)
    {
        h_0 = h_2 + 1U;
    }
    else
    {
        h_0 = h_2;
    }
    return sign_0 | h_0;
}

uint attnPack_0(float lo_0, float hi_0)
{
    return (qF32ToF16_0(lo_0)) | ((qF32ToF16_0(hi_0)) << 16U);
}

struct AttnParams_0
{
    uint heads_0;
    uint kvHeads_0;
    uint queries_0;
    uint keys_0;
    uint headDim_0;
    uint cacheKeys_0;
    float scale_0;
    uint causal_0;
    uint splits_1;
    uint splitKeys_0;
    uint rowBlocks_0;
    uint pageSize_0;
    uint batch_0;
    uint writeLse_0;
    uint lengthGroup_0;
};

struct KernelContext_0
{
    AttnParams_0 constant* p_0;
    float device* partials_0;
    float device* lse_0;
    uint device* o_0;
    array<float, int(128)> threadgroup* red_0;
    float threadgroup* rowM_0;
    array<float, int(1024)> threadgroup* ws_0;
    float threadgroup* rowL_0;
};

[[kernel]] void attn_combine(uint3 group_1 [[threadgroup_position_in_grid]], uint3 local_0 [[thread_position_in_threadgroup]], AttnParams_0 constant* p_1 [[buffer(3)]], float device* partials_1 [[buffer(0)]], float device* lse_1 [[buffer(2)]], uint device* o_1 [[buffer(1)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_0 = p_1;
    (&kernelContext_0)->partials_0 = partials_1;
    (&kernelContext_0)->lse_0 = lse_1;
    (&kernelContext_0)->o_0 = o_1;
    threadgroup array<float, int(128)> red_1;
    (&kernelContext_0)->red_0 = &red_1;
    threadgroup float rowM_1;
    (&kernelContext_0)->rowM_0 = &rowM_1;
    threadgroup array<float, int(1024)> ws_1;
    (&kernelContext_0)->ws_0 = &ws_1;
    threadgroup float rowL_1;
    (&kernelContext_0)->rowL_0 = &rowL_1;
    uint t_0 = local_0.x;
    uint rows_1 = max(p_1->batch_0, 1U) * p_1->heads_0 * p_1->queries_0;
    uint _S15 = p_1->headDim_0 / 2U;
    uint row_0 = dg_linear_group_0(group_1, p_1->rowBlocks_0);
    if(row_0 >= rows_1)
    {
        return;
    }
    float _S16 = dg_negative_infinity_0();
    uint s_1 = t_0;
    float acc_0 = _S16;
    for(;;)
    {
        if(s_1 < ((&kernelContext_0)->p_0->splits_1))
        {
        }
        else
        {
            break;
        }
        float _S17 = max(acc_0, *((&kernelContext_0)->partials_0+2U * (s_1 * rows_1 + row_0)));
        s_1 = s_1 + 128U;
        acc_0 = _S17;
    }
    (*(&kernelContext_0)->red_0)[t_0] = acc_0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool _S18 = t_0 < 64U;
    if(_S18)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 64U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool _S19 = t_0 < 32U;
    if(_S19)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 32U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool _S20 = t_0 < 16U;
    if(_S20)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 16U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool _S21 = t_0 < 8U;
    if(_S21)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 8U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool _S22 = t_0 < 4U;
    if(_S22)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 4U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool _S23 = t_0 < 2U;
    if(_S23)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 2U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool _S24 = t_0 < 1U;
    if(_S24)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 1U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool _S25 = t_0 == 0U;
    if(_S25)
    {
        *(&kernelContext_0)->rowM_0 = (*(&kernelContext_0)->red_0)[int(0)];
    }
    float w_0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx_0 = *(&kernelContext_0)->rowM_0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_1 = t_0;
    acc_0 = 0.0;
    for(;;)
    {
        if(s_1 < ((&kernelContext_0)->p_0->splits_1))
        {
        }
        else
        {
            break;
        }
        uint _S26 = 2U * (s_1 * rows_1 + row_0);
        float device* _S27 = (&kernelContext_0)->partials_0+_S26;
        float ms_0 = *_S27;
        if((*_S27) == _S16)
        {
            w_0 = 0.0;
        }
        else
        {
            w_0 = attentionExp_0(ms_0 - mx_0);
        }
        (*(&kernelContext_0)->ws_0)[s_1] = w_0;
        float _S28 = fma(*((&kernelContext_0)->partials_0+(_S26 + 1U)), w_0, acc_0);
        s_1 = s_1 + 128U;
        acc_0 = _S28;
    }
    (*(&kernelContext_0)->red_0)[t_0] = acc_0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(_S18)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 64U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(_S19)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 32U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(_S20)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 16U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(_S21)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 8U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(_S22)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 4U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(_S23)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 2U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(_S24)
    {
        (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 1U]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(_S25)
    {
        *(&kernelContext_0)->rowL_0 = (*(&kernelContext_0)->red_0)[int(0)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float l_0 = *(&kernelContext_0)->rowL_0;
    bool _S29;
    if(((&kernelContext_0)->p_0->writeLse_0) != 0U)
    {
        _S29 = _S25;
    }
    else
    {
        _S29 = false;
    }
    if(_S29)
    {
        float device* _S30 = (&kernelContext_0)->lse_0+row_0;
        if(l_0 == 0.0)
        {
            acc_0 = _S16;
        }
        else
        {
            acc_0 = mx_0 + attentionLog_0(l_0);
        }
        *_S30 = acc_0;
    }
    uint _S31 = attnAccBase_0((&kernelContext_0)->p_0->splits_1, rows_1);
    uint pair_0 = t_0;
    for(;;)
    {
        if(pair_0 < _S15)
        {
        }
        else
        {
            break;
        }
        float hi_1;
        float lo_1;
        uint s0_0 = 0U;
        w_0 = 0.0;
        float hi_2 = 0.0;
        for(;;)
        {
            if(s0_0 < ((&kernelContext_0)->p_0->splits_1))
            {
            }
            else
            {
                break;
            }
            thread array<float2, int(8)> a_5;
            uint _S32 = 2U * pair_0;
            uint at_0 = _S31 + (s0_0 * rows_1 + row_0) * p_1->headDim_0 + _S32;
            float2 _S33;
            if(s0_0 < ((&kernelContext_0)->p_0->splits_1))
            {
                _S33 = float2(*((&kernelContext_0)->partials_0+at_0), *((&kernelContext_0)->partials_0+(at_0 + 1U)));
            }
            else
            {
                _S33 = float2(0.0, 0.0);
            }
            a_5[0U] = _S33;
            uint s_2 = s0_0 + 1U;
            uint at_1 = _S31 + (s_2 * rows_1 + row_0) * p_1->headDim_0 + _S32;
            float2 _S34;
            if(s_2 < ((&kernelContext_0)->p_0->splits_1))
            {
                _S34 = float2(*((&kernelContext_0)->partials_0+at_1), *((&kernelContext_0)->partials_0+(at_1 + 1U)));
            }
            else
            {
                _S34 = float2(0.0, 0.0);
            }
            a_5[1U] = _S34;
            uint s_3 = s0_0 + 2U;
            uint at_2 = _S31 + (s_3 * rows_1 + row_0) * p_1->headDim_0 + _S32;
            float2 _S35;
            if(s_3 < ((&kernelContext_0)->p_0->splits_1))
            {
                _S35 = float2(*((&kernelContext_0)->partials_0+at_2), *((&kernelContext_0)->partials_0+(at_2 + 1U)));
            }
            else
            {
                _S35 = float2(0.0, 0.0);
            }
            a_5[2U] = _S35;
            uint s_4 = s0_0 + 3U;
            uint at_3 = _S31 + (s_4 * rows_1 + row_0) * p_1->headDim_0 + _S32;
            float2 _S36;
            if(s_4 < ((&kernelContext_0)->p_0->splits_1))
            {
                _S36 = float2(*((&kernelContext_0)->partials_0+at_3), *((&kernelContext_0)->partials_0+(at_3 + 1U)));
            }
            else
            {
                _S36 = float2(0.0, 0.0);
            }
            a_5[3U] = _S36;
            uint s_5 = s0_0 + 4U;
            uint at_4 = _S31 + (s_5 * rows_1 + row_0) * p_1->headDim_0 + _S32;
            float2 _S37;
            if(s_5 < ((&kernelContext_0)->p_0->splits_1))
            {
                _S37 = float2(*((&kernelContext_0)->partials_0+at_4), *((&kernelContext_0)->partials_0+(at_4 + 1U)));
            }
            else
            {
                _S37 = float2(0.0, 0.0);
            }
            a_5[4U] = _S37;
            uint s_6 = s0_0 + 5U;
            uint at_5 = _S31 + (s_6 * rows_1 + row_0) * p_1->headDim_0 + _S32;
            float2 _S38;
            if(s_6 < ((&kernelContext_0)->p_0->splits_1))
            {
                _S38 = float2(*((&kernelContext_0)->partials_0+at_5), *((&kernelContext_0)->partials_0+(at_5 + 1U)));
            }
            else
            {
                _S38 = float2(0.0, 0.0);
            }
            a_5[5U] = _S38;
            uint s_7 = s0_0 + 6U;
            uint at_6 = _S31 + (s_7 * rows_1 + row_0) * p_1->headDim_0 + _S32;
            float2 _S39;
            if(s_7 < ((&kernelContext_0)->p_0->splits_1))
            {
                _S39 = float2(*((&kernelContext_0)->partials_0+at_6), *((&kernelContext_0)->partials_0+(at_6 + 1U)));
            }
            else
            {
                _S39 = float2(0.0, 0.0);
            }
            a_5[6U] = _S39;
            uint s_8 = s0_0 + 7U;
            uint at_7 = _S31 + (s_8 * rows_1 + row_0) * p_1->headDim_0 + _S32;
            float2 _S40;
            if(s_8 < ((&kernelContext_0)->p_0->splits_1))
            {
                _S40 = float2(*((&kernelContext_0)->partials_0+at_7), *((&kernelContext_0)->partials_0+(at_7 + 1U)));
            }
            else
            {
                _S40 = float2(0.0, 0.0);
            }
            a_5[7U] = _S40;
            if(s0_0 < ((&kernelContext_0)->p_0->splits_1))
            {
                float _S41 = fma(a_5[0U].y, (*(&kernelContext_0)->ws_0)[s0_0], hi_2);
                lo_1 = fma(a_5[0U].x, (*(&kernelContext_0)->ws_0)[s0_0], w_0);
                hi_1 = _S41;
            }
            else
            {
                lo_1 = w_0;
                hi_1 = hi_2;
            }
            float lo_2;
            float hi_3;
            if(s_2 < ((&kernelContext_0)->p_0->splits_1))
            {
                float _S42 = fma(a_5[1U].y, (*(&kernelContext_0)->ws_0)[s_2], hi_1);
                lo_2 = fma(a_5[1U].x, (*(&kernelContext_0)->ws_0)[s_2], lo_1);
                hi_3 = _S42;
            }
            else
            {
                lo_2 = lo_1;
                hi_3 = hi_1;
            }
            float lo_3;
            float hi_4;
            if(s_3 < ((&kernelContext_0)->p_0->splits_1))
            {
                float _S43 = fma(a_5[2U].y, (*(&kernelContext_0)->ws_0)[s_3], hi_3);
                lo_3 = fma(a_5[2U].x, (*(&kernelContext_0)->ws_0)[s_3], lo_2);
                hi_4 = _S43;
            }
            else
            {
                lo_3 = lo_2;
                hi_4 = hi_3;
            }
            float lo_4;
            float hi_5;
            if(s_4 < ((&kernelContext_0)->p_0->splits_1))
            {
                float _S44 = fma(a_5[3U].y, (*(&kernelContext_0)->ws_0)[s_4], hi_4);
                lo_4 = fma(a_5[3U].x, (*(&kernelContext_0)->ws_0)[s_4], lo_3);
                hi_5 = _S44;
            }
            else
            {
                lo_4 = lo_3;
                hi_5 = hi_4;
            }
            float lo_5;
            float hi_6;
            if(s_5 < ((&kernelContext_0)->p_0->splits_1))
            {
                float _S45 = fma(a_5[4U].y, (*(&kernelContext_0)->ws_0)[s_5], hi_5);
                lo_5 = fma(a_5[4U].x, (*(&kernelContext_0)->ws_0)[s_5], lo_4);
                hi_6 = _S45;
            }
            else
            {
                lo_5 = lo_4;
                hi_6 = hi_5;
            }
            float lo_6;
            float hi_7;
            if(s_6 < ((&kernelContext_0)->p_0->splits_1))
            {
                float _S46 = fma(a_5[5U].y, (*(&kernelContext_0)->ws_0)[s_6], hi_6);
                lo_6 = fma(a_5[5U].x, (*(&kernelContext_0)->ws_0)[s_6], lo_5);
                hi_7 = _S46;
            }
            else
            {
                lo_6 = lo_5;
                hi_7 = hi_6;
            }
            float lo_7;
            float hi_8;
            if(s_7 < ((&kernelContext_0)->p_0->splits_1))
            {
                float _S47 = fma(a_5[6U].y, (*(&kernelContext_0)->ws_0)[s_7], hi_7);
                lo_7 = fma(a_5[6U].x, (*(&kernelContext_0)->ws_0)[s_7], lo_6);
                hi_8 = _S47;
            }
            else
            {
                lo_7 = lo_6;
                hi_8 = hi_7;
            }
            if(s_8 < ((&kernelContext_0)->p_0->splits_1))
            {
                float _S48 = fma(a_5[7U].y, (*(&kernelContext_0)->ws_0)[s_8], hi_8);
                w_0 = fma(a_5[7U].x, (*(&kernelContext_0)->ws_0)[s_8], lo_7);
                hi_2 = _S48;
            }
            else
            {
                w_0 = lo_7;
                hi_2 = hi_8;
            }
            s0_0 = s0_0 + 8U;
        }
        bool _S49 = l_0 == 0.0;
        if(_S49)
        {
            lo_1 = 0.0;
        }
        else
        {
            lo_1 = w_0 / l_0;
        }
        if(_S49)
        {
            hi_1 = 0.0;
        }
        else
        {
            hi_1 = hi_2 / l_0;
        }
        *((&kernelContext_0)->o_0+(row_0 * _S15 + pair_0)) = attnPack_0(lo_1, hi_1);
        pair_0 = pair_0 + 128U;
    }
    return;
}


#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
constant uint fc_USE_LENGTHS_0 [[function_constant(1)]];
constant uint USE_LENGTHS_0 = is_function_constant_defined(fc_USE_LENGTHS_0) ? fc_USE_LENGTHS_0 : 1U;
constant uint fc_ROW_TIER_0 [[function_constant(0)]];
constant uint ROW_TIER_0 = is_function_constant_defined(fc_ROW_TIER_0) ? fc_ROW_TIER_0 : 8U;
uint attnKeyEnd_0(uint device* lens_0, uint lengthGroup_0, uint firstHead_0, uint lastHead_0, uint end_0)
{
    if(lengthGroup_0 == 0U)
    {
        return end_0;
    }
    uint first_0 = firstHead_0 / lengthGroup_0;
    uint _S1 = lastHead_0 / lengthGroup_0;
    uint _S2 = first_0 + 1U;
    uint longest_0 = *(lens_0+first_0);
    uint i_0 = _S2;
    for(;;)
    {
        if(i_0 <= _S1)
        {
        }
        else
        {
            break;
        }
        uint _S3 = max(longest_0, *(lens_0+i_0));
        uint _S4 = i_0 + 1U;
        longest_0 = _S3;
        i_0 = _S4;
    }
    return min(end_0, longest_0);
}

float dg_negative_infinity_0()
{
    return (as_type<float>((4286578688U)));
}

float attnLo_0(uint w_0)
{
    return (as_type<half>((ushort)((w_0 & 65535U))));
}

float attnHi_0(uint w_1)
{
    return (as_type<half>((ushort)((w_1 >> 16U))));
}

bool dg_is_nan_0(float x_0)
{
    uint _S5 = (as_type<uint>((x_0)));
    bool _S6;
    if((_S5 & 2139095040U) == 2139095040U)
    {
        _S6 = (_S5 & 8388607U) != 0U;
    }
    else
    {
        _S6 = false;
    }
    return _S6;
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
    bool _S7;
    if(a_0 == 0.0)
    {
        _S7 = b_0 == 0.0;
    }
    else
    {
        _S7 = false;
    }
    if(_S7)
    {
        return (as_type<float>(((as_type<uint>((a_0))) & (as_type<uint>((b_0))))));
    }
    float _S8;
    if(a_0 > b_0)
    {
        _S8 = a_0;
    }
    else
    {
        _S8 = b_0;
    }
    return _S8;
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
    bool _S9;
    if(a_2 == 0.0)
    {
        _S9 = b_2 == 0.0;
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        _S9 = (as_type<uint>((a_2))) == 2147483648U;
    }
    else
    {
        _S9 = false;
    }
    if(_S9)
    {
        return b_2;
    }
    float _S10;
    if(a_2 >= b_2)
    {
        _S10 = a_2;
    }
    else
    {
        _S10 = b_2;
    }
    return _S10;
}

float jmin_0(float a_3, float b_3)
{
    if(a_3 != a_3)
    {
        return a_3;
    }
    bool _S11;
    if(a_3 == 0.0)
    {
        _S11 = b_3 == 0.0;
    }
    else
    {
        _S11 = false;
    }
    if(_S11)
    {
        _S11 = (as_type<uint>((b_3))) == 2147483648U;
    }
    else
    {
        _S11 = false;
    }
    if(_S11)
    {
        return b_3;
    }
    float _S12;
    if(a_3 <= b_3)
    {
        _S12 = a_3;
    }
    else
    {
        _S12 = b_3;
    }
    return _S12;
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
    float _S13;
    if(REPRODUCIBLE_MATH_0 != 0U)
    {
        _S13 = reproducibleExp_0(x_2);
    }
    else
    {
        _S13 = exp(x_2);
    }
    return _S13;
}

float dg_op_add_0(float a_4, float b_4)
{
    return a_4 + b_4;
}

uint attnAccBase_0(uint splits_0, uint rows_0)
{
    return 2U * splits_0 * rows_0;
}

uint qF32ToF16_0(float f_0)
{
    uint x_3 = (as_type<uint>((f_0)));
    uint sign_0 = (x_3 >> 16U) & 32768U;
    uint e_0 = (x_3 >> 23U) & 255U;
    uint mant_0 = x_3 & 8388607U;
    uint h_0;
    if(e_0 == 255U)
    {
        uint _S14 = sign_0 | 31744U;
        if(mant_0 != 0U)
        {
            h_0 = 512U | (mant_0 >> 13U);
        }
        else
        {
            h_0 = 0U;
        }
        return _S14 | h_0;
    }
    int exp_0 = int(e_0) - int(112);
    if(exp_0 >= int(31))
    {
        return sign_0 | 31744U;
    }
    bool _S15;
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
            _S15 = true;
        }
        else
        {
            if(rem_0 == halfway_0)
            {
                _S15 = (h_1 & 1U) != 0U;
            }
            else
            {
                _S15 = false;
            }
        }
        if(_S15)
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
        _S15 = true;
    }
    else
    {
        if(rem_1 == 4096U)
        {
            _S15 = (h_2 & 1U) != 0U;
        }
        else
        {
            _S15 = false;
        }
    }
    if(_S15)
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
    uint lengthGroup_1;
};

struct KernelContext_0
{
    AttnParams_0 constant* p_0;
    uint device* table_0;
    uint device* lens_1;
    uint device* q_0;
    uint device* k_1;
    uint device* v_0;
    float device* partials_0;
    uint device* o_0;
    array<float, int(8)> threadgroup* rowM_0;
    array<float, int(8)> threadgroup* rowL_0;
    array<uint, int(256)> threadgroup* qs_0;
    array<float, int(1024)> threadgroup* ss_0;
    array<float, int(128)> threadgroup* red_0;
    array<float, int(8)> threadgroup* rowA_0;
};

[[kernel]] void attn_decode_64(uint3 group_0 [[threadgroup_position_in_grid]], uint3 local_0 [[thread_position_in_threadgroup]], AttnParams_0 constant* p_1 [[buffer(7)]], uint device* table_1 [[buffer(5)]], uint device* lens_2 [[buffer(6)]], uint device* q_1 [[buffer(0)]], uint device* k_2 [[buffer(1)]], uint device* v_1 [[buffer(2)]], float device* partials_1 [[buffer(4)]], uint device* o_1 [[buffer(3)]])
{
    bool _S16;
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_0 = p_1;
    (&kernelContext_0)->table_0 = table_1;
    (&kernelContext_0)->lens_1 = lens_2;
    (&kernelContext_0)->q_0 = q_1;
    (&kernelContext_0)->k_1 = k_2;
    (&kernelContext_0)->v_0 = v_1;
    (&kernelContext_0)->partials_0 = partials_1;
    (&kernelContext_0)->o_0 = o_1;
    threadgroup array<float, int(8)> rowM_1;
    (&kernelContext_0)->rowM_0 = &rowM_1;
    threadgroup array<float, int(8)> rowL_1;
    (&kernelContext_0)->rowL_0 = &rowL_1;
    threadgroup array<uint, int(256)> qs_1;
    (&kernelContext_0)->qs_0 = &qs_1;
    threadgroup array<float, int(1024)> ss_1;
    (&kernelContext_0)->ss_0 = &ss_1;
    threadgroup array<float, int(128)> red_1;
    (&kernelContext_0)->red_0 = &red_1;
    threadgroup array<float, int(8)> rowA_1;
    (&kernelContext_0)->rowA_0 = &rowA_1;
    uint t_0 = local_0.x;
    uint kvHead_0 = group_0.y;
    uint split_0 = group_0.z;
    uint seq_0 = group_0.x;
    uint hpk_0 = p_1->heads_0 / p_1->kvHeads_0;
    uint _S17 = min(hpk_0 * (&kernelContext_0)->p_0->queries_0, ROW_TIER_0);
    uint keys_1;
    if(((&kernelContext_0)->p_0->batch_0) == 0U)
    {
        keys_1 = (&kernelContext_0)->p_0->keys_0;
    }
    else
    {
        keys_1 = *((&kernelContext_0)->table_0+2U * seq_0);
    }
    uint r_1;
    if(((&kernelContext_0)->p_0->batch_0) == 0U)
    {
        r_1 = 0U;
    }
    else
    {
        r_1 = 2U * (&kernelContext_0)->p_0->batch_0 + *((&kernelContext_0)->table_0+(2U * seq_0 + 1U));
    }
    uint _S18 = seq_0 * p_1->heads_0 * (&kernelContext_0)->p_0->queries_0;
    uint _S19 = max((&kernelContext_0)->p_0->batch_0, 1U) * p_1->heads_0 * (&kernelContext_0)->p_0->queries_0;
    uint _S20 = (&kernelContext_0)->p_0->headDim_0 / 2U;
    uint _S21 = keys_1 - (&kernelContext_0)->p_0->queries_0;
    uint kStart_0 = split_0 * (&kernelContext_0)->p_0->splitKeys_0;
    uint _S22 = min(keys_1, kStart_0 + (&kernelContext_0)->p_0->splitKeys_0);
    uint _S23 = kvHead_0 * hpk_0;
    uint firstHead_1 = seq_0 * p_1->heads_0 + _S23;
    bool _S24 = USE_LENGTHS_0 != 0U;
    uint kEnd_0;
    if(_S24)
    {
        uint _S25 = attnKeyEnd_0((&kernelContext_0)->lens_1, (&kernelContext_0)->p_0->lengthGroup_1, firstHead_1, firstHead_1 + hpk_0 - 1U, _S22);
        kEnd_0 = _S25;
    }
    else
    {
        kEnd_0 = _S22;
    }
    uint _S26;
    if(kEnd_0 > kStart_0)
    {
        _S26 = kEnd_0 - kStart_0;
    }
    else
    {
        _S26 = 0U;
    }
    uint _S27 = 1024U / max(_S17, 1U);
    uint _S28 = max(128U, _S27 / 128U * 128U);
    thread array<uint, int(8)> limit_0;
    uint e_1;
    bool visible_0;
    if(_S24)
    {
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S29 = 0U % (&kernelContext_0)->p_0->queries_0;
            e_1 = _S29 + _S21 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[0U] = e_1;
        if(0U < _S17)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S30 = limit_0[0U];
            uint _S31 = firstHead_1 / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[0U] = min(_S30, *((&kernelContext_0)->lens_1+_S31));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S32 = 1U % (&kernelContext_0)->p_0->queries_0;
            e_1 = _S32 + _S21 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[1U] = e_1;
        if(1U < _S17)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S33 = limit_0[1U];
            uint _S34 = 1U / (&kernelContext_0)->p_0->queries_0;
            uint _S35 = (firstHead_1 + _S34) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[1U] = min(_S33, *((&kernelContext_0)->lens_1+_S35));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S36 = 2U % (&kernelContext_0)->p_0->queries_0;
            e_1 = _S36 + _S21 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[2U] = e_1;
        if(2U < _S17)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S37 = limit_0[2U];
            uint _S38 = 2U / (&kernelContext_0)->p_0->queries_0;
            uint _S39 = (firstHead_1 + _S38) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[2U] = min(_S37, *((&kernelContext_0)->lens_1+_S39));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S40 = 3U % (&kernelContext_0)->p_0->queries_0;
            e_1 = _S40 + _S21 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[3U] = e_1;
        if(3U < _S17)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S41 = limit_0[3U];
            uint _S42 = 3U / (&kernelContext_0)->p_0->queries_0;
            uint _S43 = (firstHead_1 + _S42) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[3U] = min(_S41, *((&kernelContext_0)->lens_1+_S43));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S44 = 4U % (&kernelContext_0)->p_0->queries_0;
            e_1 = _S44 + _S21 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[4U] = e_1;
        if(4U < _S17)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S45 = limit_0[4U];
            uint _S46 = 4U / (&kernelContext_0)->p_0->queries_0;
            uint _S47 = (firstHead_1 + _S46) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[4U] = min(_S45, *((&kernelContext_0)->lens_1+_S47));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S48 = 5U % (&kernelContext_0)->p_0->queries_0;
            e_1 = _S48 + _S21 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[5U] = e_1;
        if(5U < _S17)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S49 = limit_0[5U];
            uint _S50 = 5U / (&kernelContext_0)->p_0->queries_0;
            uint _S51 = (firstHead_1 + _S50) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[5U] = min(_S49, *((&kernelContext_0)->lens_1+_S51));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S52 = 6U % (&kernelContext_0)->p_0->queries_0;
            e_1 = _S52 + _S21 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[6U] = e_1;
        if(6U < _S17)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S53 = limit_0[6U];
            uint _S54 = 6U / (&kernelContext_0)->p_0->queries_0;
            uint _S55 = (firstHead_1 + _S54) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[6U] = min(_S53, *((&kernelContext_0)->lens_1+_S55));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S56 = 7U % (&kernelContext_0)->p_0->queries_0;
            keys_1 = _S56 + _S21 + 1U;
        }
        limit_0[7U] = keys_1;
        if(7U < _S17)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S57 = limit_0[7U];
            uint _S58 = 7U / (&kernelContext_0)->p_0->queries_0;
            uint _S59 = (firstHead_1 + _S58) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[7U] = min(_S57, *((&kernelContext_0)->lens_1+_S59));
        }
    }
    bool _S60 = t_0 < 8U;
    if(_S60)
    {
        (*(&kernelContext_0)->rowM_0)[t_0] = dg_negative_infinity_0();
        (*(&kernelContext_0)->rowL_0)[t_0] = 0.0;
    }
    uint w_2;
    e_1 = t_0;
    for(;;)
    {
        if(e_1 < (ROW_TIER_0 * 32U))
        {
        }
        else
        {
            break;
        }
        uint r_2 = e_1 / 32U;
        uint pr_0 = e_1 % 32U;
        if(r_2 < _S17)
        {
            visible_0 = pr_0 < _S20;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S61 = r_2 / (&kernelContext_0)->p_0->queries_0;
            uint h_3 = _S23 + _S61;
            uint i_1 = r_2 % (&kernelContext_0)->p_0->queries_0;
            w_2 = *((&kernelContext_0)->q_0+((_S18 + h_3 * (&kernelContext_0)->p_0->queries_0 + i_1) * _S20 + pr_0));
        }
        else
        {
            w_2 = 0U;
        }
        (*(&kernelContext_0)->qs_0)[e_1] = w_2;
        e_1 = e_1 + 128U;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint _S62 = t_0 % 32U;
    uint _S63 = t_0 / 32U;
    thread array<float, int(8)> lo_1;
    thread array<float, int(8)> hi_1;
    float pj_0;
    float acc_0;
    float acc_1;
    lo_1[0U] = 0.0;
    hi_1[0U] = 0.0;
    lo_1[1U] = 0.0;
    hi_1[1U] = 0.0;
    lo_1[2U] = 0.0;
    hi_1[2U] = 0.0;
    lo_1[3U] = 0.0;
    hi_1[3U] = 0.0;
    lo_1[4U] = 0.0;
    hi_1[4U] = 0.0;
    lo_1[5U] = 0.0;
    hi_1[5U] = 0.0;
    lo_1[6U] = 0.0;
    hi_1[6U] = 0.0;
    lo_1[7U] = 0.0;
    hi_1[7U] = 0.0;
    w_2 = kStart_0;
    for(;;)
    {
        if(w_2 < kEnd_0)
        {
        }
        else
        {
            break;
        }
        int _S64;
        int _S65;
        int _S66;
        int _S67;
        int _S68;
        int _S69;
        int _S70;
        int _S71;
        int _S72;
        int _S73;
        int _S74;
        int _S75;
        int _S76;
        int _S77;
        int _S78;
        int _S79;
        uint kw_0;
        uint kw_1;
        uint kw_2;
        uint kw_3;
        uint kw_4;
        uint kw_5;
        uint kw_6;
        uint p0_0;
        uint _S80 = min(_S28, kEnd_0 - w_2);
        uint j_0 = t_0;
        for(;;)
        {
            if(j_0 < _S80)
            {
            }
            else
            {
                break;
            }
            uint key_0 = w_2 + j_0;
            if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
            {
                keys_1 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + key_0) * _S20;
            }
            else
            {
                uint _S81 = key_0 / (&kernelContext_0)->p_0->pageSize_0;
                uint _S82 = (*((&kernelContext_0)->table_0+(r_1 + _S81)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                uint _S83 = key_0 % (&kernelContext_0)->p_0->pageSize_0;
                keys_1 = (_S82 + _S83) * _S20;
            }
            thread array<float, int(8)> s_0;
            s_0[0U] = 0.0;
            s_0[1U] = 0.0;
            s_0[2U] = 0.0;
            s_0[3U] = 0.0;
            s_0[4U] = 0.0;
            s_0[5U] = 0.0;
            s_0[6U] = 0.0;
            s_0[7U] = 0.0;
            p0_0 = 0U;
            for(;;)
            {
                if(p0_0 < 32U)
                {
                }
                else
                {
                    break;
                }
                if(p0_0 < _S20)
                {
                    kw_6 = *((&kernelContext_0)->k_1+(keys_1 + p0_0));
                }
                else
                {
                    kw_6 = 0U;
                }
                float _S84 = attnLo_0(kw_6);
                float _S85 = attnHi_0(kw_6);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[p0_0]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[p0_0]), _S84, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + p0_0]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + p0_0]), _S84, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + p0_0]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + p0_0]), _S84, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + p0_0]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + p0_0]), _S84, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + p0_0]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + p0_0]), _S84, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + p0_0]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + p0_0]), _S84, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + p0_0]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + p0_0]), _S84, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + p0_0]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + p0_0]), _S84, s_0[7U]));
                }
                uint pr_1 = p0_0 + 1U;
                if(pr_1 < _S20)
                {
                    kw_5 = *((&kernelContext_0)->k_1+(keys_1 + pr_1));
                }
                else
                {
                    kw_5 = 0U;
                }
                float _S86 = attnLo_0(kw_5);
                float _S87 = attnHi_0(kw_5);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_1]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_1]), _S86, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_1]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_1]), _S86, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_1]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_1]), _S86, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_1]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_1]), _S86, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_1]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_1]), _S86, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_1]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_1]), _S86, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_1]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_1]), _S86, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_1]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_1]), _S86, s_0[7U]));
                }
                uint pr_2 = p0_0 + 2U;
                if(pr_2 < _S20)
                {
                    kw_4 = *((&kernelContext_0)->k_1+(keys_1 + pr_2));
                }
                else
                {
                    kw_4 = 0U;
                }
                float _S88 = attnLo_0(kw_4);
                float _S89 = attnHi_0(kw_4);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_2]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_2]), _S88, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_2]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_2]), _S88, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_2]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_2]), _S88, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_2]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_2]), _S88, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_2]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_2]), _S88, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_2]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_2]), _S88, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_2]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_2]), _S88, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_2]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_2]), _S88, s_0[7U]));
                }
                uint pr_3 = p0_0 + 3U;
                if(pr_3 < _S20)
                {
                    kw_3 = *((&kernelContext_0)->k_1+(keys_1 + pr_3));
                }
                else
                {
                    kw_3 = 0U;
                }
                float _S90 = attnLo_0(kw_3);
                float _S91 = attnHi_0(kw_3);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_3]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_3]), _S90, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_3]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_3]), _S90, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_3]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_3]), _S90, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_3]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_3]), _S90, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_3]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_3]), _S90, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_3]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_3]), _S90, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_3]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_3]), _S90, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_3]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_3]), _S90, s_0[7U]));
                }
                uint pr_4 = p0_0 + 4U;
                if(pr_4 < _S20)
                {
                    kw_2 = *((&kernelContext_0)->k_1+(keys_1 + pr_4));
                }
                else
                {
                    kw_2 = 0U;
                }
                float _S92 = attnLo_0(kw_2);
                float _S93 = attnHi_0(kw_2);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_4]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_4]), _S92, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_4]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_4]), _S92, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_4]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_4]), _S92, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_4]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_4]), _S92, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_4]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_4]), _S92, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_4]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_4]), _S92, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_4]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_4]), _S92, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_4]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_4]), _S92, s_0[7U]));
                }
                uint pr_5 = p0_0 + 5U;
                if(pr_5 < _S20)
                {
                    kw_1 = *((&kernelContext_0)->k_1+(keys_1 + pr_5));
                }
                else
                {
                    kw_1 = 0U;
                }
                float _S94 = attnLo_0(kw_1);
                float _S95 = attnHi_0(kw_1);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_5]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_5]), _S94, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_5]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_5]), _S94, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_5]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_5]), _S94, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_5]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_5]), _S94, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_5]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_5]), _S94, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_5]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_5]), _S94, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_5]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_5]), _S94, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_5]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_5]), _S94, s_0[7U]));
                }
                uint pr_6 = p0_0 + 6U;
                if(pr_6 < _S20)
                {
                    kw_0 = *((&kernelContext_0)->k_1+(keys_1 + pr_6));
                }
                else
                {
                    kw_0 = 0U;
                }
                float _S96 = attnLo_0(kw_0);
                float _S97 = attnHi_0(kw_0);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_6]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_6]), _S96, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_6]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_6]), _S96, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_6]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_6]), _S96, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_6]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_6]), _S96, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_6]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_6]), _S96, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_6]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_6]), _S96, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_6]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_6]), _S96, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_6]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_6]), _S96, s_0[7U]));
                }
                uint pr_7 = p0_0 + 7U;
                uint kw_7;
                if(pr_7 < _S20)
                {
                    kw_7 = *((&kernelContext_0)->k_1+(keys_1 + pr_7));
                }
                else
                {
                    kw_7 = 0U;
                }
                float _S98 = attnLo_0(kw_7);
                float _S99 = attnHi_0(kw_7);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_7]), _S99, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_7]), _S98, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_7]), _S99, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_7]), _S98, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_7]), _S99, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_7]), _S98, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_7]), _S99, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_7]), _S98, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_7]), _S99, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_7]), _S98, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_7]), _S99, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_7]), _S98, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_7]), _S99, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_7]), _S98, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_7]), _S99, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_7]), _S98, s_0[7U]));
                }
                p0_0 = p0_0 + 8U;
            }
            for(;;)
            {
                for(;;)
                {
                    for(;;)
                    {
                        if(0U >= _S17)
                        {
                            _S79 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_0 < limit_0[0U];
                        }
                        else
                        {
                            if(((&kernelContext_0)->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S100 = 0U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S100 + _S21);
                            }
                        }
                        if(visible_0)
                        {
                            acc_1 = s_0[0U] * (&kernelContext_0)->p_0->scale_0;
                        }
                        else
                        {
                            acc_1 = dg_negative_infinity_0();
                        }
                        (*(&kernelContext_0)->ss_0)[j_0] = acc_1;
                        _S79 = int(4);
                        break;
                    }
                    if(_S79 != int(4))
                    {
                        _S78 = _S79;
                        break;
                    }
                    _S78 = int(3);
                    break;
                }
                if(_S78 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(1U >= _S17)
                        {
                            _S77 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_0 < limit_0[1U];
                        }
                        else
                        {
                            if(((&kernelContext_0)->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S101 = 1U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S101 + _S21);
                            }
                        }
                        if(visible_0)
                        {
                            acc_1 = s_0[1U] * (&kernelContext_0)->p_0->scale_0;
                        }
                        else
                        {
                            acc_1 = dg_negative_infinity_0();
                        }
                        (*(&kernelContext_0)->ss_0)[_S28 + j_0] = acc_1;
                        _S77 = int(4);
                        break;
                    }
                    if(_S77 != int(4))
                    {
                        _S76 = _S77;
                        break;
                    }
                    _S76 = int(3);
                    break;
                }
                if(_S76 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(2U >= _S17)
                        {
                            _S75 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_0 < limit_0[2U];
                        }
                        else
                        {
                            if(((&kernelContext_0)->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S102 = 2U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S102 + _S21);
                            }
                        }
                        if(visible_0)
                        {
                            acc_1 = s_0[2U] * (&kernelContext_0)->p_0->scale_0;
                        }
                        else
                        {
                            acc_1 = dg_negative_infinity_0();
                        }
                        (*(&kernelContext_0)->ss_0)[2U * _S28 + j_0] = acc_1;
                        _S75 = int(4);
                        break;
                    }
                    if(_S75 != int(4))
                    {
                        _S74 = _S75;
                        break;
                    }
                    _S74 = int(3);
                    break;
                }
                if(_S74 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(3U >= _S17)
                        {
                            _S73 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_0 < limit_0[3U];
                        }
                        else
                        {
                            if(((&kernelContext_0)->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S103 = 3U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S103 + _S21);
                            }
                        }
                        if(visible_0)
                        {
                            acc_1 = s_0[3U] * (&kernelContext_0)->p_0->scale_0;
                        }
                        else
                        {
                            acc_1 = dg_negative_infinity_0();
                        }
                        (*(&kernelContext_0)->ss_0)[3U * _S28 + j_0] = acc_1;
                        _S73 = int(4);
                        break;
                    }
                    if(_S73 != int(4))
                    {
                        _S72 = _S73;
                        break;
                    }
                    _S72 = int(3);
                    break;
                }
                if(_S72 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(4U >= _S17)
                        {
                            _S71 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_0 < limit_0[4U];
                        }
                        else
                        {
                            if(((&kernelContext_0)->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S104 = 4U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S104 + _S21);
                            }
                        }
                        if(visible_0)
                        {
                            acc_1 = s_0[4U] * (&kernelContext_0)->p_0->scale_0;
                        }
                        else
                        {
                            acc_1 = dg_negative_infinity_0();
                        }
                        (*(&kernelContext_0)->ss_0)[4U * _S28 + j_0] = acc_1;
                        _S71 = int(4);
                        break;
                    }
                    if(_S71 != int(4))
                    {
                        _S70 = _S71;
                        break;
                    }
                    _S70 = int(3);
                    break;
                }
                if(_S70 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(5U >= _S17)
                        {
                            _S69 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_0 < limit_0[5U];
                        }
                        else
                        {
                            if(((&kernelContext_0)->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S105 = 5U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S105 + _S21);
                            }
                        }
                        if(visible_0)
                        {
                            acc_1 = s_0[5U] * (&kernelContext_0)->p_0->scale_0;
                        }
                        else
                        {
                            acc_1 = dg_negative_infinity_0();
                        }
                        (*(&kernelContext_0)->ss_0)[5U * _S28 + j_0] = acc_1;
                        _S69 = int(4);
                        break;
                    }
                    if(_S69 != int(4))
                    {
                        _S68 = _S69;
                        break;
                    }
                    _S68 = int(3);
                    break;
                }
                if(_S68 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(6U >= _S17)
                        {
                            _S67 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_0 < limit_0[6U];
                        }
                        else
                        {
                            if(((&kernelContext_0)->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S106 = 6U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S106 + _S21);
                            }
                        }
                        if(visible_0)
                        {
                            acc_1 = s_0[6U] * (&kernelContext_0)->p_0->scale_0;
                        }
                        else
                        {
                            acc_1 = dg_negative_infinity_0();
                        }
                        (*(&kernelContext_0)->ss_0)[6U * _S28 + j_0] = acc_1;
                        _S67 = int(4);
                        break;
                    }
                    if(_S67 != int(4))
                    {
                        _S66 = _S67;
                        break;
                    }
                    _S66 = int(3);
                    break;
                }
                if(_S66 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(7U >= _S17)
                        {
                            _S65 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_0 < limit_0[7U];
                        }
                        else
                        {
                            if(((&kernelContext_0)->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S107 = 7U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S107 + _S21);
                            }
                        }
                        if(visible_0)
                        {
                            acc_1 = s_0[7U] * (&kernelContext_0)->p_0->scale_0;
                        }
                        else
                        {
                            acc_1 = dg_negative_infinity_0();
                        }
                        (*(&kernelContext_0)->ss_0)[7U * _S28 + j_0] = acc_1;
                        _S65 = int(4);
                        break;
                    }
                    if(_S65 != int(4))
                    {
                        _S64 = _S65;
                        break;
                    }
                    _S64 = int(3);
                    break;
                }
                if(_S64 != int(3))
                {
                    break;
                }
                break;
            }
            j_0 = j_0 + 128U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p0_0 = 0U;
        for(;;)
        {
            if(p0_0 < _S17)
            {
            }
            else
            {
                break;
            }
            float _S108 = dg_negative_infinity_0();
            kw_6 = t_0;
            acc_1 = _S108;
            for(;;)
            {
                if(kw_6 < _S80)
                {
                }
                else
                {
                    break;
                }
                float _S109 = max(acc_1, (*(&kernelContext_0)->ss_0)[p0_0 * _S28 + kw_6]);
                kw_6 = kw_6 + 128U;
                acc_1 = _S109;
            }
            (*(&kernelContext_0)->red_0)[t_0] = acc_1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S110 = t_0 < 64U;
            if(_S110)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 64U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S111 = t_0 < 32U;
            if(_S111)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 32U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S112 = t_0 < 16U;
            if(_S112)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 16U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S60)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 8U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S113 = t_0 < 4U;
            if(_S113)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 4U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S114 = t_0 < 2U;
            if(_S114)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 2U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S115 = t_0 < 1U;
            if(_S115)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 1U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S116 = t_0 == 0U;
            if(_S116)
            {
                float mOld_0 = (*(&kernelContext_0)->rowM_0)[p0_0];
                float _S117 = max((*(&kernelContext_0)->rowM_0)[p0_0], (*(&kernelContext_0)->red_0)[int(0)]);
                if(((*(&kernelContext_0)->rowM_0)[p0_0]) == _S108)
                {
                    acc_0 = 0.0;
                }
                else
                {
                    acc_0 = attentionExp_0(mOld_0 - _S117);
                }
                (*(&kernelContext_0)->rowA_0)[p0_0] = acc_0;
                (*(&kernelContext_0)->rowM_0)[p0_0] = _S117;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float _S118 = (*(&kernelContext_0)->rowM_0)[p0_0];
            kw_5 = t_0;
            acc_0 = 0.0;
            for(;;)
            {
                if(kw_5 < _S80)
                {
                }
                else
                {
                    break;
                }
                float sv_0 = (*(&kernelContext_0)->ss_0)[p0_0 * _S28 + kw_5];
                if(((*(&kernelContext_0)->ss_0)[p0_0 * _S28 + kw_5]) == _S108)
                {
                    pj_0 = 0.0;
                }
                else
                {
                    pj_0 = attentionExp_0(sv_0 - _S118);
                }
                (*(&kernelContext_0)->ss_0)[p0_0 * _S28 + kw_5] = pj_0;
                float _S119 = acc_0 + pj_0;
                kw_5 = kw_5 + 128U;
                acc_0 = _S119;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            (*(&kernelContext_0)->red_0)[t_0] = acc_0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S110)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 64U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S111)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 32U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S112)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 16U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S60)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 8U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S113)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 4U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S114)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 2U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S115)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 1U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S116)
            {
                (*(&kernelContext_0)->rowL_0)[p0_0] = (*(&kernelContext_0)->rowL_0)[p0_0] * (*(&kernelContext_0)->rowA_0)[p0_0] + (*(&kernelContext_0)->red_0)[int(0)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            p0_0 = p0_0 + 1U;
        }
        if(0U < _S17)
        {
            float a_5 = (*(&kernelContext_0)->rowA_0)[0U];
            lo_1[0U] = lo_1[0U] * (*(&kernelContext_0)->rowA_0)[0U];
            hi_1[0U] = hi_1[0U] * a_5;
        }
        if(1U < _S17)
        {
            float a_6 = (*(&kernelContext_0)->rowA_0)[1U];
            lo_1[1U] = lo_1[1U] * (*(&kernelContext_0)->rowA_0)[1U];
            hi_1[1U] = hi_1[1U] * a_6;
        }
        if(2U < _S17)
        {
            float a_7 = (*(&kernelContext_0)->rowA_0)[2U];
            lo_1[2U] = lo_1[2U] * (*(&kernelContext_0)->rowA_0)[2U];
            hi_1[2U] = hi_1[2U] * a_7;
        }
        if(3U < _S17)
        {
            float a_8 = (*(&kernelContext_0)->rowA_0)[3U];
            lo_1[3U] = lo_1[3U] * (*(&kernelContext_0)->rowA_0)[3U];
            hi_1[3U] = hi_1[3U] * a_8;
        }
        if(4U < _S17)
        {
            float a_9 = (*(&kernelContext_0)->rowA_0)[4U];
            lo_1[4U] = lo_1[4U] * (*(&kernelContext_0)->rowA_0)[4U];
            hi_1[4U] = hi_1[4U] * a_9;
        }
        if(5U < _S17)
        {
            float a_10 = (*(&kernelContext_0)->rowA_0)[5U];
            lo_1[5U] = lo_1[5U] * (*(&kernelContext_0)->rowA_0)[5U];
            hi_1[5U] = hi_1[5U] * a_10;
        }
        if(6U < _S17)
        {
            float a_11 = (*(&kernelContext_0)->rowA_0)[6U];
            lo_1[6U] = lo_1[6U] * (*(&kernelContext_0)->rowA_0)[6U];
            hi_1[6U] = hi_1[6U] * a_11;
        }
        if(7U < _S17)
        {
            float a_12 = (*(&kernelContext_0)->rowA_0)[7U];
            lo_1[7U] = lo_1[7U] * (*(&kernelContext_0)->rowA_0)[7U];
            hi_1[7U] = hi_1[7U] * a_12;
        }
        if(_S62 < _S20)
        {
            kw_6 = _S63;
            for(;;)
            {
                bool _S120 = kw_6 < _S80;
                if(_S120)
                {
                }
                else
                {
                    break;
                }
                thread array<uint, int(8)> vw_0;
                if(_S120)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        keys_1 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + kw_6)) * _S20 + _S62;
                    }
                    else
                    {
                        uint _S121 = w_2 + kw_6;
                        uint _S122 = _S121 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S123 = (*((&kernelContext_0)->table_0+(r_1 + _S122)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S124 = _S121 % (&kernelContext_0)->p_0->pageSize_0;
                        keys_1 = (_S123 + _S124) * _S20 + _S62;
                    }
                    keys_1 = *((&kernelContext_0)->v_0+keys_1);
                }
                else
                {
                    keys_1 = 0U;
                }
                vw_0[0U] = keys_1;
                uint j_1 = kw_6 + 4U;
                if(j_1 < _S80)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        e_1 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_1)) * _S20 + _S62;
                    }
                    else
                    {
                        uint _S125 = w_2 + j_1;
                        uint _S126 = _S125 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S127 = (*((&kernelContext_0)->table_0+(r_1 + _S126)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S128 = _S125 % (&kernelContext_0)->p_0->pageSize_0;
                        e_1 = (_S127 + _S128) * _S20 + _S62;
                    }
                    e_1 = *((&kernelContext_0)->v_0+e_1);
                }
                else
                {
                    e_1 = 0U;
                }
                vw_0[1U] = e_1;
                uint j_2 = kw_6 + 8U;
                if(j_2 < _S80)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        kw_5 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_2)) * _S20 + _S62;
                    }
                    else
                    {
                        uint _S129 = w_2 + j_2;
                        uint _S130 = _S129 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S131 = (*((&kernelContext_0)->table_0+(r_1 + _S130)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S132 = _S129 % (&kernelContext_0)->p_0->pageSize_0;
                        kw_5 = (_S131 + _S132) * _S20 + _S62;
                    }
                    kw_5 = *((&kernelContext_0)->v_0+kw_5);
                }
                else
                {
                    kw_5 = 0U;
                }
                vw_0[2U] = kw_5;
                uint j_3 = kw_6 + 12U;
                if(j_3 < _S80)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        kw_4 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_3)) * _S20 + _S62;
                    }
                    else
                    {
                        uint _S133 = w_2 + j_3;
                        uint _S134 = _S133 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S135 = (*((&kernelContext_0)->table_0+(r_1 + _S134)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S136 = _S133 % (&kernelContext_0)->p_0->pageSize_0;
                        kw_4 = (_S135 + _S136) * _S20 + _S62;
                    }
                    kw_4 = *((&kernelContext_0)->v_0+kw_4);
                }
                else
                {
                    kw_4 = 0U;
                }
                vw_0[3U] = kw_4;
                uint j_4 = kw_6 + 16U;
                if(j_4 < _S80)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        kw_3 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_4)) * _S20 + _S62;
                    }
                    else
                    {
                        uint _S137 = w_2 + j_4;
                        uint _S138 = _S137 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S139 = (*((&kernelContext_0)->table_0+(r_1 + _S138)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S140 = _S137 % (&kernelContext_0)->p_0->pageSize_0;
                        kw_3 = (_S139 + _S140) * _S20 + _S62;
                    }
                    kw_3 = *((&kernelContext_0)->v_0+kw_3);
                }
                else
                {
                    kw_3 = 0U;
                }
                vw_0[4U] = kw_3;
                uint j_5 = kw_6 + 20U;
                if(j_5 < _S80)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        kw_2 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_5)) * _S20 + _S62;
                    }
                    else
                    {
                        uint _S141 = w_2 + j_5;
                        uint _S142 = _S141 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S143 = (*((&kernelContext_0)->table_0+(r_1 + _S142)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S144 = _S141 % (&kernelContext_0)->p_0->pageSize_0;
                        kw_2 = (_S143 + _S144) * _S20 + _S62;
                    }
                    kw_2 = *((&kernelContext_0)->v_0+kw_2);
                }
                else
                {
                    kw_2 = 0U;
                }
                vw_0[5U] = kw_2;
                uint j_6 = kw_6 + 24U;
                if(j_6 < _S80)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        kw_1 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_6)) * _S20 + _S62;
                    }
                    else
                    {
                        uint _S145 = w_2 + j_6;
                        uint _S146 = _S145 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S147 = (*((&kernelContext_0)->table_0+(r_1 + _S146)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S148 = _S145 % (&kernelContext_0)->p_0->pageSize_0;
                        kw_1 = (_S147 + _S148) * _S20 + _S62;
                    }
                    kw_1 = *((&kernelContext_0)->v_0+kw_1);
                }
                else
                {
                    kw_1 = 0U;
                }
                vw_0[6U] = kw_1;
                uint j_7 = kw_6 + 28U;
                if(j_7 < _S80)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        kw_0 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_7)) * _S20 + _S62;
                    }
                    else
                    {
                        uint _S149 = w_2 + j_7;
                        uint _S150 = _S149 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S151 = (*((&kernelContext_0)->table_0+(r_1 + _S150)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S152 = _S149 % (&kernelContext_0)->p_0->pageSize_0;
                        kw_0 = (_S151 + _S152) * _S20 + _S62;
                    }
                    kw_0 = *((&kernelContext_0)->v_0+kw_0);
                }
                else
                {
                    kw_0 = 0U;
                }
                vw_0[7U] = kw_0;
                for(;;)
                {
                    for(;;)
                    {
                        for(;;)
                        {
                            if(kw_6 >= _S80)
                            {
                                _S79 = int(2);
                                visible_0 = false;
                                break;
                            }
                            float _S153 = attnLo_0(vw_0[0U]);
                            float _S154 = attnHi_0(vw_0[0U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        bool _S155 = 0U >= _S17;
                                        _S16 = _S155;
                                        if(_S155)
                                        {
                                            _S79 = int(5);
                                            break;
                                        }
                                        float pj_1 = (*(&kernelContext_0)->ss_0)[kw_6];
                                        lo_1[0U] = fma((*(&kernelContext_0)->ss_0)[kw_6], _S153, lo_1[0U]);
                                        hi_1[0U] = fma(pj_1, _S154, hi_1[0U]);
                                        _S79 = int(7);
                                        break;
                                    }
                                    if(_S79 != int(7))
                                    {
                                        _S78 = _S79;
                                        break;
                                    }
                                    _S78 = int(6);
                                    break;
                                }
                                if(_S78 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S17)
                                        {
                                            _S77 = int(5);
                                            break;
                                        }
                                        float pj_2 = (*(&kernelContext_0)->ss_0)[_S28 + kw_6];
                                        lo_1[1U] = fma((*(&kernelContext_0)->ss_0)[_S28 + kw_6], _S153, lo_1[1U]);
                                        hi_1[1U] = fma(pj_2, _S154, hi_1[1U]);
                                        _S77 = int(7);
                                        break;
                                    }
                                    if(_S77 != int(7))
                                    {
                                        _S76 = _S77;
                                        break;
                                    }
                                    _S76 = int(6);
                                    break;
                                }
                                if(_S76 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S17)
                                        {
                                            _S75 = int(5);
                                            break;
                                        }
                                        float pj_3 = (*(&kernelContext_0)->ss_0)[2U * _S28 + kw_6];
                                        lo_1[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S28 + kw_6], _S153, lo_1[2U]);
                                        hi_1[2U] = fma(pj_3, _S154, hi_1[2U]);
                                        _S75 = int(7);
                                        break;
                                    }
                                    if(_S75 != int(7))
                                    {
                                        _S74 = _S75;
                                        break;
                                    }
                                    _S74 = int(6);
                                    break;
                                }
                                if(_S74 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S17)
                                        {
                                            _S73 = int(5);
                                            break;
                                        }
                                        float pj_4 = (*(&kernelContext_0)->ss_0)[3U * _S28 + kw_6];
                                        lo_1[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S28 + kw_6], _S153, lo_1[3U]);
                                        hi_1[3U] = fma(pj_4, _S154, hi_1[3U]);
                                        _S73 = int(7);
                                        break;
                                    }
                                    if(_S73 != int(7))
                                    {
                                        _S72 = _S73;
                                        break;
                                    }
                                    _S72 = int(6);
                                    break;
                                }
                                if(_S72 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S17)
                                        {
                                            _S71 = int(5);
                                            break;
                                        }
                                        float pj_5 = (*(&kernelContext_0)->ss_0)[4U * _S28 + kw_6];
                                        lo_1[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S28 + kw_6], _S153, lo_1[4U]);
                                        hi_1[4U] = fma(pj_5, _S154, hi_1[4U]);
                                        _S71 = int(7);
                                        break;
                                    }
                                    if(_S71 != int(7))
                                    {
                                        _S70 = _S71;
                                        break;
                                    }
                                    _S70 = int(6);
                                    break;
                                }
                                if(_S70 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S17)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_6 = (*(&kernelContext_0)->ss_0)[5U * _S28 + kw_6];
                                        lo_1[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S28 + kw_6], _S153, lo_1[5U]);
                                        hi_1[5U] = fma(pj_6, _S154, hi_1[5U]);
                                        _S69 = int(7);
                                        break;
                                    }
                                    if(_S69 != int(7))
                                    {
                                        _S68 = _S69;
                                        break;
                                    }
                                    _S68 = int(6);
                                    break;
                                }
                                if(_S68 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S17)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_7 = (*(&kernelContext_0)->ss_0)[6U * _S28 + kw_6];
                                        lo_1[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S28 + kw_6], _S153, lo_1[6U]);
                                        hi_1[6U] = fma(pj_7, _S154, hi_1[6U]);
                                        _S67 = int(7);
                                        break;
                                    }
                                    if(_S67 != int(7))
                                    {
                                        _S66 = _S67;
                                        break;
                                    }
                                    _S66 = int(6);
                                    break;
                                }
                                if(_S66 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S17)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_8 = (*(&kernelContext_0)->ss_0)[7U * _S28 + kw_6];
                                        lo_1[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S28 + kw_6], _S153, lo_1[7U]);
                                        hi_1[7U] = fma(pj_8, _S154, hi_1[7U]);
                                        _S65 = int(7);
                                        break;
                                    }
                                    if(_S65 != int(7))
                                    {
                                        _S64 = _S65;
                                        break;
                                    }
                                    _S64 = int(6);
                                    break;
                                }
                                if(_S64 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S79 = int(4);
                            visible_0 = _S16;
                            break;
                        }
                        if(_S79 != int(4))
                        {
                            _S78 = _S79;
                            break;
                        }
                        _S78 = int(3);
                        break;
                    }
                    if(_S78 != int(3))
                    {
                        break;
                    }
                    int _S156;
                    int _S157;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_1 >= _S80)
                            {
                                _S77 = int(2);
                                break;
                            }
                            float _S158 = attnLo_0(vw_0[1U]);
                            float _S159 = attnHi_0(vw_0[1U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S77 = int(5);
                                            break;
                                        }
                                        float pj_9 = (*(&kernelContext_0)->ss_0)[j_1];
                                        lo_1[0U] = fma((*(&kernelContext_0)->ss_0)[j_1], _S158, lo_1[0U]);
                                        hi_1[0U] = fma(pj_9, _S159, hi_1[0U]);
                                        _S77 = int(7);
                                        break;
                                    }
                                    if(_S77 != int(7))
                                    {
                                        _S76 = _S77;
                                        break;
                                    }
                                    _S76 = int(6);
                                    break;
                                }
                                if(_S76 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S17)
                                        {
                                            _S75 = int(5);
                                            break;
                                        }
                                        float pj_10 = (*(&kernelContext_0)->ss_0)[_S28 + j_1];
                                        lo_1[1U] = fma((*(&kernelContext_0)->ss_0)[_S28 + j_1], _S158, lo_1[1U]);
                                        hi_1[1U] = fma(pj_10, _S159, hi_1[1U]);
                                        _S75 = int(7);
                                        break;
                                    }
                                    if(_S75 != int(7))
                                    {
                                        _S74 = _S75;
                                        break;
                                    }
                                    _S74 = int(6);
                                    break;
                                }
                                if(_S74 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S17)
                                        {
                                            _S73 = int(5);
                                            break;
                                        }
                                        float pj_11 = (*(&kernelContext_0)->ss_0)[2U * _S28 + j_1];
                                        lo_1[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S28 + j_1], _S158, lo_1[2U]);
                                        hi_1[2U] = fma(pj_11, _S159, hi_1[2U]);
                                        _S73 = int(7);
                                        break;
                                    }
                                    if(_S73 != int(7))
                                    {
                                        _S72 = _S73;
                                        break;
                                    }
                                    _S72 = int(6);
                                    break;
                                }
                                if(_S72 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S17)
                                        {
                                            _S71 = int(5);
                                            break;
                                        }
                                        float pj_12 = (*(&kernelContext_0)->ss_0)[3U * _S28 + j_1];
                                        lo_1[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S28 + j_1], _S158, lo_1[3U]);
                                        hi_1[3U] = fma(pj_12, _S159, hi_1[3U]);
                                        _S71 = int(7);
                                        break;
                                    }
                                    if(_S71 != int(7))
                                    {
                                        _S70 = _S71;
                                        break;
                                    }
                                    _S70 = int(6);
                                    break;
                                }
                                if(_S70 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S17)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_13 = (*(&kernelContext_0)->ss_0)[4U * _S28 + j_1];
                                        lo_1[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S28 + j_1], _S158, lo_1[4U]);
                                        hi_1[4U] = fma(pj_13, _S159, hi_1[4U]);
                                        _S69 = int(7);
                                        break;
                                    }
                                    if(_S69 != int(7))
                                    {
                                        _S68 = _S69;
                                        break;
                                    }
                                    _S68 = int(6);
                                    break;
                                }
                                if(_S68 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S17)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_14 = (*(&kernelContext_0)->ss_0)[5U * _S28 + j_1];
                                        lo_1[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S28 + j_1], _S158, lo_1[5U]);
                                        hi_1[5U] = fma(pj_14, _S159, hi_1[5U]);
                                        _S67 = int(7);
                                        break;
                                    }
                                    if(_S67 != int(7))
                                    {
                                        _S66 = _S67;
                                        break;
                                    }
                                    _S66 = int(6);
                                    break;
                                }
                                if(_S66 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S17)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_15 = (*(&kernelContext_0)->ss_0)[6U * _S28 + j_1];
                                        lo_1[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S28 + j_1], _S158, lo_1[6U]);
                                        hi_1[6U] = fma(pj_15, _S159, hi_1[6U]);
                                        _S65 = int(7);
                                        break;
                                    }
                                    if(_S65 != int(7))
                                    {
                                        _S64 = _S65;
                                        break;
                                    }
                                    _S64 = int(6);
                                    break;
                                }
                                if(_S64 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S17)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_16 = (*(&kernelContext_0)->ss_0)[7U * _S28 + j_1];
                                        lo_1[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S28 + j_1], _S158, lo_1[7U]);
                                        hi_1[7U] = fma(pj_16, _S159, hi_1[7U]);
                                        _S157 = int(7);
                                        break;
                                    }
                                    if(_S157 != int(7))
                                    {
                                        _S156 = _S157;
                                        break;
                                    }
                                    _S156 = int(6);
                                    break;
                                }
                                if(_S156 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S77 = int(4);
                            break;
                        }
                        if(_S77 != int(4))
                        {
                            _S76 = _S77;
                            break;
                        }
                        _S76 = int(3);
                        break;
                    }
                    if(_S76 != int(3))
                    {
                        break;
                    }
                    int _S160;
                    int _S161;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_2 >= _S80)
                            {
                                _S75 = int(2);
                                break;
                            }
                            float _S162 = attnLo_0(vw_0[2U]);
                            float _S163 = attnHi_0(vw_0[2U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S75 = int(5);
                                            break;
                                        }
                                        float pj_17 = (*(&kernelContext_0)->ss_0)[j_2];
                                        lo_1[0U] = fma((*(&kernelContext_0)->ss_0)[j_2], _S162, lo_1[0U]);
                                        hi_1[0U] = fma(pj_17, _S163, hi_1[0U]);
                                        _S75 = int(7);
                                        break;
                                    }
                                    if(_S75 != int(7))
                                    {
                                        _S74 = _S75;
                                        break;
                                    }
                                    _S74 = int(6);
                                    break;
                                }
                                if(_S74 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S17)
                                        {
                                            _S73 = int(5);
                                            break;
                                        }
                                        float pj_18 = (*(&kernelContext_0)->ss_0)[_S28 + j_2];
                                        lo_1[1U] = fma((*(&kernelContext_0)->ss_0)[_S28 + j_2], _S162, lo_1[1U]);
                                        hi_1[1U] = fma(pj_18, _S163, hi_1[1U]);
                                        _S73 = int(7);
                                        break;
                                    }
                                    if(_S73 != int(7))
                                    {
                                        _S72 = _S73;
                                        break;
                                    }
                                    _S72 = int(6);
                                    break;
                                }
                                if(_S72 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S17)
                                        {
                                            _S71 = int(5);
                                            break;
                                        }
                                        float pj_19 = (*(&kernelContext_0)->ss_0)[2U * _S28 + j_2];
                                        lo_1[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S28 + j_2], _S162, lo_1[2U]);
                                        hi_1[2U] = fma(pj_19, _S163, hi_1[2U]);
                                        _S71 = int(7);
                                        break;
                                    }
                                    if(_S71 != int(7))
                                    {
                                        _S70 = _S71;
                                        break;
                                    }
                                    _S70 = int(6);
                                    break;
                                }
                                if(_S70 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S17)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_20 = (*(&kernelContext_0)->ss_0)[3U * _S28 + j_2];
                                        lo_1[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S28 + j_2], _S162, lo_1[3U]);
                                        hi_1[3U] = fma(pj_20, _S163, hi_1[3U]);
                                        _S69 = int(7);
                                        break;
                                    }
                                    if(_S69 != int(7))
                                    {
                                        _S68 = _S69;
                                        break;
                                    }
                                    _S68 = int(6);
                                    break;
                                }
                                if(_S68 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S17)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_21 = (*(&kernelContext_0)->ss_0)[4U * _S28 + j_2];
                                        lo_1[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S28 + j_2], _S162, lo_1[4U]);
                                        hi_1[4U] = fma(pj_21, _S163, hi_1[4U]);
                                        _S67 = int(7);
                                        break;
                                    }
                                    if(_S67 != int(7))
                                    {
                                        _S66 = _S67;
                                        break;
                                    }
                                    _S66 = int(6);
                                    break;
                                }
                                if(_S66 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S17)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_22 = (*(&kernelContext_0)->ss_0)[5U * _S28 + j_2];
                                        lo_1[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S28 + j_2], _S162, lo_1[5U]);
                                        hi_1[5U] = fma(pj_22, _S163, hi_1[5U]);
                                        _S65 = int(7);
                                        break;
                                    }
                                    if(_S65 != int(7))
                                    {
                                        _S64 = _S65;
                                        break;
                                    }
                                    _S64 = int(6);
                                    break;
                                }
                                if(_S64 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S17)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_23 = (*(&kernelContext_0)->ss_0)[6U * _S28 + j_2];
                                        lo_1[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S28 + j_2], _S162, lo_1[6U]);
                                        hi_1[6U] = fma(pj_23, _S163, hi_1[6U]);
                                        _S157 = int(7);
                                        break;
                                    }
                                    if(_S157 != int(7))
                                    {
                                        _S156 = _S157;
                                        break;
                                    }
                                    _S156 = int(6);
                                    break;
                                }
                                if(_S156 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S17)
                                        {
                                            _S161 = int(5);
                                            break;
                                        }
                                        float pj_24 = (*(&kernelContext_0)->ss_0)[7U * _S28 + j_2];
                                        lo_1[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S28 + j_2], _S162, lo_1[7U]);
                                        hi_1[7U] = fma(pj_24, _S163, hi_1[7U]);
                                        _S161 = int(7);
                                        break;
                                    }
                                    if(_S161 != int(7))
                                    {
                                        _S160 = _S161;
                                        break;
                                    }
                                    _S160 = int(6);
                                    break;
                                }
                                if(_S160 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S75 = int(4);
                            break;
                        }
                        if(_S75 != int(4))
                        {
                            _S74 = _S75;
                            break;
                        }
                        _S74 = int(3);
                        break;
                    }
                    if(_S74 != int(3))
                    {
                        break;
                    }
                    int _S164;
                    int _S165;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_3 >= _S80)
                            {
                                _S73 = int(2);
                                break;
                            }
                            float _S166 = attnLo_0(vw_0[3U]);
                            float _S167 = attnHi_0(vw_0[3U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S73 = int(5);
                                            break;
                                        }
                                        float pj_25 = (*(&kernelContext_0)->ss_0)[j_3];
                                        lo_1[0U] = fma((*(&kernelContext_0)->ss_0)[j_3], _S166, lo_1[0U]);
                                        hi_1[0U] = fma(pj_25, _S167, hi_1[0U]);
                                        _S73 = int(7);
                                        break;
                                    }
                                    if(_S73 != int(7))
                                    {
                                        _S72 = _S73;
                                        break;
                                    }
                                    _S72 = int(6);
                                    break;
                                }
                                if(_S72 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S17)
                                        {
                                            _S71 = int(5);
                                            break;
                                        }
                                        float pj_26 = (*(&kernelContext_0)->ss_0)[_S28 + j_3];
                                        lo_1[1U] = fma((*(&kernelContext_0)->ss_0)[_S28 + j_3], _S166, lo_1[1U]);
                                        hi_1[1U] = fma(pj_26, _S167, hi_1[1U]);
                                        _S71 = int(7);
                                        break;
                                    }
                                    if(_S71 != int(7))
                                    {
                                        _S70 = _S71;
                                        break;
                                    }
                                    _S70 = int(6);
                                    break;
                                }
                                if(_S70 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S17)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_27 = (*(&kernelContext_0)->ss_0)[2U * _S28 + j_3];
                                        lo_1[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S28 + j_3], _S166, lo_1[2U]);
                                        hi_1[2U] = fma(pj_27, _S167, hi_1[2U]);
                                        _S69 = int(7);
                                        break;
                                    }
                                    if(_S69 != int(7))
                                    {
                                        _S68 = _S69;
                                        break;
                                    }
                                    _S68 = int(6);
                                    break;
                                }
                                if(_S68 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S17)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_28 = (*(&kernelContext_0)->ss_0)[3U * _S28 + j_3];
                                        lo_1[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S28 + j_3], _S166, lo_1[3U]);
                                        hi_1[3U] = fma(pj_28, _S167, hi_1[3U]);
                                        _S67 = int(7);
                                        break;
                                    }
                                    if(_S67 != int(7))
                                    {
                                        _S66 = _S67;
                                        break;
                                    }
                                    _S66 = int(6);
                                    break;
                                }
                                if(_S66 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S17)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_29 = (*(&kernelContext_0)->ss_0)[4U * _S28 + j_3];
                                        lo_1[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S28 + j_3], _S166, lo_1[4U]);
                                        hi_1[4U] = fma(pj_29, _S167, hi_1[4U]);
                                        _S65 = int(7);
                                        break;
                                    }
                                    if(_S65 != int(7))
                                    {
                                        _S64 = _S65;
                                        break;
                                    }
                                    _S64 = int(6);
                                    break;
                                }
                                if(_S64 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S17)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_30 = (*(&kernelContext_0)->ss_0)[5U * _S28 + j_3];
                                        lo_1[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S28 + j_3], _S166, lo_1[5U]);
                                        hi_1[5U] = fma(pj_30, _S167, hi_1[5U]);
                                        _S157 = int(7);
                                        break;
                                    }
                                    if(_S157 != int(7))
                                    {
                                        _S156 = _S157;
                                        break;
                                    }
                                    _S156 = int(6);
                                    break;
                                }
                                if(_S156 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S17)
                                        {
                                            _S161 = int(5);
                                            break;
                                        }
                                        float pj_31 = (*(&kernelContext_0)->ss_0)[6U * _S28 + j_3];
                                        lo_1[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S28 + j_3], _S166, lo_1[6U]);
                                        hi_1[6U] = fma(pj_31, _S167, hi_1[6U]);
                                        _S161 = int(7);
                                        break;
                                    }
                                    if(_S161 != int(7))
                                    {
                                        _S160 = _S161;
                                        break;
                                    }
                                    _S160 = int(6);
                                    break;
                                }
                                if(_S160 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S17)
                                        {
                                            _S165 = int(5);
                                            break;
                                        }
                                        float pj_32 = (*(&kernelContext_0)->ss_0)[7U * _S28 + j_3];
                                        lo_1[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S28 + j_3], _S166, lo_1[7U]);
                                        hi_1[7U] = fma(pj_32, _S167, hi_1[7U]);
                                        _S165 = int(7);
                                        break;
                                    }
                                    if(_S165 != int(7))
                                    {
                                        _S164 = _S165;
                                        break;
                                    }
                                    _S164 = int(6);
                                    break;
                                }
                                if(_S164 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S73 = int(4);
                            break;
                        }
                        if(_S73 != int(4))
                        {
                            _S72 = _S73;
                            break;
                        }
                        _S72 = int(3);
                        break;
                    }
                    if(_S72 != int(3))
                    {
                        break;
                    }
                    int _S168;
                    int _S169;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_4 >= _S80)
                            {
                                _S71 = int(2);
                                break;
                            }
                            float _S170 = attnLo_0(vw_0[4U]);
                            float _S171 = attnHi_0(vw_0[4U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S71 = int(5);
                                            break;
                                        }
                                        float pj_33 = (*(&kernelContext_0)->ss_0)[j_4];
                                        lo_1[0U] = fma((*(&kernelContext_0)->ss_0)[j_4], _S170, lo_1[0U]);
                                        hi_1[0U] = fma(pj_33, _S171, hi_1[0U]);
                                        _S71 = int(7);
                                        break;
                                    }
                                    if(_S71 != int(7))
                                    {
                                        _S70 = _S71;
                                        break;
                                    }
                                    _S70 = int(6);
                                    break;
                                }
                                if(_S70 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S17)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_34 = (*(&kernelContext_0)->ss_0)[_S28 + j_4];
                                        lo_1[1U] = fma((*(&kernelContext_0)->ss_0)[_S28 + j_4], _S170, lo_1[1U]);
                                        hi_1[1U] = fma(pj_34, _S171, hi_1[1U]);
                                        _S69 = int(7);
                                        break;
                                    }
                                    if(_S69 != int(7))
                                    {
                                        _S68 = _S69;
                                        break;
                                    }
                                    _S68 = int(6);
                                    break;
                                }
                                if(_S68 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S17)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_35 = (*(&kernelContext_0)->ss_0)[2U * _S28 + j_4];
                                        lo_1[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S28 + j_4], _S170, lo_1[2U]);
                                        hi_1[2U] = fma(pj_35, _S171, hi_1[2U]);
                                        _S67 = int(7);
                                        break;
                                    }
                                    if(_S67 != int(7))
                                    {
                                        _S66 = _S67;
                                        break;
                                    }
                                    _S66 = int(6);
                                    break;
                                }
                                if(_S66 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S17)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_36 = (*(&kernelContext_0)->ss_0)[3U * _S28 + j_4];
                                        lo_1[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S28 + j_4], _S170, lo_1[3U]);
                                        hi_1[3U] = fma(pj_36, _S171, hi_1[3U]);
                                        _S65 = int(7);
                                        break;
                                    }
                                    if(_S65 != int(7))
                                    {
                                        _S64 = _S65;
                                        break;
                                    }
                                    _S64 = int(6);
                                    break;
                                }
                                if(_S64 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S17)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_37 = (*(&kernelContext_0)->ss_0)[4U * _S28 + j_4];
                                        lo_1[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S28 + j_4], _S170, lo_1[4U]);
                                        hi_1[4U] = fma(pj_37, _S171, hi_1[4U]);
                                        _S157 = int(7);
                                        break;
                                    }
                                    if(_S157 != int(7))
                                    {
                                        _S156 = _S157;
                                        break;
                                    }
                                    _S156 = int(6);
                                    break;
                                }
                                if(_S156 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S17)
                                        {
                                            _S161 = int(5);
                                            break;
                                        }
                                        float pj_38 = (*(&kernelContext_0)->ss_0)[5U * _S28 + j_4];
                                        lo_1[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S28 + j_4], _S170, lo_1[5U]);
                                        hi_1[5U] = fma(pj_38, _S171, hi_1[5U]);
                                        _S161 = int(7);
                                        break;
                                    }
                                    if(_S161 != int(7))
                                    {
                                        _S160 = _S161;
                                        break;
                                    }
                                    _S160 = int(6);
                                    break;
                                }
                                if(_S160 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S17)
                                        {
                                            _S165 = int(5);
                                            break;
                                        }
                                        float pj_39 = (*(&kernelContext_0)->ss_0)[6U * _S28 + j_4];
                                        lo_1[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S28 + j_4], _S170, lo_1[6U]);
                                        hi_1[6U] = fma(pj_39, _S171, hi_1[6U]);
                                        _S165 = int(7);
                                        break;
                                    }
                                    if(_S165 != int(7))
                                    {
                                        _S164 = _S165;
                                        break;
                                    }
                                    _S164 = int(6);
                                    break;
                                }
                                if(_S164 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S17)
                                        {
                                            _S169 = int(5);
                                            break;
                                        }
                                        float pj_40 = (*(&kernelContext_0)->ss_0)[7U * _S28 + j_4];
                                        lo_1[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S28 + j_4], _S170, lo_1[7U]);
                                        hi_1[7U] = fma(pj_40, _S171, hi_1[7U]);
                                        _S169 = int(7);
                                        break;
                                    }
                                    if(_S169 != int(7))
                                    {
                                        _S168 = _S169;
                                        break;
                                    }
                                    _S168 = int(6);
                                    break;
                                }
                                if(_S168 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S71 = int(4);
                            break;
                        }
                        if(_S71 != int(4))
                        {
                            _S70 = _S71;
                            break;
                        }
                        _S70 = int(3);
                        break;
                    }
                    if(_S70 != int(3))
                    {
                        break;
                    }
                    int _S172;
                    int _S173;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_5 >= _S80)
                            {
                                _S69 = int(2);
                                break;
                            }
                            float _S174 = attnLo_0(vw_0[5U]);
                            float _S175 = attnHi_0(vw_0[5U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_41 = (*(&kernelContext_0)->ss_0)[j_5];
                                        lo_1[0U] = fma((*(&kernelContext_0)->ss_0)[j_5], _S174, lo_1[0U]);
                                        hi_1[0U] = fma(pj_41, _S175, hi_1[0U]);
                                        _S69 = int(7);
                                        break;
                                    }
                                    if(_S69 != int(7))
                                    {
                                        _S68 = _S69;
                                        break;
                                    }
                                    _S68 = int(6);
                                    break;
                                }
                                if(_S68 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S17)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_42 = (*(&kernelContext_0)->ss_0)[_S28 + j_5];
                                        lo_1[1U] = fma((*(&kernelContext_0)->ss_0)[_S28 + j_5], _S174, lo_1[1U]);
                                        hi_1[1U] = fma(pj_42, _S175, hi_1[1U]);
                                        _S67 = int(7);
                                        break;
                                    }
                                    if(_S67 != int(7))
                                    {
                                        _S66 = _S67;
                                        break;
                                    }
                                    _S66 = int(6);
                                    break;
                                }
                                if(_S66 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S17)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_43 = (*(&kernelContext_0)->ss_0)[2U * _S28 + j_5];
                                        lo_1[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S28 + j_5], _S174, lo_1[2U]);
                                        hi_1[2U] = fma(pj_43, _S175, hi_1[2U]);
                                        _S65 = int(7);
                                        break;
                                    }
                                    if(_S65 != int(7))
                                    {
                                        _S64 = _S65;
                                        break;
                                    }
                                    _S64 = int(6);
                                    break;
                                }
                                if(_S64 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S17)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_44 = (*(&kernelContext_0)->ss_0)[3U * _S28 + j_5];
                                        lo_1[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S28 + j_5], _S174, lo_1[3U]);
                                        hi_1[3U] = fma(pj_44, _S175, hi_1[3U]);
                                        _S157 = int(7);
                                        break;
                                    }
                                    if(_S157 != int(7))
                                    {
                                        _S156 = _S157;
                                        break;
                                    }
                                    _S156 = int(6);
                                    break;
                                }
                                if(_S156 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S17)
                                        {
                                            _S161 = int(5);
                                            break;
                                        }
                                        float pj_45 = (*(&kernelContext_0)->ss_0)[4U * _S28 + j_5];
                                        lo_1[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S28 + j_5], _S174, lo_1[4U]);
                                        hi_1[4U] = fma(pj_45, _S175, hi_1[4U]);
                                        _S161 = int(7);
                                        break;
                                    }
                                    if(_S161 != int(7))
                                    {
                                        _S160 = _S161;
                                        break;
                                    }
                                    _S160 = int(6);
                                    break;
                                }
                                if(_S160 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S17)
                                        {
                                            _S165 = int(5);
                                            break;
                                        }
                                        float pj_46 = (*(&kernelContext_0)->ss_0)[5U * _S28 + j_5];
                                        lo_1[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S28 + j_5], _S174, lo_1[5U]);
                                        hi_1[5U] = fma(pj_46, _S175, hi_1[5U]);
                                        _S165 = int(7);
                                        break;
                                    }
                                    if(_S165 != int(7))
                                    {
                                        _S164 = _S165;
                                        break;
                                    }
                                    _S164 = int(6);
                                    break;
                                }
                                if(_S164 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S17)
                                        {
                                            _S169 = int(5);
                                            break;
                                        }
                                        float pj_47 = (*(&kernelContext_0)->ss_0)[6U * _S28 + j_5];
                                        lo_1[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S28 + j_5], _S174, lo_1[6U]);
                                        hi_1[6U] = fma(pj_47, _S175, hi_1[6U]);
                                        _S169 = int(7);
                                        break;
                                    }
                                    if(_S169 != int(7))
                                    {
                                        _S168 = _S169;
                                        break;
                                    }
                                    _S168 = int(6);
                                    break;
                                }
                                if(_S168 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S17)
                                        {
                                            _S173 = int(5);
                                            break;
                                        }
                                        float pj_48 = (*(&kernelContext_0)->ss_0)[7U * _S28 + j_5];
                                        lo_1[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S28 + j_5], _S174, lo_1[7U]);
                                        hi_1[7U] = fma(pj_48, _S175, hi_1[7U]);
                                        _S173 = int(7);
                                        break;
                                    }
                                    if(_S173 != int(7))
                                    {
                                        _S172 = _S173;
                                        break;
                                    }
                                    _S172 = int(6);
                                    break;
                                }
                                if(_S172 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S69 = int(4);
                            break;
                        }
                        if(_S69 != int(4))
                        {
                            _S68 = _S69;
                            break;
                        }
                        _S68 = int(3);
                        break;
                    }
                    if(_S68 != int(3))
                    {
                        break;
                    }
                    int _S176;
                    int _S177;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_6 >= _S80)
                            {
                                _S67 = int(2);
                                break;
                            }
                            float _S178 = attnLo_0(vw_0[6U]);
                            float _S179 = attnHi_0(vw_0[6U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_49 = (*(&kernelContext_0)->ss_0)[j_6];
                                        lo_1[0U] = fma((*(&kernelContext_0)->ss_0)[j_6], _S178, lo_1[0U]);
                                        hi_1[0U] = fma(pj_49, _S179, hi_1[0U]);
                                        _S67 = int(7);
                                        break;
                                    }
                                    if(_S67 != int(7))
                                    {
                                        _S66 = _S67;
                                        break;
                                    }
                                    _S66 = int(6);
                                    break;
                                }
                                if(_S66 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S17)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_50 = (*(&kernelContext_0)->ss_0)[_S28 + j_6];
                                        lo_1[1U] = fma((*(&kernelContext_0)->ss_0)[_S28 + j_6], _S178, lo_1[1U]);
                                        hi_1[1U] = fma(pj_50, _S179, hi_1[1U]);
                                        _S65 = int(7);
                                        break;
                                    }
                                    if(_S65 != int(7))
                                    {
                                        _S64 = _S65;
                                        break;
                                    }
                                    _S64 = int(6);
                                    break;
                                }
                                if(_S64 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S17)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_51 = (*(&kernelContext_0)->ss_0)[2U * _S28 + j_6];
                                        lo_1[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S28 + j_6], _S178, lo_1[2U]);
                                        hi_1[2U] = fma(pj_51, _S179, hi_1[2U]);
                                        _S157 = int(7);
                                        break;
                                    }
                                    if(_S157 != int(7))
                                    {
                                        _S156 = _S157;
                                        break;
                                    }
                                    _S156 = int(6);
                                    break;
                                }
                                if(_S156 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S17)
                                        {
                                            _S161 = int(5);
                                            break;
                                        }
                                        float pj_52 = (*(&kernelContext_0)->ss_0)[3U * _S28 + j_6];
                                        lo_1[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S28 + j_6], _S178, lo_1[3U]);
                                        hi_1[3U] = fma(pj_52, _S179, hi_1[3U]);
                                        _S161 = int(7);
                                        break;
                                    }
                                    if(_S161 != int(7))
                                    {
                                        _S160 = _S161;
                                        break;
                                    }
                                    _S160 = int(6);
                                    break;
                                }
                                if(_S160 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S17)
                                        {
                                            _S165 = int(5);
                                            break;
                                        }
                                        float pj_53 = (*(&kernelContext_0)->ss_0)[4U * _S28 + j_6];
                                        lo_1[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S28 + j_6], _S178, lo_1[4U]);
                                        hi_1[4U] = fma(pj_53, _S179, hi_1[4U]);
                                        _S165 = int(7);
                                        break;
                                    }
                                    if(_S165 != int(7))
                                    {
                                        _S164 = _S165;
                                        break;
                                    }
                                    _S164 = int(6);
                                    break;
                                }
                                if(_S164 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S17)
                                        {
                                            _S169 = int(5);
                                            break;
                                        }
                                        float pj_54 = (*(&kernelContext_0)->ss_0)[5U * _S28 + j_6];
                                        lo_1[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S28 + j_6], _S178, lo_1[5U]);
                                        hi_1[5U] = fma(pj_54, _S179, hi_1[5U]);
                                        _S169 = int(7);
                                        break;
                                    }
                                    if(_S169 != int(7))
                                    {
                                        _S168 = _S169;
                                        break;
                                    }
                                    _S168 = int(6);
                                    break;
                                }
                                if(_S168 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S17)
                                        {
                                            _S173 = int(5);
                                            break;
                                        }
                                        float pj_55 = (*(&kernelContext_0)->ss_0)[6U * _S28 + j_6];
                                        lo_1[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S28 + j_6], _S178, lo_1[6U]);
                                        hi_1[6U] = fma(pj_55, _S179, hi_1[6U]);
                                        _S173 = int(7);
                                        break;
                                    }
                                    if(_S173 != int(7))
                                    {
                                        _S172 = _S173;
                                        break;
                                    }
                                    _S172 = int(6);
                                    break;
                                }
                                if(_S172 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S17)
                                        {
                                            _S177 = int(5);
                                            break;
                                        }
                                        float pj_56 = (*(&kernelContext_0)->ss_0)[7U * _S28 + j_6];
                                        lo_1[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S28 + j_6], _S178, lo_1[7U]);
                                        hi_1[7U] = fma(pj_56, _S179, hi_1[7U]);
                                        _S177 = int(7);
                                        break;
                                    }
                                    if(_S177 != int(7))
                                    {
                                        _S176 = _S177;
                                        break;
                                    }
                                    _S176 = int(6);
                                    break;
                                }
                                if(_S176 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S67 = int(4);
                            break;
                        }
                        if(_S67 != int(4))
                        {
                            _S66 = _S67;
                            break;
                        }
                        _S66 = int(3);
                        break;
                    }
                    if(_S66 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_7 >= _S80)
                            {
                                _S65 = int(2);
                                break;
                            }
                            float _S180 = attnLo_0(vw_0[7U]);
                            float _S181 = attnHi_0(vw_0[7U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_57 = (*(&kernelContext_0)->ss_0)[j_7];
                                        lo_1[0U] = fma((*(&kernelContext_0)->ss_0)[j_7], _S180, lo_1[0U]);
                                        hi_1[0U] = fma(pj_57, _S181, hi_1[0U]);
                                        _S65 = int(7);
                                        break;
                                    }
                                    if(_S65 != int(7))
                                    {
                                        _S64 = _S65;
                                        break;
                                    }
                                    _S64 = int(6);
                                    break;
                                }
                                if(_S64 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S17)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_58 = (*(&kernelContext_0)->ss_0)[_S28 + j_7];
                                        lo_1[1U] = fma((*(&kernelContext_0)->ss_0)[_S28 + j_7], _S180, lo_1[1U]);
                                        hi_1[1U] = fma(pj_58, _S181, hi_1[1U]);
                                        _S157 = int(7);
                                        break;
                                    }
                                    if(_S157 != int(7))
                                    {
                                        _S156 = _S157;
                                        break;
                                    }
                                    _S156 = int(6);
                                    break;
                                }
                                if(_S156 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S17)
                                        {
                                            _S161 = int(5);
                                            break;
                                        }
                                        float pj_59 = (*(&kernelContext_0)->ss_0)[2U * _S28 + j_7];
                                        lo_1[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S28 + j_7], _S180, lo_1[2U]);
                                        hi_1[2U] = fma(pj_59, _S181, hi_1[2U]);
                                        _S161 = int(7);
                                        break;
                                    }
                                    if(_S161 != int(7))
                                    {
                                        _S160 = _S161;
                                        break;
                                    }
                                    _S160 = int(6);
                                    break;
                                }
                                if(_S160 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S17)
                                        {
                                            _S165 = int(5);
                                            break;
                                        }
                                        float pj_60 = (*(&kernelContext_0)->ss_0)[3U * _S28 + j_7];
                                        lo_1[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S28 + j_7], _S180, lo_1[3U]);
                                        hi_1[3U] = fma(pj_60, _S181, hi_1[3U]);
                                        _S165 = int(7);
                                        break;
                                    }
                                    if(_S165 != int(7))
                                    {
                                        _S164 = _S165;
                                        break;
                                    }
                                    _S164 = int(6);
                                    break;
                                }
                                if(_S164 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S17)
                                        {
                                            _S169 = int(5);
                                            break;
                                        }
                                        float pj_61 = (*(&kernelContext_0)->ss_0)[4U * _S28 + j_7];
                                        lo_1[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S28 + j_7], _S180, lo_1[4U]);
                                        hi_1[4U] = fma(pj_61, _S181, hi_1[4U]);
                                        _S169 = int(7);
                                        break;
                                    }
                                    if(_S169 != int(7))
                                    {
                                        _S168 = _S169;
                                        break;
                                    }
                                    _S168 = int(6);
                                    break;
                                }
                                if(_S168 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S17)
                                        {
                                            _S173 = int(5);
                                            break;
                                        }
                                        float pj_62 = (*(&kernelContext_0)->ss_0)[5U * _S28 + j_7];
                                        lo_1[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S28 + j_7], _S180, lo_1[5U]);
                                        hi_1[5U] = fma(pj_62, _S181, hi_1[5U]);
                                        _S173 = int(7);
                                        break;
                                    }
                                    if(_S173 != int(7))
                                    {
                                        _S172 = _S173;
                                        break;
                                    }
                                    _S172 = int(6);
                                    break;
                                }
                                if(_S172 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S17)
                                        {
                                            _S177 = int(5);
                                            break;
                                        }
                                        float pj_63 = (*(&kernelContext_0)->ss_0)[6U * _S28 + j_7];
                                        lo_1[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S28 + j_7], _S180, lo_1[6U]);
                                        hi_1[6U] = fma(pj_63, _S181, hi_1[6U]);
                                        _S177 = int(7);
                                        break;
                                    }
                                    if(_S177 != int(7))
                                    {
                                        _S176 = _S177;
                                        break;
                                    }
                                    _S176 = int(6);
                                    break;
                                }
                                if(_S176 != int(6))
                                {
                                    break;
                                }
                                int _S182;
                                for(;;)
                                {
                                    int _S183;
                                    for(;;)
                                    {
                                        if(7U >= _S17)
                                        {
                                            _S183 = int(5);
                                            break;
                                        }
                                        float pj_64 = (*(&kernelContext_0)->ss_0)[7U * _S28 + j_7];
                                        lo_1[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S28 + j_7], _S180, lo_1[7U]);
                                        hi_1[7U] = fma(pj_64, _S181, hi_1[7U]);
                                        _S183 = int(7);
                                        break;
                                    }
                                    if(_S183 != int(7))
                                    {
                                        _S182 = _S183;
                                        break;
                                    }
                                    _S182 = int(6);
                                    break;
                                }
                                if(_S182 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S65 = int(4);
                            break;
                        }
                        if(_S65 != int(4))
                        {
                            _S64 = _S65;
                            break;
                        }
                        _S64 = int(3);
                        break;
                    }
                    if(_S64 != int(3))
                    {
                        break;
                    }
                    break;
                }
                kw_6 = kw_6 + 32U;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        w_2 = w_2 + _S28;
    }
    r_1 = 0U;
    for(;;)
    {
        if(r_1 < _S17)
        {
        }
        else
        {
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(0U == r_1)
        {
            acc_1 = lo_1[0U];
            acc_0 = hi_1[0U];
        }
        else
        {
            acc_1 = 0.0;
            acc_0 = 0.0;
        }
        float b_5;
        if(1U == r_1)
        {
            pj_0 = lo_1[1U];
            b_5 = hi_1[1U];
        }
        else
        {
            pj_0 = acc_1;
            b_5 = acc_0;
        }
        float a_13;
        float b_6;
        if(2U == r_1)
        {
            a_13 = lo_1[2U];
            b_6 = hi_1[2U];
        }
        else
        {
            a_13 = pj_0;
            b_6 = b_5;
        }
        float a_14;
        float b_7;
        if(3U == r_1)
        {
            a_14 = lo_1[3U];
            b_7 = hi_1[3U];
        }
        else
        {
            a_14 = a_13;
            b_7 = b_6;
        }
        float a_15;
        float b_8;
        if(4U == r_1)
        {
            a_15 = lo_1[4U];
            b_8 = hi_1[4U];
        }
        else
        {
            a_15 = a_14;
            b_8 = b_7;
        }
        float a_16;
        float b_9;
        if(5U == r_1)
        {
            a_16 = lo_1[5U];
            b_9 = hi_1[5U];
        }
        else
        {
            a_16 = a_15;
            b_9 = b_8;
        }
        float a_17;
        float b_10;
        if(6U == r_1)
        {
            a_17 = lo_1[6U];
            b_10 = hi_1[6U];
        }
        else
        {
            a_17 = a_16;
            b_10 = b_9;
        }
        float a_18;
        float b_11;
        if(7U == r_1)
        {
            a_18 = lo_1[7U];
            b_11 = hi_1[7U];
        }
        else
        {
            a_18 = a_17;
            b_11 = b_10;
        }
        uint _S184 = 2U * _S62;
        uint _S185 = _S63 * 64U + _S184;
        (*(&kernelContext_0)->ss_0)[_S185] = a_18;
        (*(&kernelContext_0)->ss_0)[_S185 + 1U] = b_11;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(_S63 != 0U)
        {
            visible_0 = true;
        }
        else
        {
            visible_0 = _S62 >= _S20;
        }
        if(visible_0)
        {
            r_1 = r_1 + 1U;
            continue;
        }
        uint _S186 = 64U + _S184;
        uint _S187 = 128U + _S184;
        uint _S188 = 192U + _S184;
        float a_19 = (*(&kernelContext_0)->ss_0)[_S184] + (*(&kernelContext_0)->ss_0)[_S186] + (*(&kernelContext_0)->ss_0)[_S187] + (*(&kernelContext_0)->ss_0)[_S188];
        float b_12 = (*(&kernelContext_0)->ss_0)[_S184 + 1U] + (*(&kernelContext_0)->ss_0)[_S186 + 1U] + (*(&kernelContext_0)->ss_0)[_S187 + 1U] + (*(&kernelContext_0)->ss_0)[_S188 + 1U];
        uint _S189 = r_1 / (&kernelContext_0)->p_0->queries_0;
        uint h_4 = _S23 + _S189;
        uint i_2 = r_1 % (&kernelContext_0)->p_0->queries_0;
        uint row_0 = _S18 + h_4 * (&kernelContext_0)->p_0->queries_0 + i_2;
        float a_20;
        float b_13;
        if(((&kernelContext_0)->p_0->splits_1) > 1U)
        {
            uint pr_8 = split_0 * _S19 + row_0;
            uint at_0 = attnAccBase_0((&kernelContext_0)->p_0->splits_1, _S19) + pr_8 * (&kernelContext_0)->p_0->headDim_0 + _S184;
            if(_S62 == 0U)
            {
                uint _S190 = 2U * pr_8;
                float device* _S191 = (&kernelContext_0)->partials_0+_S190;
                bool _S192 = _S26 == 0U;
                if(_S192)
                {
                    a_20 = dg_negative_infinity_0();
                }
                else
                {
                    a_20 = (*(&kernelContext_0)->rowM_0)[r_1];
                }
                *_S191 = a_20;
                float device* _S193 = (&kernelContext_0)->partials_0+(_S190 + 1U);
                if(_S192)
                {
                    b_13 = 0.0;
                }
                else
                {
                    b_13 = (*(&kernelContext_0)->rowL_0)[r_1];
                }
                *_S193 = b_13;
            }
            float device* _S194 = (&kernelContext_0)->partials_0+at_0;
            if(((*(&kernelContext_0)->rowL_0)[r_1]) == 0.0)
            {
                a_20 = 0.0;
            }
            else
            {
                a_20 = a_19;
            }
            *_S194 = a_20;
            float device* _S195 = (&kernelContext_0)->partials_0+(at_0 + 1U);
            if(((*(&kernelContext_0)->rowL_0)[r_1]) == 0.0)
            {
                b_13 = 0.0;
            }
            else
            {
                b_13 = b_12;
            }
            *_S195 = b_13;
            r_1 = r_1 + 1U;
            continue;
        }
        float l_0 = (*(&kernelContext_0)->rowL_0)[r_1];
        bool _S196 = ((*(&kernelContext_0)->rowL_0)[r_1]) == 0.0;
        if(_S196)
        {
            a_20 = 0.0;
        }
        else
        {
            a_20 = a_19 / l_0;
        }
        if(_S196)
        {
            b_13 = 0.0;
        }
        else
        {
            b_13 = b_12 / l_0;
        }
        *((&kernelContext_0)->o_0+(row_0 * _S20 + _S62)) = attnPack_0(a_20, b_13);
        r_1 = r_1 + 1U;
    }
    return;
}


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
    float device* o_0;
    array<float, int(8)> threadgroup* rowM_0;
    array<float, int(8)> threadgroup* rowL_0;
    array<uint, int(256)> threadgroup* qs_0;
    array<float, int(1024)> threadgroup* ss_0;
    array<float, int(128)> threadgroup* red_0;
    array<float, int(8)> threadgroup* rowA_0;
};

[[kernel]] void attn_decode_64_f32(uint3 group_0 [[threadgroup_position_in_grid]], uint3 local_0 [[thread_position_in_threadgroup]], AttnParams_0 constant* p_1 [[buffer(7)]], uint device* table_1 [[buffer(5)]], uint device* lens_2 [[buffer(6)]], uint device* q_1 [[buffer(0)]], uint device* k_2 [[buffer(1)]], uint device* v_1 [[buffer(2)]], float device* partials_1 [[buffer(4)]], float device* o_1 [[buffer(3)]])
{
    bool _S14;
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
    uint _S15 = min(hpk_0 * (&kernelContext_0)->p_0->queries_0, ROW_TIER_0);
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
    uint _S16 = seq_0 * p_1->heads_0 * (&kernelContext_0)->p_0->queries_0;
    uint _S17 = max((&kernelContext_0)->p_0->batch_0, 1U) * p_1->heads_0 * (&kernelContext_0)->p_0->queries_0;
    uint _S18 = (&kernelContext_0)->p_0->headDim_0 / 2U;
    uint _S19 = keys_1 - (&kernelContext_0)->p_0->queries_0;
    uint kStart_0 = split_0 * (&kernelContext_0)->p_0->splitKeys_0;
    uint _S20 = min(keys_1, kStart_0 + (&kernelContext_0)->p_0->splitKeys_0);
    uint _S21 = kvHead_0 * hpk_0;
    uint firstHead_1 = seq_0 * p_1->heads_0 + _S21;
    bool _S22 = USE_LENGTHS_0 != 0U;
    uint kEnd_0;
    if(_S22)
    {
        uint _S23 = attnKeyEnd_0((&kernelContext_0)->lens_1, (&kernelContext_0)->p_0->lengthGroup_1, firstHead_1, firstHead_1 + hpk_0 - 1U, _S20);
        kEnd_0 = _S23;
    }
    else
    {
        kEnd_0 = _S20;
    }
    uint _S24;
    if(kEnd_0 > kStart_0)
    {
        _S24 = kEnd_0 - kStart_0;
    }
    else
    {
        _S24 = 0U;
    }
    uint _S25 = 1024U / max(_S15, 1U);
    uint _S26 = max(128U, _S25 / 128U * 128U);
    thread array<uint, int(8)> limit_0;
    uint e_0;
    bool visible_0;
    if(_S22)
    {
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S27 = 0U % (&kernelContext_0)->p_0->queries_0;
            e_0 = _S27 + _S19 + 1U;
        }
        else
        {
            e_0 = keys_1;
        }
        limit_0[0U] = e_0;
        if(0U < _S15)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S28 = limit_0[0U];
            uint _S29 = firstHead_1 / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[0U] = min(_S28, *((&kernelContext_0)->lens_1+_S29));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S30 = 1U % (&kernelContext_0)->p_0->queries_0;
            e_0 = _S30 + _S19 + 1U;
        }
        else
        {
            e_0 = keys_1;
        }
        limit_0[1U] = e_0;
        if(1U < _S15)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S31 = limit_0[1U];
            uint _S32 = 1U / (&kernelContext_0)->p_0->queries_0;
            uint _S33 = (firstHead_1 + _S32) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[1U] = min(_S31, *((&kernelContext_0)->lens_1+_S33));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S34 = 2U % (&kernelContext_0)->p_0->queries_0;
            e_0 = _S34 + _S19 + 1U;
        }
        else
        {
            e_0 = keys_1;
        }
        limit_0[2U] = e_0;
        if(2U < _S15)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S35 = limit_0[2U];
            uint _S36 = 2U / (&kernelContext_0)->p_0->queries_0;
            uint _S37 = (firstHead_1 + _S36) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[2U] = min(_S35, *((&kernelContext_0)->lens_1+_S37));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S38 = 3U % (&kernelContext_0)->p_0->queries_0;
            e_0 = _S38 + _S19 + 1U;
        }
        else
        {
            e_0 = keys_1;
        }
        limit_0[3U] = e_0;
        if(3U < _S15)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S39 = limit_0[3U];
            uint _S40 = 3U / (&kernelContext_0)->p_0->queries_0;
            uint _S41 = (firstHead_1 + _S40) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[3U] = min(_S39, *((&kernelContext_0)->lens_1+_S41));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S42 = 4U % (&kernelContext_0)->p_0->queries_0;
            e_0 = _S42 + _S19 + 1U;
        }
        else
        {
            e_0 = keys_1;
        }
        limit_0[4U] = e_0;
        if(4U < _S15)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S43 = limit_0[4U];
            uint _S44 = 4U / (&kernelContext_0)->p_0->queries_0;
            uint _S45 = (firstHead_1 + _S44) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[4U] = min(_S43, *((&kernelContext_0)->lens_1+_S45));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S46 = 5U % (&kernelContext_0)->p_0->queries_0;
            e_0 = _S46 + _S19 + 1U;
        }
        else
        {
            e_0 = keys_1;
        }
        limit_0[5U] = e_0;
        if(5U < _S15)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S47 = limit_0[5U];
            uint _S48 = 5U / (&kernelContext_0)->p_0->queries_0;
            uint _S49 = (firstHead_1 + _S48) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[5U] = min(_S47, *((&kernelContext_0)->lens_1+_S49));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S50 = 6U % (&kernelContext_0)->p_0->queries_0;
            e_0 = _S50 + _S19 + 1U;
        }
        else
        {
            e_0 = keys_1;
        }
        limit_0[6U] = e_0;
        if(6U < _S15)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S51 = limit_0[6U];
            uint _S52 = 6U / (&kernelContext_0)->p_0->queries_0;
            uint _S53 = (firstHead_1 + _S52) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[6U] = min(_S51, *((&kernelContext_0)->lens_1+_S53));
        }
        if(((&kernelContext_0)->p_0->causal_0) != 0U)
        {
            uint _S54 = 7U % (&kernelContext_0)->p_0->queries_0;
            keys_1 = _S54 + _S19 + 1U;
        }
        limit_0[7U] = keys_1;
        if(7U < _S15)
        {
            visible_0 = ((&kernelContext_0)->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S55 = limit_0[7U];
            uint _S56 = 7U / (&kernelContext_0)->p_0->queries_0;
            uint _S57 = (firstHead_1 + _S56) / (&kernelContext_0)->p_0->lengthGroup_1;
            limit_0[7U] = min(_S55, *((&kernelContext_0)->lens_1+_S57));
        }
    }
    bool _S58 = t_0 < 8U;
    if(_S58)
    {
        (*(&kernelContext_0)->rowM_0)[t_0] = dg_negative_infinity_0();
        (*(&kernelContext_0)->rowL_0)[t_0] = 0.0;
    }
    uint w_2;
    e_0 = t_0;
    for(;;)
    {
        if(e_0 < (ROW_TIER_0 * 32U))
        {
        }
        else
        {
            break;
        }
        uint r_2 = e_0 / 32U;
        uint pr_0 = e_0 % 32U;
        if(r_2 < _S15)
        {
            visible_0 = pr_0 < _S18;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S59 = r_2 / (&kernelContext_0)->p_0->queries_0;
            uint h_0 = _S21 + _S59;
            uint i_1 = r_2 % (&kernelContext_0)->p_0->queries_0;
            w_2 = *((&kernelContext_0)->q_0+((_S16 + h_0 * (&kernelContext_0)->p_0->queries_0 + i_1) * _S18 + pr_0));
        }
        else
        {
            w_2 = 0U;
        }
        (*(&kernelContext_0)->qs_0)[e_0] = w_2;
        e_0 = e_0 + 128U;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint _S60 = t_0 % 32U;
    uint _S61 = t_0 / 32U;
    thread array<float, int(8)> lo_0;
    thread array<float, int(8)> hi_0;
    float pj_0;
    float acc_0;
    float acc_1;
    lo_0[0U] = 0.0;
    hi_0[0U] = 0.0;
    lo_0[1U] = 0.0;
    hi_0[1U] = 0.0;
    lo_0[2U] = 0.0;
    hi_0[2U] = 0.0;
    lo_0[3U] = 0.0;
    hi_0[3U] = 0.0;
    lo_0[4U] = 0.0;
    hi_0[4U] = 0.0;
    lo_0[5U] = 0.0;
    hi_0[5U] = 0.0;
    lo_0[6U] = 0.0;
    hi_0[6U] = 0.0;
    lo_0[7U] = 0.0;
    hi_0[7U] = 0.0;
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
        int _S62;
        int _S63;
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
        uint kw_0;
        uint kw_1;
        uint kw_2;
        uint kw_3;
        uint kw_4;
        uint kw_5;
        uint kw_6;
        uint p0_0;
        uint _S78 = min(_S26, kEnd_0 - w_2);
        uint j_0 = t_0;
        for(;;)
        {
            if(j_0 < _S78)
            {
            }
            else
            {
                break;
            }
            uint key_0 = w_2 + j_0;
            if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
            {
                keys_1 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + key_0) * _S18;
            }
            else
            {
                uint _S79 = key_0 / (&kernelContext_0)->p_0->pageSize_0;
                uint _S80 = (*((&kernelContext_0)->table_0+(r_1 + _S79)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                uint _S81 = key_0 % (&kernelContext_0)->p_0->pageSize_0;
                keys_1 = (_S80 + _S81) * _S18;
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
                if(p0_0 < _S18)
                {
                    kw_6 = *((&kernelContext_0)->k_1+(keys_1 + p0_0));
                }
                else
                {
                    kw_6 = 0U;
                }
                float _S82 = attnLo_0(kw_6);
                float _S83 = attnHi_0(kw_6);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[p0_0]), _S83, fma(attnLo_0((*(&kernelContext_0)->qs_0)[p0_0]), _S82, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + p0_0]), _S83, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + p0_0]), _S82, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + p0_0]), _S83, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + p0_0]), _S82, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + p0_0]), _S83, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + p0_0]), _S82, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + p0_0]), _S83, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + p0_0]), _S82, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + p0_0]), _S83, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + p0_0]), _S82, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + p0_0]), _S83, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + p0_0]), _S82, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + p0_0]), _S83, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + p0_0]), _S82, s_0[7U]));
                }
                uint pr_1 = p0_0 + 1U;
                if(pr_1 < _S18)
                {
                    kw_5 = *((&kernelContext_0)->k_1+(keys_1 + pr_1));
                }
                else
                {
                    kw_5 = 0U;
                }
                float _S84 = attnLo_0(kw_5);
                float _S85 = attnHi_0(kw_5);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_1]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_1]), _S84, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_1]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_1]), _S84, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_1]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_1]), _S84, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_1]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_1]), _S84, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_1]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_1]), _S84, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_1]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_1]), _S84, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_1]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_1]), _S84, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_1]), _S85, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_1]), _S84, s_0[7U]));
                }
                uint pr_2 = p0_0 + 2U;
                if(pr_2 < _S18)
                {
                    kw_4 = *((&kernelContext_0)->k_1+(keys_1 + pr_2));
                }
                else
                {
                    kw_4 = 0U;
                }
                float _S86 = attnLo_0(kw_4);
                float _S87 = attnHi_0(kw_4);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_2]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_2]), _S86, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_2]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_2]), _S86, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_2]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_2]), _S86, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_2]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_2]), _S86, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_2]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_2]), _S86, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_2]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_2]), _S86, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_2]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_2]), _S86, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_2]), _S87, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_2]), _S86, s_0[7U]));
                }
                uint pr_3 = p0_0 + 3U;
                if(pr_3 < _S18)
                {
                    kw_3 = *((&kernelContext_0)->k_1+(keys_1 + pr_3));
                }
                else
                {
                    kw_3 = 0U;
                }
                float _S88 = attnLo_0(kw_3);
                float _S89 = attnHi_0(kw_3);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_3]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_3]), _S88, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_3]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_3]), _S88, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_3]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_3]), _S88, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_3]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_3]), _S88, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_3]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_3]), _S88, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_3]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_3]), _S88, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_3]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_3]), _S88, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_3]), _S89, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_3]), _S88, s_0[7U]));
                }
                uint pr_4 = p0_0 + 4U;
                if(pr_4 < _S18)
                {
                    kw_2 = *((&kernelContext_0)->k_1+(keys_1 + pr_4));
                }
                else
                {
                    kw_2 = 0U;
                }
                float _S90 = attnLo_0(kw_2);
                float _S91 = attnHi_0(kw_2);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_4]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_4]), _S90, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_4]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_4]), _S90, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_4]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_4]), _S90, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_4]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_4]), _S90, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_4]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_4]), _S90, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_4]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_4]), _S90, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_4]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_4]), _S90, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_4]), _S91, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_4]), _S90, s_0[7U]));
                }
                uint pr_5 = p0_0 + 5U;
                if(pr_5 < _S18)
                {
                    kw_1 = *((&kernelContext_0)->k_1+(keys_1 + pr_5));
                }
                else
                {
                    kw_1 = 0U;
                }
                float _S92 = attnLo_0(kw_1);
                float _S93 = attnHi_0(kw_1);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_5]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_5]), _S92, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_5]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_5]), _S92, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_5]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_5]), _S92, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_5]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_5]), _S92, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_5]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_5]), _S92, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_5]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_5]), _S92, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_5]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_5]), _S92, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_5]), _S93, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_5]), _S92, s_0[7U]));
                }
                uint pr_6 = p0_0 + 6U;
                if(pr_6 < _S18)
                {
                    kw_0 = *((&kernelContext_0)->k_1+(keys_1 + pr_6));
                }
                else
                {
                    kw_0 = 0U;
                }
                float _S94 = attnLo_0(kw_0);
                float _S95 = attnHi_0(kw_0);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_6]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_6]), _S94, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_6]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_6]), _S94, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_6]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_6]), _S94, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_6]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_6]), _S94, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_6]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_6]), _S94, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_6]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_6]), _S94, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_6]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_6]), _S94, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_6]), _S95, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_6]), _S94, s_0[7U]));
                }
                uint pr_7 = p0_0 + 7U;
                uint kw_7;
                if(pr_7 < _S18)
                {
                    kw_7 = *((&kernelContext_0)->k_1+(keys_1 + pr_7));
                }
                else
                {
                    kw_7 = 0U;
                }
                float _S96 = attnLo_0(kw_7);
                float _S97 = attnHi_0(kw_7);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[pr_7]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[pr_7]), _S96, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[32U + pr_7]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[32U + pr_7]), _S96, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[64U + pr_7]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[64U + pr_7]), _S96, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[96U + pr_7]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[96U + pr_7]), _S96, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[128U + pr_7]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[128U + pr_7]), _S96, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[160U + pr_7]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[160U + pr_7]), _S96, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[192U + pr_7]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[192U + pr_7]), _S96, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*(&kernelContext_0)->qs_0)[224U + pr_7]), _S97, fma(attnLo_0((*(&kernelContext_0)->qs_0)[224U + pr_7]), _S96, s_0[7U]));
                }
                p0_0 = p0_0 + 8U;
            }
            for(;;)
            {
                for(;;)
                {
                    for(;;)
                    {
                        if(0U >= _S15)
                        {
                            _S77 = int(2);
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
                                uint _S98 = 0U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S98 + _S19);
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
                        if(1U >= _S15)
                        {
                            _S75 = int(2);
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
                                uint _S99 = 1U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S99 + _S19);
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
                        (*(&kernelContext_0)->ss_0)[_S26 + j_0] = acc_1;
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
                        if(2U >= _S15)
                        {
                            _S73 = int(2);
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
                                uint _S100 = 2U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S100 + _S19);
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
                        (*(&kernelContext_0)->ss_0)[2U * _S26 + j_0] = acc_1;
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
                        if(3U >= _S15)
                        {
                            _S71 = int(2);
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
                                uint _S101 = 3U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S101 + _S19);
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
                        (*(&kernelContext_0)->ss_0)[3U * _S26 + j_0] = acc_1;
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
                        if(4U >= _S15)
                        {
                            _S69 = int(2);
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
                                uint _S102 = 4U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S102 + _S19);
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
                        (*(&kernelContext_0)->ss_0)[4U * _S26 + j_0] = acc_1;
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
                        if(5U >= _S15)
                        {
                            _S67 = int(2);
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
                                uint _S103 = 5U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S103 + _S19);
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
                        (*(&kernelContext_0)->ss_0)[5U * _S26 + j_0] = acc_1;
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
                        if(6U >= _S15)
                        {
                            _S65 = int(2);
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
                                uint _S104 = 6U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S104 + _S19);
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
                        (*(&kernelContext_0)->ss_0)[6U * _S26 + j_0] = acc_1;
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
                for(;;)
                {
                    for(;;)
                    {
                        if(7U >= _S15)
                        {
                            _S63 = int(2);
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
                                uint _S105 = 7U % (&kernelContext_0)->p_0->queries_0;
                                visible_0 = key_0 <= (_S105 + _S19);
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
                        (*(&kernelContext_0)->ss_0)[7U * _S26 + j_0] = acc_1;
                        _S63 = int(4);
                        break;
                    }
                    if(_S63 != int(4))
                    {
                        _S62 = _S63;
                        break;
                    }
                    _S62 = int(3);
                    break;
                }
                if(_S62 != int(3))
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
            if(p0_0 < _S15)
            {
            }
            else
            {
                break;
            }
            float _S106 = dg_negative_infinity_0();
            kw_6 = t_0;
            acc_1 = _S106;
            for(;;)
            {
                if(kw_6 < _S78)
                {
                }
                else
                {
                    break;
                }
                float _S107 = max(acc_1, (*(&kernelContext_0)->ss_0)[p0_0 * _S26 + kw_6]);
                kw_6 = kw_6 + 128U;
                acc_1 = _S107;
            }
            (*(&kernelContext_0)->red_0)[t_0] = acc_1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S108 = t_0 < 64U;
            if(_S108)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 64U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S109 = t_0 < 32U;
            if(_S109)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 32U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S110 = t_0 < 16U;
            if(_S110)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 16U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S58)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 8U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S111 = t_0 < 4U;
            if(_S111)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 4U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S112 = t_0 < 2U;
            if(_S112)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 2U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S113 = t_0 < 1U;
            if(_S113)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_max_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 1U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool _S114 = t_0 == 0U;
            if(_S114)
            {
                float mOld_0 = (*(&kernelContext_0)->rowM_0)[p0_0];
                float _S115 = max((*(&kernelContext_0)->rowM_0)[p0_0], (*(&kernelContext_0)->red_0)[int(0)]);
                if(((*(&kernelContext_0)->rowM_0)[p0_0]) == _S106)
                {
                    acc_0 = 0.0;
                }
                else
                {
                    acc_0 = attentionExp_0(mOld_0 - _S115);
                }
                (*(&kernelContext_0)->rowA_0)[p0_0] = acc_0;
                (*(&kernelContext_0)->rowM_0)[p0_0] = _S115;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float _S116 = (*(&kernelContext_0)->rowM_0)[p0_0];
            kw_5 = t_0;
            acc_0 = 0.0;
            for(;;)
            {
                if(kw_5 < _S78)
                {
                }
                else
                {
                    break;
                }
                float sv_0 = (*(&kernelContext_0)->ss_0)[p0_0 * _S26 + kw_5];
                if(((*(&kernelContext_0)->ss_0)[p0_0 * _S26 + kw_5]) == _S106)
                {
                    pj_0 = 0.0;
                }
                else
                {
                    pj_0 = attentionExp_0(sv_0 - _S116);
                }
                (*(&kernelContext_0)->ss_0)[p0_0 * _S26 + kw_5] = pj_0;
                float _S117 = acc_0 + pj_0;
                kw_5 = kw_5 + 128U;
                acc_0 = _S117;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            (*(&kernelContext_0)->red_0)[t_0] = acc_0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S108)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 64U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S109)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 32U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S110)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 16U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S58)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 8U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S111)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 4U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S112)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 2U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S113)
            {
                (*(&kernelContext_0)->red_0)[t_0] = dg_op_add_0((*(&kernelContext_0)->red_0)[t_0], (*(&kernelContext_0)->red_0)[t_0 + 1U]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(_S114)
            {
                (*(&kernelContext_0)->rowL_0)[p0_0] = (*(&kernelContext_0)->rowL_0)[p0_0] * (*(&kernelContext_0)->rowA_0)[p0_0] + (*(&kernelContext_0)->red_0)[int(0)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            p0_0 = p0_0 + 1U;
        }
        if(0U < _S15)
        {
            float a_5 = (*(&kernelContext_0)->rowA_0)[0U];
            lo_0[0U] = lo_0[0U] * (*(&kernelContext_0)->rowA_0)[0U];
            hi_0[0U] = hi_0[0U] * a_5;
        }
        if(1U < _S15)
        {
            float a_6 = (*(&kernelContext_0)->rowA_0)[1U];
            lo_0[1U] = lo_0[1U] * (*(&kernelContext_0)->rowA_0)[1U];
            hi_0[1U] = hi_0[1U] * a_6;
        }
        if(2U < _S15)
        {
            float a_7 = (*(&kernelContext_0)->rowA_0)[2U];
            lo_0[2U] = lo_0[2U] * (*(&kernelContext_0)->rowA_0)[2U];
            hi_0[2U] = hi_0[2U] * a_7;
        }
        if(3U < _S15)
        {
            float a_8 = (*(&kernelContext_0)->rowA_0)[3U];
            lo_0[3U] = lo_0[3U] * (*(&kernelContext_0)->rowA_0)[3U];
            hi_0[3U] = hi_0[3U] * a_8;
        }
        if(4U < _S15)
        {
            float a_9 = (*(&kernelContext_0)->rowA_0)[4U];
            lo_0[4U] = lo_0[4U] * (*(&kernelContext_0)->rowA_0)[4U];
            hi_0[4U] = hi_0[4U] * a_9;
        }
        if(5U < _S15)
        {
            float a_10 = (*(&kernelContext_0)->rowA_0)[5U];
            lo_0[5U] = lo_0[5U] * (*(&kernelContext_0)->rowA_0)[5U];
            hi_0[5U] = hi_0[5U] * a_10;
        }
        if(6U < _S15)
        {
            float a_11 = (*(&kernelContext_0)->rowA_0)[6U];
            lo_0[6U] = lo_0[6U] * (*(&kernelContext_0)->rowA_0)[6U];
            hi_0[6U] = hi_0[6U] * a_11;
        }
        if(7U < _S15)
        {
            float a_12 = (*(&kernelContext_0)->rowA_0)[7U];
            lo_0[7U] = lo_0[7U] * (*(&kernelContext_0)->rowA_0)[7U];
            hi_0[7U] = hi_0[7U] * a_12;
        }
        if(_S60 < _S18)
        {
            kw_6 = _S61;
            for(;;)
            {
                bool _S118 = kw_6 < _S78;
                if(_S118)
                {
                }
                else
                {
                    break;
                }
                thread array<uint, int(8)> vw_0;
                if(_S118)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        keys_1 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + kw_6)) * _S18 + _S60;
                    }
                    else
                    {
                        uint _S119 = w_2 + kw_6;
                        uint _S120 = _S119 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S121 = (*((&kernelContext_0)->table_0+(r_1 + _S120)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S122 = _S119 % (&kernelContext_0)->p_0->pageSize_0;
                        keys_1 = (_S121 + _S122) * _S18 + _S60;
                    }
                    keys_1 = *((&kernelContext_0)->v_0+keys_1);
                }
                else
                {
                    keys_1 = 0U;
                }
                vw_0[0U] = keys_1;
                uint j_1 = kw_6 + 4U;
                if(j_1 < _S78)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        e_0 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_1)) * _S18 + _S60;
                    }
                    else
                    {
                        uint _S123 = w_2 + j_1;
                        uint _S124 = _S123 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S125 = (*((&kernelContext_0)->table_0+(r_1 + _S124)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S126 = _S123 % (&kernelContext_0)->p_0->pageSize_0;
                        e_0 = (_S125 + _S126) * _S18 + _S60;
                    }
                    e_0 = *((&kernelContext_0)->v_0+e_0);
                }
                else
                {
                    e_0 = 0U;
                }
                vw_0[1U] = e_0;
                uint j_2 = kw_6 + 8U;
                if(j_2 < _S78)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        kw_5 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_2)) * _S18 + _S60;
                    }
                    else
                    {
                        uint _S127 = w_2 + j_2;
                        uint _S128 = _S127 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S129 = (*((&kernelContext_0)->table_0+(r_1 + _S128)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S130 = _S127 % (&kernelContext_0)->p_0->pageSize_0;
                        kw_5 = (_S129 + _S130) * _S18 + _S60;
                    }
                    kw_5 = *((&kernelContext_0)->v_0+kw_5);
                }
                else
                {
                    kw_5 = 0U;
                }
                vw_0[2U] = kw_5;
                uint j_3 = kw_6 + 12U;
                if(j_3 < _S78)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        kw_4 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_3)) * _S18 + _S60;
                    }
                    else
                    {
                        uint _S131 = w_2 + j_3;
                        uint _S132 = _S131 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S133 = (*((&kernelContext_0)->table_0+(r_1 + _S132)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S134 = _S131 % (&kernelContext_0)->p_0->pageSize_0;
                        kw_4 = (_S133 + _S134) * _S18 + _S60;
                    }
                    kw_4 = *((&kernelContext_0)->v_0+kw_4);
                }
                else
                {
                    kw_4 = 0U;
                }
                vw_0[3U] = kw_4;
                uint j_4 = kw_6 + 16U;
                if(j_4 < _S78)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        kw_3 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_4)) * _S18 + _S60;
                    }
                    else
                    {
                        uint _S135 = w_2 + j_4;
                        uint _S136 = _S135 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S137 = (*((&kernelContext_0)->table_0+(r_1 + _S136)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S138 = _S135 % (&kernelContext_0)->p_0->pageSize_0;
                        kw_3 = (_S137 + _S138) * _S18 + _S60;
                    }
                    kw_3 = *((&kernelContext_0)->v_0+kw_3);
                }
                else
                {
                    kw_3 = 0U;
                }
                vw_0[4U] = kw_3;
                uint j_5 = kw_6 + 20U;
                if(j_5 < _S78)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        kw_2 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_5)) * _S18 + _S60;
                    }
                    else
                    {
                        uint _S139 = w_2 + j_5;
                        uint _S140 = _S139 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S141 = (*((&kernelContext_0)->table_0+(r_1 + _S140)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S142 = _S139 % (&kernelContext_0)->p_0->pageSize_0;
                        kw_2 = (_S141 + _S142) * _S18 + _S60;
                    }
                    kw_2 = *((&kernelContext_0)->v_0+kw_2);
                }
                else
                {
                    kw_2 = 0U;
                }
                vw_0[5U] = kw_2;
                uint j_6 = kw_6 + 24U;
                if(j_6 < _S78)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        kw_1 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_6)) * _S18 + _S60;
                    }
                    else
                    {
                        uint _S143 = w_2 + j_6;
                        uint _S144 = _S143 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S145 = (*((&kernelContext_0)->table_0+(r_1 + _S144)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S146 = _S143 % (&kernelContext_0)->p_0->pageSize_0;
                        kw_1 = (_S145 + _S146) * _S18 + _S60;
                    }
                    kw_1 = *((&kernelContext_0)->v_0+kw_1);
                }
                else
                {
                    kw_1 = 0U;
                }
                vw_0[6U] = kw_1;
                uint j_7 = kw_6 + 28U;
                if(j_7 < _S78)
                {
                    if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                    {
                        kw_0 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + (w_2 + j_7)) * _S18 + _S60;
                    }
                    else
                    {
                        uint _S147 = w_2 + j_7;
                        uint _S148 = _S147 / (&kernelContext_0)->p_0->pageSize_0;
                        uint _S149 = (*((&kernelContext_0)->table_0+(r_1 + _S148)) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                        uint _S150 = _S147 % (&kernelContext_0)->p_0->pageSize_0;
                        kw_0 = (_S149 + _S150) * _S18 + _S60;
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
                            if(kw_6 >= _S78)
                            {
                                _S77 = int(2);
                                visible_0 = false;
                                break;
                            }
                            float _S151 = attnLo_0(vw_0[0U]);
                            float _S152 = attnHi_0(vw_0[0U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        bool _S153 = 0U >= _S15;
                                        _S14 = _S153;
                                        if(_S153)
                                        {
                                            _S77 = int(5);
                                            break;
                                        }
                                        float pj_1 = (*(&kernelContext_0)->ss_0)[kw_6];
                                        lo_0[0U] = fma((*(&kernelContext_0)->ss_0)[kw_6], _S151, lo_0[0U]);
                                        hi_0[0U] = fma(pj_1, _S152, hi_0[0U]);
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
                                        if(1U >= _S15)
                                        {
                                            _S75 = int(5);
                                            break;
                                        }
                                        float pj_2 = (*(&kernelContext_0)->ss_0)[_S26 + kw_6];
                                        lo_0[1U] = fma((*(&kernelContext_0)->ss_0)[_S26 + kw_6], _S151, lo_0[1U]);
                                        hi_0[1U] = fma(pj_2, _S152, hi_0[1U]);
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
                                        if(2U >= _S15)
                                        {
                                            _S73 = int(5);
                                            break;
                                        }
                                        float pj_3 = (*(&kernelContext_0)->ss_0)[2U * _S26 + kw_6];
                                        lo_0[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S26 + kw_6], _S151, lo_0[2U]);
                                        hi_0[2U] = fma(pj_3, _S152, hi_0[2U]);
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
                                        if(3U >= _S15)
                                        {
                                            _S71 = int(5);
                                            break;
                                        }
                                        float pj_4 = (*(&kernelContext_0)->ss_0)[3U * _S26 + kw_6];
                                        lo_0[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S26 + kw_6], _S151, lo_0[3U]);
                                        hi_0[3U] = fma(pj_4, _S152, hi_0[3U]);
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
                                        if(4U >= _S15)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_5 = (*(&kernelContext_0)->ss_0)[4U * _S26 + kw_6];
                                        lo_0[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S26 + kw_6], _S151, lo_0[4U]);
                                        hi_0[4U] = fma(pj_5, _S152, hi_0[4U]);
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
                                        if(5U >= _S15)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_6 = (*(&kernelContext_0)->ss_0)[5U * _S26 + kw_6];
                                        lo_0[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S26 + kw_6], _S151, lo_0[5U]);
                                        hi_0[5U] = fma(pj_6, _S152, hi_0[5U]);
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
                                        if(6U >= _S15)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_7 = (*(&kernelContext_0)->ss_0)[6U * _S26 + kw_6];
                                        lo_0[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S26 + kw_6], _S151, lo_0[6U]);
                                        hi_0[6U] = fma(pj_7, _S152, hi_0[6U]);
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
                                        if(7U >= _S15)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_8 = (*(&kernelContext_0)->ss_0)[7U * _S26 + kw_6];
                                        lo_0[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S26 + kw_6], _S151, lo_0[7U]);
                                        hi_0[7U] = fma(pj_8, _S152, hi_0[7U]);
                                        _S63 = int(7);
                                        break;
                                    }
                                    if(_S63 != int(7))
                                    {
                                        _S62 = _S63;
                                        break;
                                    }
                                    _S62 = int(6);
                                    break;
                                }
                                if(_S62 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S77 = int(4);
                            visible_0 = _S14;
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
                    int _S154;
                    int _S155;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_1 >= _S78)
                            {
                                _S75 = int(2);
                                break;
                            }
                            float _S156 = attnLo_0(vw_0[1U]);
                            float _S157 = attnHi_0(vw_0[1U]);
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
                                        float pj_9 = (*(&kernelContext_0)->ss_0)[j_1];
                                        lo_0[0U] = fma((*(&kernelContext_0)->ss_0)[j_1], _S156, lo_0[0U]);
                                        hi_0[0U] = fma(pj_9, _S157, hi_0[0U]);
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
                                        if(1U >= _S15)
                                        {
                                            _S73 = int(5);
                                            break;
                                        }
                                        float pj_10 = (*(&kernelContext_0)->ss_0)[_S26 + j_1];
                                        lo_0[1U] = fma((*(&kernelContext_0)->ss_0)[_S26 + j_1], _S156, lo_0[1U]);
                                        hi_0[1U] = fma(pj_10, _S157, hi_0[1U]);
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
                                        if(2U >= _S15)
                                        {
                                            _S71 = int(5);
                                            break;
                                        }
                                        float pj_11 = (*(&kernelContext_0)->ss_0)[2U * _S26 + j_1];
                                        lo_0[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S26 + j_1], _S156, lo_0[2U]);
                                        hi_0[2U] = fma(pj_11, _S157, hi_0[2U]);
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
                                        if(3U >= _S15)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_12 = (*(&kernelContext_0)->ss_0)[3U * _S26 + j_1];
                                        lo_0[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S26 + j_1], _S156, lo_0[3U]);
                                        hi_0[3U] = fma(pj_12, _S157, hi_0[3U]);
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
                                        if(4U >= _S15)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_13 = (*(&kernelContext_0)->ss_0)[4U * _S26 + j_1];
                                        lo_0[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S26 + j_1], _S156, lo_0[4U]);
                                        hi_0[4U] = fma(pj_13, _S157, hi_0[4U]);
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
                                        if(5U >= _S15)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_14 = (*(&kernelContext_0)->ss_0)[5U * _S26 + j_1];
                                        lo_0[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S26 + j_1], _S156, lo_0[5U]);
                                        hi_0[5U] = fma(pj_14, _S157, hi_0[5U]);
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
                                        if(6U >= _S15)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_15 = (*(&kernelContext_0)->ss_0)[6U * _S26 + j_1];
                                        lo_0[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S26 + j_1], _S156, lo_0[6U]);
                                        hi_0[6U] = fma(pj_15, _S157, hi_0[6U]);
                                        _S63 = int(7);
                                        break;
                                    }
                                    if(_S63 != int(7))
                                    {
                                        _S62 = _S63;
                                        break;
                                    }
                                    _S62 = int(6);
                                    break;
                                }
                                if(_S62 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S15)
                                        {
                                            _S155 = int(5);
                                            break;
                                        }
                                        float pj_16 = (*(&kernelContext_0)->ss_0)[7U * _S26 + j_1];
                                        lo_0[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S26 + j_1], _S156, lo_0[7U]);
                                        hi_0[7U] = fma(pj_16, _S157, hi_0[7U]);
                                        _S155 = int(7);
                                        break;
                                    }
                                    if(_S155 != int(7))
                                    {
                                        _S154 = _S155;
                                        break;
                                    }
                                    _S154 = int(6);
                                    break;
                                }
                                if(_S154 != int(6))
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
                    int _S158;
                    int _S159;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_2 >= _S78)
                            {
                                _S73 = int(2);
                                break;
                            }
                            float _S160 = attnLo_0(vw_0[2U]);
                            float _S161 = attnHi_0(vw_0[2U]);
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
                                        float pj_17 = (*(&kernelContext_0)->ss_0)[j_2];
                                        lo_0[0U] = fma((*(&kernelContext_0)->ss_0)[j_2], _S160, lo_0[0U]);
                                        hi_0[0U] = fma(pj_17, _S161, hi_0[0U]);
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
                                        if(1U >= _S15)
                                        {
                                            _S71 = int(5);
                                            break;
                                        }
                                        float pj_18 = (*(&kernelContext_0)->ss_0)[_S26 + j_2];
                                        lo_0[1U] = fma((*(&kernelContext_0)->ss_0)[_S26 + j_2], _S160, lo_0[1U]);
                                        hi_0[1U] = fma(pj_18, _S161, hi_0[1U]);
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
                                        if(2U >= _S15)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_19 = (*(&kernelContext_0)->ss_0)[2U * _S26 + j_2];
                                        lo_0[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S26 + j_2], _S160, lo_0[2U]);
                                        hi_0[2U] = fma(pj_19, _S161, hi_0[2U]);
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
                                        if(3U >= _S15)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_20 = (*(&kernelContext_0)->ss_0)[3U * _S26 + j_2];
                                        lo_0[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S26 + j_2], _S160, lo_0[3U]);
                                        hi_0[3U] = fma(pj_20, _S161, hi_0[3U]);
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
                                        if(4U >= _S15)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_21 = (*(&kernelContext_0)->ss_0)[4U * _S26 + j_2];
                                        lo_0[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S26 + j_2], _S160, lo_0[4U]);
                                        hi_0[4U] = fma(pj_21, _S161, hi_0[4U]);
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
                                        if(5U >= _S15)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_22 = (*(&kernelContext_0)->ss_0)[5U * _S26 + j_2];
                                        lo_0[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S26 + j_2], _S160, lo_0[5U]);
                                        hi_0[5U] = fma(pj_22, _S161, hi_0[5U]);
                                        _S63 = int(7);
                                        break;
                                    }
                                    if(_S63 != int(7))
                                    {
                                        _S62 = _S63;
                                        break;
                                    }
                                    _S62 = int(6);
                                    break;
                                }
                                if(_S62 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S15)
                                        {
                                            _S155 = int(5);
                                            break;
                                        }
                                        float pj_23 = (*(&kernelContext_0)->ss_0)[6U * _S26 + j_2];
                                        lo_0[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S26 + j_2], _S160, lo_0[6U]);
                                        hi_0[6U] = fma(pj_23, _S161, hi_0[6U]);
                                        _S155 = int(7);
                                        break;
                                    }
                                    if(_S155 != int(7))
                                    {
                                        _S154 = _S155;
                                        break;
                                    }
                                    _S154 = int(6);
                                    break;
                                }
                                if(_S154 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S15)
                                        {
                                            _S159 = int(5);
                                            break;
                                        }
                                        float pj_24 = (*(&kernelContext_0)->ss_0)[7U * _S26 + j_2];
                                        lo_0[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S26 + j_2], _S160, lo_0[7U]);
                                        hi_0[7U] = fma(pj_24, _S161, hi_0[7U]);
                                        _S159 = int(7);
                                        break;
                                    }
                                    if(_S159 != int(7))
                                    {
                                        _S158 = _S159;
                                        break;
                                    }
                                    _S158 = int(6);
                                    break;
                                }
                                if(_S158 != int(6))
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
                    int _S162;
                    int _S163;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_3 >= _S78)
                            {
                                _S71 = int(2);
                                break;
                            }
                            float _S164 = attnLo_0(vw_0[3U]);
                            float _S165 = attnHi_0(vw_0[3U]);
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
                                        float pj_25 = (*(&kernelContext_0)->ss_0)[j_3];
                                        lo_0[0U] = fma((*(&kernelContext_0)->ss_0)[j_3], _S164, lo_0[0U]);
                                        hi_0[0U] = fma(pj_25, _S165, hi_0[0U]);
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
                                        if(1U >= _S15)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_26 = (*(&kernelContext_0)->ss_0)[_S26 + j_3];
                                        lo_0[1U] = fma((*(&kernelContext_0)->ss_0)[_S26 + j_3], _S164, lo_0[1U]);
                                        hi_0[1U] = fma(pj_26, _S165, hi_0[1U]);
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
                                        if(2U >= _S15)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_27 = (*(&kernelContext_0)->ss_0)[2U * _S26 + j_3];
                                        lo_0[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S26 + j_3], _S164, lo_0[2U]);
                                        hi_0[2U] = fma(pj_27, _S165, hi_0[2U]);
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
                                        if(3U >= _S15)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_28 = (*(&kernelContext_0)->ss_0)[3U * _S26 + j_3];
                                        lo_0[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S26 + j_3], _S164, lo_0[3U]);
                                        hi_0[3U] = fma(pj_28, _S165, hi_0[3U]);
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
                                        if(4U >= _S15)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_29 = (*(&kernelContext_0)->ss_0)[4U * _S26 + j_3];
                                        lo_0[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S26 + j_3], _S164, lo_0[4U]);
                                        hi_0[4U] = fma(pj_29, _S165, hi_0[4U]);
                                        _S63 = int(7);
                                        break;
                                    }
                                    if(_S63 != int(7))
                                    {
                                        _S62 = _S63;
                                        break;
                                    }
                                    _S62 = int(6);
                                    break;
                                }
                                if(_S62 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S15)
                                        {
                                            _S155 = int(5);
                                            break;
                                        }
                                        float pj_30 = (*(&kernelContext_0)->ss_0)[5U * _S26 + j_3];
                                        lo_0[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S26 + j_3], _S164, lo_0[5U]);
                                        hi_0[5U] = fma(pj_30, _S165, hi_0[5U]);
                                        _S155 = int(7);
                                        break;
                                    }
                                    if(_S155 != int(7))
                                    {
                                        _S154 = _S155;
                                        break;
                                    }
                                    _S154 = int(6);
                                    break;
                                }
                                if(_S154 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S15)
                                        {
                                            _S159 = int(5);
                                            break;
                                        }
                                        float pj_31 = (*(&kernelContext_0)->ss_0)[6U * _S26 + j_3];
                                        lo_0[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S26 + j_3], _S164, lo_0[6U]);
                                        hi_0[6U] = fma(pj_31, _S165, hi_0[6U]);
                                        _S159 = int(7);
                                        break;
                                    }
                                    if(_S159 != int(7))
                                    {
                                        _S158 = _S159;
                                        break;
                                    }
                                    _S158 = int(6);
                                    break;
                                }
                                if(_S158 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S15)
                                        {
                                            _S163 = int(5);
                                            break;
                                        }
                                        float pj_32 = (*(&kernelContext_0)->ss_0)[7U * _S26 + j_3];
                                        lo_0[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S26 + j_3], _S164, lo_0[7U]);
                                        hi_0[7U] = fma(pj_32, _S165, hi_0[7U]);
                                        _S163 = int(7);
                                        break;
                                    }
                                    if(_S163 != int(7))
                                    {
                                        _S162 = _S163;
                                        break;
                                    }
                                    _S162 = int(6);
                                    break;
                                }
                                if(_S162 != int(6))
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
                    int _S166;
                    int _S167;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_4 >= _S78)
                            {
                                _S69 = int(2);
                                break;
                            }
                            float _S168 = attnLo_0(vw_0[4U]);
                            float _S169 = attnHi_0(vw_0[4U]);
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
                                        float pj_33 = (*(&kernelContext_0)->ss_0)[j_4];
                                        lo_0[0U] = fma((*(&kernelContext_0)->ss_0)[j_4], _S168, lo_0[0U]);
                                        hi_0[0U] = fma(pj_33, _S169, hi_0[0U]);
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
                                        if(1U >= _S15)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_34 = (*(&kernelContext_0)->ss_0)[_S26 + j_4];
                                        lo_0[1U] = fma((*(&kernelContext_0)->ss_0)[_S26 + j_4], _S168, lo_0[1U]);
                                        hi_0[1U] = fma(pj_34, _S169, hi_0[1U]);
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
                                        if(2U >= _S15)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_35 = (*(&kernelContext_0)->ss_0)[2U * _S26 + j_4];
                                        lo_0[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S26 + j_4], _S168, lo_0[2U]);
                                        hi_0[2U] = fma(pj_35, _S169, hi_0[2U]);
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
                                        if(3U >= _S15)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_36 = (*(&kernelContext_0)->ss_0)[3U * _S26 + j_4];
                                        lo_0[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S26 + j_4], _S168, lo_0[3U]);
                                        hi_0[3U] = fma(pj_36, _S169, hi_0[3U]);
                                        _S63 = int(7);
                                        break;
                                    }
                                    if(_S63 != int(7))
                                    {
                                        _S62 = _S63;
                                        break;
                                    }
                                    _S62 = int(6);
                                    break;
                                }
                                if(_S62 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S15)
                                        {
                                            _S155 = int(5);
                                            break;
                                        }
                                        float pj_37 = (*(&kernelContext_0)->ss_0)[4U * _S26 + j_4];
                                        lo_0[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S26 + j_4], _S168, lo_0[4U]);
                                        hi_0[4U] = fma(pj_37, _S169, hi_0[4U]);
                                        _S155 = int(7);
                                        break;
                                    }
                                    if(_S155 != int(7))
                                    {
                                        _S154 = _S155;
                                        break;
                                    }
                                    _S154 = int(6);
                                    break;
                                }
                                if(_S154 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S15)
                                        {
                                            _S159 = int(5);
                                            break;
                                        }
                                        float pj_38 = (*(&kernelContext_0)->ss_0)[5U * _S26 + j_4];
                                        lo_0[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S26 + j_4], _S168, lo_0[5U]);
                                        hi_0[5U] = fma(pj_38, _S169, hi_0[5U]);
                                        _S159 = int(7);
                                        break;
                                    }
                                    if(_S159 != int(7))
                                    {
                                        _S158 = _S159;
                                        break;
                                    }
                                    _S158 = int(6);
                                    break;
                                }
                                if(_S158 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S15)
                                        {
                                            _S163 = int(5);
                                            break;
                                        }
                                        float pj_39 = (*(&kernelContext_0)->ss_0)[6U * _S26 + j_4];
                                        lo_0[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S26 + j_4], _S168, lo_0[6U]);
                                        hi_0[6U] = fma(pj_39, _S169, hi_0[6U]);
                                        _S163 = int(7);
                                        break;
                                    }
                                    if(_S163 != int(7))
                                    {
                                        _S162 = _S163;
                                        break;
                                    }
                                    _S162 = int(6);
                                    break;
                                }
                                if(_S162 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S15)
                                        {
                                            _S167 = int(5);
                                            break;
                                        }
                                        float pj_40 = (*(&kernelContext_0)->ss_0)[7U * _S26 + j_4];
                                        lo_0[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S26 + j_4], _S168, lo_0[7U]);
                                        hi_0[7U] = fma(pj_40, _S169, hi_0[7U]);
                                        _S167 = int(7);
                                        break;
                                    }
                                    if(_S167 != int(7))
                                    {
                                        _S166 = _S167;
                                        break;
                                    }
                                    _S166 = int(6);
                                    break;
                                }
                                if(_S166 != int(6))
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
                    int _S170;
                    int _S171;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_5 >= _S78)
                            {
                                _S67 = int(2);
                                break;
                            }
                            float _S172 = attnLo_0(vw_0[5U]);
                            float _S173 = attnHi_0(vw_0[5U]);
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
                                        float pj_41 = (*(&kernelContext_0)->ss_0)[j_5];
                                        lo_0[0U] = fma((*(&kernelContext_0)->ss_0)[j_5], _S172, lo_0[0U]);
                                        hi_0[0U] = fma(pj_41, _S173, hi_0[0U]);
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
                                        if(1U >= _S15)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_42 = (*(&kernelContext_0)->ss_0)[_S26 + j_5];
                                        lo_0[1U] = fma((*(&kernelContext_0)->ss_0)[_S26 + j_5], _S172, lo_0[1U]);
                                        hi_0[1U] = fma(pj_42, _S173, hi_0[1U]);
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
                                        if(2U >= _S15)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_43 = (*(&kernelContext_0)->ss_0)[2U * _S26 + j_5];
                                        lo_0[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S26 + j_5], _S172, lo_0[2U]);
                                        hi_0[2U] = fma(pj_43, _S173, hi_0[2U]);
                                        _S63 = int(7);
                                        break;
                                    }
                                    if(_S63 != int(7))
                                    {
                                        _S62 = _S63;
                                        break;
                                    }
                                    _S62 = int(6);
                                    break;
                                }
                                if(_S62 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S15)
                                        {
                                            _S155 = int(5);
                                            break;
                                        }
                                        float pj_44 = (*(&kernelContext_0)->ss_0)[3U * _S26 + j_5];
                                        lo_0[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S26 + j_5], _S172, lo_0[3U]);
                                        hi_0[3U] = fma(pj_44, _S173, hi_0[3U]);
                                        _S155 = int(7);
                                        break;
                                    }
                                    if(_S155 != int(7))
                                    {
                                        _S154 = _S155;
                                        break;
                                    }
                                    _S154 = int(6);
                                    break;
                                }
                                if(_S154 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S15)
                                        {
                                            _S159 = int(5);
                                            break;
                                        }
                                        float pj_45 = (*(&kernelContext_0)->ss_0)[4U * _S26 + j_5];
                                        lo_0[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S26 + j_5], _S172, lo_0[4U]);
                                        hi_0[4U] = fma(pj_45, _S173, hi_0[4U]);
                                        _S159 = int(7);
                                        break;
                                    }
                                    if(_S159 != int(7))
                                    {
                                        _S158 = _S159;
                                        break;
                                    }
                                    _S158 = int(6);
                                    break;
                                }
                                if(_S158 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S15)
                                        {
                                            _S163 = int(5);
                                            break;
                                        }
                                        float pj_46 = (*(&kernelContext_0)->ss_0)[5U * _S26 + j_5];
                                        lo_0[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S26 + j_5], _S172, lo_0[5U]);
                                        hi_0[5U] = fma(pj_46, _S173, hi_0[5U]);
                                        _S163 = int(7);
                                        break;
                                    }
                                    if(_S163 != int(7))
                                    {
                                        _S162 = _S163;
                                        break;
                                    }
                                    _S162 = int(6);
                                    break;
                                }
                                if(_S162 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S15)
                                        {
                                            _S167 = int(5);
                                            break;
                                        }
                                        float pj_47 = (*(&kernelContext_0)->ss_0)[6U * _S26 + j_5];
                                        lo_0[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S26 + j_5], _S172, lo_0[6U]);
                                        hi_0[6U] = fma(pj_47, _S173, hi_0[6U]);
                                        _S167 = int(7);
                                        break;
                                    }
                                    if(_S167 != int(7))
                                    {
                                        _S166 = _S167;
                                        break;
                                    }
                                    _S166 = int(6);
                                    break;
                                }
                                if(_S166 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S15)
                                        {
                                            _S171 = int(5);
                                            break;
                                        }
                                        float pj_48 = (*(&kernelContext_0)->ss_0)[7U * _S26 + j_5];
                                        lo_0[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S26 + j_5], _S172, lo_0[7U]);
                                        hi_0[7U] = fma(pj_48, _S173, hi_0[7U]);
                                        _S171 = int(7);
                                        break;
                                    }
                                    if(_S171 != int(7))
                                    {
                                        _S170 = _S171;
                                        break;
                                    }
                                    _S170 = int(6);
                                    break;
                                }
                                if(_S170 != int(6))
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
                    int _S174;
                    int _S175;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_6 >= _S78)
                            {
                                _S65 = int(2);
                                break;
                            }
                            float _S176 = attnLo_0(vw_0[6U]);
                            float _S177 = attnHi_0(vw_0[6U]);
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
                                        float pj_49 = (*(&kernelContext_0)->ss_0)[j_6];
                                        lo_0[0U] = fma((*(&kernelContext_0)->ss_0)[j_6], _S176, lo_0[0U]);
                                        hi_0[0U] = fma(pj_49, _S177, hi_0[0U]);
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
                                        if(1U >= _S15)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_50 = (*(&kernelContext_0)->ss_0)[_S26 + j_6];
                                        lo_0[1U] = fma((*(&kernelContext_0)->ss_0)[_S26 + j_6], _S176, lo_0[1U]);
                                        hi_0[1U] = fma(pj_50, _S177, hi_0[1U]);
                                        _S63 = int(7);
                                        break;
                                    }
                                    if(_S63 != int(7))
                                    {
                                        _S62 = _S63;
                                        break;
                                    }
                                    _S62 = int(6);
                                    break;
                                }
                                if(_S62 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S15)
                                        {
                                            _S155 = int(5);
                                            break;
                                        }
                                        float pj_51 = (*(&kernelContext_0)->ss_0)[2U * _S26 + j_6];
                                        lo_0[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S26 + j_6], _S176, lo_0[2U]);
                                        hi_0[2U] = fma(pj_51, _S177, hi_0[2U]);
                                        _S155 = int(7);
                                        break;
                                    }
                                    if(_S155 != int(7))
                                    {
                                        _S154 = _S155;
                                        break;
                                    }
                                    _S154 = int(6);
                                    break;
                                }
                                if(_S154 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S15)
                                        {
                                            _S159 = int(5);
                                            break;
                                        }
                                        float pj_52 = (*(&kernelContext_0)->ss_0)[3U * _S26 + j_6];
                                        lo_0[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S26 + j_6], _S176, lo_0[3U]);
                                        hi_0[3U] = fma(pj_52, _S177, hi_0[3U]);
                                        _S159 = int(7);
                                        break;
                                    }
                                    if(_S159 != int(7))
                                    {
                                        _S158 = _S159;
                                        break;
                                    }
                                    _S158 = int(6);
                                    break;
                                }
                                if(_S158 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S15)
                                        {
                                            _S163 = int(5);
                                            break;
                                        }
                                        float pj_53 = (*(&kernelContext_0)->ss_0)[4U * _S26 + j_6];
                                        lo_0[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S26 + j_6], _S176, lo_0[4U]);
                                        hi_0[4U] = fma(pj_53, _S177, hi_0[4U]);
                                        _S163 = int(7);
                                        break;
                                    }
                                    if(_S163 != int(7))
                                    {
                                        _S162 = _S163;
                                        break;
                                    }
                                    _S162 = int(6);
                                    break;
                                }
                                if(_S162 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S15)
                                        {
                                            _S167 = int(5);
                                            break;
                                        }
                                        float pj_54 = (*(&kernelContext_0)->ss_0)[5U * _S26 + j_6];
                                        lo_0[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S26 + j_6], _S176, lo_0[5U]);
                                        hi_0[5U] = fma(pj_54, _S177, hi_0[5U]);
                                        _S167 = int(7);
                                        break;
                                    }
                                    if(_S167 != int(7))
                                    {
                                        _S166 = _S167;
                                        break;
                                    }
                                    _S166 = int(6);
                                    break;
                                }
                                if(_S166 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S15)
                                        {
                                            _S171 = int(5);
                                            break;
                                        }
                                        float pj_55 = (*(&kernelContext_0)->ss_0)[6U * _S26 + j_6];
                                        lo_0[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S26 + j_6], _S176, lo_0[6U]);
                                        hi_0[6U] = fma(pj_55, _S177, hi_0[6U]);
                                        _S171 = int(7);
                                        break;
                                    }
                                    if(_S171 != int(7))
                                    {
                                        _S170 = _S171;
                                        break;
                                    }
                                    _S170 = int(6);
                                    break;
                                }
                                if(_S170 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S15)
                                        {
                                            _S175 = int(5);
                                            break;
                                        }
                                        float pj_56 = (*(&kernelContext_0)->ss_0)[7U * _S26 + j_6];
                                        lo_0[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S26 + j_6], _S176, lo_0[7U]);
                                        hi_0[7U] = fma(pj_56, _S177, hi_0[7U]);
                                        _S175 = int(7);
                                        break;
                                    }
                                    if(_S175 != int(7))
                                    {
                                        _S174 = _S175;
                                        break;
                                    }
                                    _S174 = int(6);
                                    break;
                                }
                                if(_S174 != int(6))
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
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_7 >= _S78)
                            {
                                _S63 = int(2);
                                break;
                            }
                            float _S178 = attnLo_0(vw_0[7U]);
                            float _S179 = attnHi_0(vw_0[7U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_57 = (*(&kernelContext_0)->ss_0)[j_7];
                                        lo_0[0U] = fma((*(&kernelContext_0)->ss_0)[j_7], _S178, lo_0[0U]);
                                        hi_0[0U] = fma(pj_57, _S179, hi_0[0U]);
                                        _S63 = int(7);
                                        break;
                                    }
                                    if(_S63 != int(7))
                                    {
                                        _S62 = _S63;
                                        break;
                                    }
                                    _S62 = int(6);
                                    break;
                                }
                                if(_S62 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S15)
                                        {
                                            _S155 = int(5);
                                            break;
                                        }
                                        float pj_58 = (*(&kernelContext_0)->ss_0)[_S26 + j_7];
                                        lo_0[1U] = fma((*(&kernelContext_0)->ss_0)[_S26 + j_7], _S178, lo_0[1U]);
                                        hi_0[1U] = fma(pj_58, _S179, hi_0[1U]);
                                        _S155 = int(7);
                                        break;
                                    }
                                    if(_S155 != int(7))
                                    {
                                        _S154 = _S155;
                                        break;
                                    }
                                    _S154 = int(6);
                                    break;
                                }
                                if(_S154 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S15)
                                        {
                                            _S159 = int(5);
                                            break;
                                        }
                                        float pj_59 = (*(&kernelContext_0)->ss_0)[2U * _S26 + j_7];
                                        lo_0[2U] = fma((*(&kernelContext_0)->ss_0)[2U * _S26 + j_7], _S178, lo_0[2U]);
                                        hi_0[2U] = fma(pj_59, _S179, hi_0[2U]);
                                        _S159 = int(7);
                                        break;
                                    }
                                    if(_S159 != int(7))
                                    {
                                        _S158 = _S159;
                                        break;
                                    }
                                    _S158 = int(6);
                                    break;
                                }
                                if(_S158 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S15)
                                        {
                                            _S163 = int(5);
                                            break;
                                        }
                                        float pj_60 = (*(&kernelContext_0)->ss_0)[3U * _S26 + j_7];
                                        lo_0[3U] = fma((*(&kernelContext_0)->ss_0)[3U * _S26 + j_7], _S178, lo_0[3U]);
                                        hi_0[3U] = fma(pj_60, _S179, hi_0[3U]);
                                        _S163 = int(7);
                                        break;
                                    }
                                    if(_S163 != int(7))
                                    {
                                        _S162 = _S163;
                                        break;
                                    }
                                    _S162 = int(6);
                                    break;
                                }
                                if(_S162 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S15)
                                        {
                                            _S167 = int(5);
                                            break;
                                        }
                                        float pj_61 = (*(&kernelContext_0)->ss_0)[4U * _S26 + j_7];
                                        lo_0[4U] = fma((*(&kernelContext_0)->ss_0)[4U * _S26 + j_7], _S178, lo_0[4U]);
                                        hi_0[4U] = fma(pj_61, _S179, hi_0[4U]);
                                        _S167 = int(7);
                                        break;
                                    }
                                    if(_S167 != int(7))
                                    {
                                        _S166 = _S167;
                                        break;
                                    }
                                    _S166 = int(6);
                                    break;
                                }
                                if(_S166 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S15)
                                        {
                                            _S171 = int(5);
                                            break;
                                        }
                                        float pj_62 = (*(&kernelContext_0)->ss_0)[5U * _S26 + j_7];
                                        lo_0[5U] = fma((*(&kernelContext_0)->ss_0)[5U * _S26 + j_7], _S178, lo_0[5U]);
                                        hi_0[5U] = fma(pj_62, _S179, hi_0[5U]);
                                        _S171 = int(7);
                                        break;
                                    }
                                    if(_S171 != int(7))
                                    {
                                        _S170 = _S171;
                                        break;
                                    }
                                    _S170 = int(6);
                                    break;
                                }
                                if(_S170 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S15)
                                        {
                                            _S175 = int(5);
                                            break;
                                        }
                                        float pj_63 = (*(&kernelContext_0)->ss_0)[6U * _S26 + j_7];
                                        lo_0[6U] = fma((*(&kernelContext_0)->ss_0)[6U * _S26 + j_7], _S178, lo_0[6U]);
                                        hi_0[6U] = fma(pj_63, _S179, hi_0[6U]);
                                        _S175 = int(7);
                                        break;
                                    }
                                    if(_S175 != int(7))
                                    {
                                        _S174 = _S175;
                                        break;
                                    }
                                    _S174 = int(6);
                                    break;
                                }
                                if(_S174 != int(6))
                                {
                                    break;
                                }
                                int _S180;
                                for(;;)
                                {
                                    int _S181;
                                    for(;;)
                                    {
                                        if(7U >= _S15)
                                        {
                                            _S181 = int(5);
                                            break;
                                        }
                                        float pj_64 = (*(&kernelContext_0)->ss_0)[7U * _S26 + j_7];
                                        lo_0[7U] = fma((*(&kernelContext_0)->ss_0)[7U * _S26 + j_7], _S178, lo_0[7U]);
                                        hi_0[7U] = fma(pj_64, _S179, hi_0[7U]);
                                        _S181 = int(7);
                                        break;
                                    }
                                    if(_S181 != int(7))
                                    {
                                        _S180 = _S181;
                                        break;
                                    }
                                    _S180 = int(6);
                                    break;
                                }
                                if(_S180 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S63 = int(4);
                            break;
                        }
                        if(_S63 != int(4))
                        {
                            _S62 = _S63;
                            break;
                        }
                        _S62 = int(3);
                        break;
                    }
                    if(_S62 != int(3))
                    {
                        break;
                    }
                    break;
                }
                kw_6 = kw_6 + 32U;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        w_2 = w_2 + _S26;
    }
    r_1 = 0U;
    for(;;)
    {
        if(r_1 < _S15)
        {
        }
        else
        {
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(0U == r_1)
        {
            acc_1 = lo_0[0U];
            acc_0 = hi_0[0U];
        }
        else
        {
            acc_1 = 0.0;
            acc_0 = 0.0;
        }
        float b_5;
        if(1U == r_1)
        {
            pj_0 = lo_0[1U];
            b_5 = hi_0[1U];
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
            a_13 = lo_0[2U];
            b_6 = hi_0[2U];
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
            a_14 = lo_0[3U];
            b_7 = hi_0[3U];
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
            a_15 = lo_0[4U];
            b_8 = hi_0[4U];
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
            a_16 = lo_0[5U];
            b_9 = hi_0[5U];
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
            a_17 = lo_0[6U];
            b_10 = hi_0[6U];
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
            a_18 = lo_0[7U];
            b_11 = hi_0[7U];
        }
        else
        {
            a_18 = a_17;
            b_11 = b_10;
        }
        uint _S182 = 2U * _S60;
        uint _S183 = _S61 * 64U + _S182;
        (*(&kernelContext_0)->ss_0)[_S183] = a_18;
        (*(&kernelContext_0)->ss_0)[_S183 + 1U] = b_11;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(_S61 != 0U)
        {
            visible_0 = true;
        }
        else
        {
            visible_0 = _S60 >= _S18;
        }
        if(visible_0)
        {
            r_1 = r_1 + 1U;
            continue;
        }
        uint _S184 = 64U + _S182;
        uint _S185 = 128U + _S182;
        uint _S186 = 192U + _S182;
        float a_19 = (*(&kernelContext_0)->ss_0)[_S182] + (*(&kernelContext_0)->ss_0)[_S184] + (*(&kernelContext_0)->ss_0)[_S185] + (*(&kernelContext_0)->ss_0)[_S186];
        float b_12 = (*(&kernelContext_0)->ss_0)[_S182 + 1U] + (*(&kernelContext_0)->ss_0)[_S184 + 1U] + (*(&kernelContext_0)->ss_0)[_S185 + 1U] + (*(&kernelContext_0)->ss_0)[_S186 + 1U];
        uint _S187 = r_1 / (&kernelContext_0)->p_0->queries_0;
        uint h_1 = _S21 + _S187;
        uint i_2 = r_1 % (&kernelContext_0)->p_0->queries_0;
        uint row_0 = _S16 + h_1 * (&kernelContext_0)->p_0->queries_0 + i_2;
        float a_20;
        float b_13;
        if(((&kernelContext_0)->p_0->splits_1) > 1U)
        {
            uint pr_8 = split_0 * _S17 + row_0;
            uint at_0 = attnAccBase_0((&kernelContext_0)->p_0->splits_1, _S17) + pr_8 * (&kernelContext_0)->p_0->headDim_0 + _S182;
            if(_S60 == 0U)
            {
                uint _S188 = 2U * pr_8;
                float device* _S189 = (&kernelContext_0)->partials_0+_S188;
                bool _S190 = _S24 == 0U;
                if(_S190)
                {
                    a_20 = dg_negative_infinity_0();
                }
                else
                {
                    a_20 = (*(&kernelContext_0)->rowM_0)[r_1];
                }
                *_S189 = a_20;
                float device* _S191 = (&kernelContext_0)->partials_0+(_S188 + 1U);
                if(_S190)
                {
                    b_13 = 0.0;
                }
                else
                {
                    b_13 = (*(&kernelContext_0)->rowL_0)[r_1];
                }
                *_S191 = b_13;
            }
            float device* _S192 = (&kernelContext_0)->partials_0+at_0;
            if(((*(&kernelContext_0)->rowL_0)[r_1]) == 0.0)
            {
                a_20 = 0.0;
            }
            else
            {
                a_20 = a_19;
            }
            *_S192 = a_20;
            float device* _S193 = (&kernelContext_0)->partials_0+(at_0 + 1U);
            if(((*(&kernelContext_0)->rowL_0)[r_1]) == 0.0)
            {
                b_13 = 0.0;
            }
            else
            {
                b_13 = b_12;
            }
            *_S193 = b_13;
            r_1 = r_1 + 1U;
            continue;
        }
        float l_0 = (*(&kernelContext_0)->rowL_0)[r_1];
        bool _S194 = ((*(&kernelContext_0)->rowL_0)[r_1]) == 0.0;
        if(_S194)
        {
            a_20 = 0.0;
        }
        else
        {
            a_20 = a_19 / l_0;
        }
        if(_S194)
        {
            b_13 = 0.0;
        }
        else
        {
            b_13 = b_12 / l_0;
        }
        *((&kernelContext_0)->o_0+(row_0 * (&kernelContext_0)->p_0->headDim_0 + _S182)) = a_20;
        *((&kernelContext_0)->o_0+(row_0 * (&kernelContext_0)->p_0->headDim_0 + _S182 + 1U)) = b_13;
        r_1 = r_1 + 1U;
    }
    return;
}


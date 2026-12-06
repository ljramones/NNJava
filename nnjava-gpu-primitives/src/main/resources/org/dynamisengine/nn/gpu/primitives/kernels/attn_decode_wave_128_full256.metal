#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
constant uint fc_ROW_TIER_0 [[function_constant(0)]];
constant uint ROW_TIER_0 = is_function_constant_defined(fc_ROW_TIER_0) ? fc_ROW_TIER_0 : 8U;
constant uint fc_USE_LENGTHS_0 [[function_constant(1)]];
constant uint USE_LENGTHS_0 = is_function_constant_defined(fc_USE_LENGTHS_0) ? fc_USE_LENGTHS_0 : 1U;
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

constant uint fc_REPRODUCIBLE_MATH_0 [[function_constant(2)]];
constant uint REPRODUCIBLE_MATH_0 = is_function_constant_defined(fc_REPRODUCIBLE_MATH_0) ? fc_REPRODUCIBLE_MATH_0 : 0U;
float jmax_0(float a_0, float b_0)
{
    if(a_0 != a_0)
    {
        return a_0;
    }
    bool _S5;
    if(a_0 == 0.0)
    {
        _S5 = b_0 == 0.0;
    }
    else
    {
        _S5 = false;
    }
    if(_S5)
    {
        _S5 = (as_type<uint>((a_0))) == 2147483648U;
    }
    else
    {
        _S5 = false;
    }
    if(_S5)
    {
        return b_0;
    }
    float _S6;
    if(a_0 >= b_0)
    {
        _S6 = a_0;
    }
    else
    {
        _S6 = b_0;
    }
    return _S6;
}

float jmin_0(float a_1, float b_1)
{
    if(a_1 != a_1)
    {
        return a_1;
    }
    bool _S7;
    if(a_1 == 0.0)
    {
        _S7 = b_1 == 0.0;
    }
    else
    {
        _S7 = false;
    }
    if(_S7)
    {
        _S7 = (as_type<uint>((b_1))) == 2147483648U;
    }
    else
    {
        _S7 = false;
    }
    if(_S7)
    {
        return b_1;
    }
    float _S8;
    if(a_1 <= b_1)
    {
        _S8 = a_1;
    }
    else
    {
        _S8 = b_1;
    }
    return _S8;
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
    float _S9;
    if(REPRODUCIBLE_MATH_0 != 0U)
    {
        _S9 = reproducibleExp_0(x_1);
    }
    else
    {
        _S9 = exp(x_1);
    }
    return _S9;
}

uint attnAccBase_0(uint splits_0, uint rows_0)
{
    return 2U * splits_0 * rows_0;
}

uint qF32ToF16_0(float f_0)
{
    uint x_2 = (as_type<uint>((f_0)));
    uint sign_0 = (x_2 >> 16U) & 32768U;
    uint e_0 = (x_2 >> 23U) & 255U;
    uint mant_0 = x_2 & 8388607U;
    uint h_0;
    if(e_0 == 255U)
    {
        uint _S10 = sign_0 | 31744U;
        if(mant_0 != 0U)
        {
            h_0 = 512U | (mant_0 >> 13U);
        }
        else
        {
            h_0 = 0U;
        }
        return _S10 | h_0;
    }
    int exp_0 = int(e_0) - int(112);
    if(exp_0 >= int(31))
    {
        return sign_0 | 31744U;
    }
    bool _S11;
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
            _S11 = true;
        }
        else
        {
            if(rem_0 == halfway_0)
            {
                _S11 = (h_1 & 1U) != 0U;
            }
            else
            {
                _S11 = false;
            }
        }
        if(_S11)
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
        _S11 = true;
    }
    else
    {
        if(rem_1 == 4096U)
        {
            _S11 = (h_2 & 1U) != 0U;
        }
        else
        {
            _S11 = false;
        }
    }
    if(_S11)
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
    uint threadgroup* waves_0;
    array<float, int(8)> threadgroup* rowM_0;
    array<float, int(8)> threadgroup* rowL_0;
    array<uint, int(512)> threadgroup* qs_0;
    array<float, int(1024)> threadgroup* ss_0;
    array<float, int(8)> threadgroup* rowA_0;
};

void decodePartition_0(uint3 group_0, uint3 local_0, KernelContext_0 thread* kernelContext_0)
{
    bool _S12;
    uint t_0 = local_0.x;
    uint kvHead_0 = group_0.y;
    uint split_0 = group_0.z;
    uint seq_0 = group_0.x;
    uint hpk_0 = kernelContext_0->p_0->heads_0 / kernelContext_0->p_0->kvHeads_0;
    uint _S13 = min(hpk_0 * kernelContext_0->p_0->queries_0, ROW_TIER_0);
    uint keys_1;
    if((kernelContext_0->p_0->batch_0) == 0U)
    {
        keys_1 = kernelContext_0->p_0->keys_0;
    }
    else
    {
        keys_1 = *(kernelContext_0->table_0+2U * seq_0);
    }
    uint r_1;
    if((kernelContext_0->p_0->batch_0) == 0U)
    {
        r_1 = 0U;
    }
    else
    {
        r_1 = 2U * kernelContext_0->p_0->batch_0 + *(kernelContext_0->table_0+(2U * seq_0 + 1U));
    }
    uint _S14 = seq_0 * kernelContext_0->p_0->heads_0 * kernelContext_0->p_0->queries_0;
    uint _S15 = max(kernelContext_0->p_0->batch_0, 1U) * kernelContext_0->p_0->heads_0 * kernelContext_0->p_0->queries_0;
    uint _S16 = kernelContext_0->p_0->headDim_0 / 2U;
    uint _S17 = keys_1 - kernelContext_0->p_0->queries_0;
    uint kStart_0 = split_0 * kernelContext_0->p_0->splitKeys_0;
    uint _S18 = min(keys_1, kStart_0 + kernelContext_0->p_0->splitKeys_0);
    uint _S19 = kvHead_0 * hpk_0;
    uint firstHead_1 = seq_0 * kernelContext_0->p_0->heads_0 + _S19;
    uint kEnd_0;
    if(USE_LENGTHS_0 != 0U)
    {
        uint _S20 = attnKeyEnd_0(kernelContext_0->lens_1, kernelContext_0->p_0->lengthGroup_1, firstHead_1, firstHead_1 + hpk_0 - 1U, _S18);
        kEnd_0 = _S20;
    }
    else
    {
        kEnd_0 = _S18;
    }
    uint _S21;
    if(kEnd_0 > kStart_0)
    {
        _S21 = kEnd_0 - kStart_0;
    }
    else
    {
        _S21 = 0U;
    }
    uint _S22 = 1024U / max(_S13, 1U);
    uint _S23 = max(128U, _S22 / 128U * 128U);
    thread array<uint, int(8)> limit_0;
    uint e_1;
    bool _S24;
    if(USE_LENGTHS_0 != 0U)
    {
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S25 = 0U % kernelContext_0->p_0->queries_0;
            e_1 = _S25 + _S17 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[0U] = e_1;
        if(0U < _S13)
        {
            _S24 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S24 = false;
        }
        if(_S24)
        {
            uint _S26 = limit_0[0U];
            uint _S27 = firstHead_1 / kernelContext_0->p_0->lengthGroup_1;
            limit_0[0U] = min(_S26, *(kernelContext_0->lens_1+_S27));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S28 = 1U % kernelContext_0->p_0->queries_0;
            e_1 = _S28 + _S17 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[1U] = e_1;
        if(1U < _S13)
        {
            _S24 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S24 = false;
        }
        if(_S24)
        {
            uint _S29 = limit_0[1U];
            uint _S30 = 1U / kernelContext_0->p_0->queries_0;
            uint _S31 = (firstHead_1 + _S30) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[1U] = min(_S29, *(kernelContext_0->lens_1+_S31));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S32 = 2U % kernelContext_0->p_0->queries_0;
            e_1 = _S32 + _S17 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[2U] = e_1;
        if(2U < _S13)
        {
            _S24 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S24 = false;
        }
        if(_S24)
        {
            uint _S33 = limit_0[2U];
            uint _S34 = 2U / kernelContext_0->p_0->queries_0;
            uint _S35 = (firstHead_1 + _S34) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[2U] = min(_S33, *(kernelContext_0->lens_1+_S35));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S36 = 3U % kernelContext_0->p_0->queries_0;
            e_1 = _S36 + _S17 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[3U] = e_1;
        if(3U < _S13)
        {
            _S24 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S24 = false;
        }
        if(_S24)
        {
            uint _S37 = limit_0[3U];
            uint _S38 = 3U / kernelContext_0->p_0->queries_0;
            uint _S39 = (firstHead_1 + _S38) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[3U] = min(_S37, *(kernelContext_0->lens_1+_S39));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S40 = 4U % kernelContext_0->p_0->queries_0;
            e_1 = _S40 + _S17 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[4U] = e_1;
        if(4U < _S13)
        {
            _S24 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S24 = false;
        }
        if(_S24)
        {
            uint _S41 = limit_0[4U];
            uint _S42 = 4U / kernelContext_0->p_0->queries_0;
            uint _S43 = (firstHead_1 + _S42) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[4U] = min(_S41, *(kernelContext_0->lens_1+_S43));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S44 = 5U % kernelContext_0->p_0->queries_0;
            e_1 = _S44 + _S17 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[5U] = e_1;
        if(5U < _S13)
        {
            _S24 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S24 = false;
        }
        if(_S24)
        {
            uint _S45 = limit_0[5U];
            uint _S46 = 5U / kernelContext_0->p_0->queries_0;
            uint _S47 = (firstHead_1 + _S46) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[5U] = min(_S45, *(kernelContext_0->lens_1+_S47));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S48 = 6U % kernelContext_0->p_0->queries_0;
            e_1 = _S48 + _S17 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[6U] = e_1;
        if(6U < _S13)
        {
            _S24 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S24 = false;
        }
        if(_S24)
        {
            uint _S49 = limit_0[6U];
            uint _S50 = 6U / kernelContext_0->p_0->queries_0;
            uint _S51 = (firstHead_1 + _S50) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[6U] = min(_S49, *(kernelContext_0->lens_1+_S51));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S52 = 7U % kernelContext_0->p_0->queries_0;
            keys_1 = _S52 + _S17 + 1U;
        }
        limit_0[7U] = keys_1;
        if(7U < _S13)
        {
            _S24 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S24 = false;
        }
        if(_S24)
        {
            uint _S53 = limit_0[7U];
            uint _S54 = 7U / kernelContext_0->p_0->queries_0;
            uint _S55 = (firstHead_1 + _S54) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[7U] = min(_S53, *(kernelContext_0->lens_1+_S55));
        }
    }
    if(t_0 == 0U)
    {
        *kernelContext_0->waves_0 = 0U;
    }
    if(t_0 < 8U)
    {
        (*kernelContext_0->rowM_0)[t_0] = dg_negative_infinity_0();
        (*kernelContext_0->rowL_0)[t_0] = 0.0;
    }
    uint w_2;
    e_1 = t_0;
    for(;;)
    {
        if(e_1 < (ROW_TIER_0 * 64U))
        {
        }
        else
        {
            break;
        }
        uint r_2 = e_1 / 64U;
        uint pr_0 = e_1 % 64U;
        if(r_2 < _S13)
        {
            _S24 = pr_0 < _S16;
        }
        else
        {
            _S24 = false;
        }
        if(_S24)
        {
            uint _S56 = r_2 / kernelContext_0->p_0->queries_0;
            uint h_3 = _S19 + _S56;
            uint i_1 = r_2 % kernelContext_0->p_0->queries_0;
            w_2 = *(kernelContext_0->q_0+((_S14 + h_3 * kernelContext_0->p_0->queries_0 + i_1) * _S16 + pr_0));
        }
        else
        {
            w_2 = 0U;
        }
        (*kernelContext_0->qs_0)[e_1] = w_2;
        e_1 = e_1 + 128U;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint _S57 = simd_sum(1U);
    uint lane_0 = simd_prefix_exclusive_sum(1U);
    bool _S58 = lane_0 == 0U;
    if(_S58)
    {
        uint _S59 = atomic_fetch_add_explicit(((atomic_uint threadgroup*)(kernelContext_0->waves_0)), 1U, memory_order_relaxed);
        w_2 = _S59;
    }
    else
    {
        w_2 = 0U;
    }
    uint _S60 = simd_sum(w_2);
    uint _S61 = t_0 % 64U;
    uint _S62 = t_0 / 64U;
    thread array<float, int(8)> lo_1;
    thread array<float, int(8)> hi_1;
    float w_3;
    float sum_0;
    float m_0;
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
    uint c0_0 = kStart_0;
    for(;;)
    {
        if(c0_0 < kEnd_0)
        {
        }
        else
        {
            break;
        }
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
        int _S78;
        uint kw_0;
        uint kw_1;
        uint kw_2;
        uint kw_3;
        uint kw_4;
        uint kw_5;
        uint p0_0;
        uint j_0 = t_0;
        for(;;)
        {
            if(j_0 < 256U)
            {
            }
            else
            {
                break;
            }
            uint key_0 = c0_0 + j_0;
            if((kernelContext_0->p_0->pageSize_0) == 0U)
            {
                keys_1 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + key_0) * _S16;
            }
            else
            {
                uint _S79 = key_0 / kernelContext_0->p_0->pageSize_0;
                uint _S80 = (*(kernelContext_0->table_0+(r_1 + _S79)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                uint _S81 = key_0 % kernelContext_0->p_0->pageSize_0;
                keys_1 = (_S80 + _S81) * _S16;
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
                if(p0_0 < 64U)
                {
                }
                else
                {
                    break;
                }
                if(p0_0 < _S16)
                {
                    kw_5 = *(kernelContext_0->k_1+(keys_1 + p0_0));
                }
                else
                {
                    kw_5 = 0U;
                }
                float _S82 = attnLo_0(kw_5);
                float _S83 = attnHi_0(kw_5);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[p0_0]), _S83, fma(attnLo_0((*kernelContext_0->qs_0)[p0_0]), _S82, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + p0_0]), _S83, fma(attnLo_0((*kernelContext_0->qs_0)[64U + p0_0]), _S82, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + p0_0]), _S83, fma(attnLo_0((*kernelContext_0->qs_0)[128U + p0_0]), _S82, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + p0_0]), _S83, fma(attnLo_0((*kernelContext_0->qs_0)[192U + p0_0]), _S82, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + p0_0]), _S83, fma(attnLo_0((*kernelContext_0->qs_0)[256U + p0_0]), _S82, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + p0_0]), _S83, fma(attnLo_0((*kernelContext_0->qs_0)[320U + p0_0]), _S82, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + p0_0]), _S83, fma(attnLo_0((*kernelContext_0->qs_0)[384U + p0_0]), _S82, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + p0_0]), _S83, fma(attnLo_0((*kernelContext_0->qs_0)[448U + p0_0]), _S82, s_0[7U]));
                }
                uint pr_1 = p0_0 + 1U;
                if(pr_1 < _S16)
                {
                    kw_4 = *(kernelContext_0->k_1+(keys_1 + pr_1));
                }
                else
                {
                    kw_4 = 0U;
                }
                float _S84 = attnLo_0(kw_4);
                float _S85 = attnHi_0(kw_4);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_1]), _S85, fma(attnLo_0((*kernelContext_0->qs_0)[pr_1]), _S84, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_1]), _S85, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_1]), _S84, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_1]), _S85, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_1]), _S84, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_1]), _S85, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_1]), _S84, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_1]), _S85, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_1]), _S84, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_1]), _S85, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_1]), _S84, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_1]), _S85, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_1]), _S84, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_1]), _S85, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_1]), _S84, s_0[7U]));
                }
                uint pr_2 = p0_0 + 2U;
                if(pr_2 < _S16)
                {
                    kw_3 = *(kernelContext_0->k_1+(keys_1 + pr_2));
                }
                else
                {
                    kw_3 = 0U;
                }
                float _S86 = attnLo_0(kw_3);
                float _S87 = attnHi_0(kw_3);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_2]), _S87, fma(attnLo_0((*kernelContext_0->qs_0)[pr_2]), _S86, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_2]), _S87, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_2]), _S86, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_2]), _S87, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_2]), _S86, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_2]), _S87, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_2]), _S86, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_2]), _S87, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_2]), _S86, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_2]), _S87, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_2]), _S86, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_2]), _S87, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_2]), _S86, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_2]), _S87, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_2]), _S86, s_0[7U]));
                }
                uint pr_3 = p0_0 + 3U;
                if(pr_3 < _S16)
                {
                    kw_2 = *(kernelContext_0->k_1+(keys_1 + pr_3));
                }
                else
                {
                    kw_2 = 0U;
                }
                float _S88 = attnLo_0(kw_2);
                float _S89 = attnHi_0(kw_2);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_3]), _S89, fma(attnLo_0((*kernelContext_0->qs_0)[pr_3]), _S88, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_3]), _S89, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_3]), _S88, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_3]), _S89, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_3]), _S88, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_3]), _S89, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_3]), _S88, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_3]), _S89, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_3]), _S88, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_3]), _S89, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_3]), _S88, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_3]), _S89, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_3]), _S88, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_3]), _S89, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_3]), _S88, s_0[7U]));
                }
                uint pr_4 = p0_0 + 4U;
                if(pr_4 < _S16)
                {
                    kw_1 = *(kernelContext_0->k_1+(keys_1 + pr_4));
                }
                else
                {
                    kw_1 = 0U;
                }
                float _S90 = attnLo_0(kw_1);
                float _S91 = attnHi_0(kw_1);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_4]), _S91, fma(attnLo_0((*kernelContext_0->qs_0)[pr_4]), _S90, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_4]), _S91, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_4]), _S90, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_4]), _S91, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_4]), _S90, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_4]), _S91, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_4]), _S90, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_4]), _S91, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_4]), _S90, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_4]), _S91, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_4]), _S90, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_4]), _S91, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_4]), _S90, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_4]), _S91, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_4]), _S90, s_0[7U]));
                }
                uint pr_5 = p0_0 + 5U;
                if(pr_5 < _S16)
                {
                    kw_0 = *(kernelContext_0->k_1+(keys_1 + pr_5));
                }
                else
                {
                    kw_0 = 0U;
                }
                float _S92 = attnLo_0(kw_0);
                float _S93 = attnHi_0(kw_0);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_5]), _S93, fma(attnLo_0((*kernelContext_0->qs_0)[pr_5]), _S92, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_5]), _S93, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_5]), _S92, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_5]), _S93, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_5]), _S92, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_5]), _S93, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_5]), _S92, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_5]), _S93, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_5]), _S92, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_5]), _S93, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_5]), _S92, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_5]), _S93, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_5]), _S92, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_5]), _S93, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_5]), _S92, s_0[7U]));
                }
                uint pr_6 = p0_0 + 6U;
                uint kw_6;
                if(pr_6 < _S16)
                {
                    kw_6 = *(kernelContext_0->k_1+(keys_1 + pr_6));
                }
                else
                {
                    kw_6 = 0U;
                }
                float _S94 = attnLo_0(kw_6);
                float _S95 = attnHi_0(kw_6);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_6]), _S95, fma(attnLo_0((*kernelContext_0->qs_0)[pr_6]), _S94, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_6]), _S95, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_6]), _S94, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_6]), _S95, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_6]), _S94, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_6]), _S95, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_6]), _S94, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_6]), _S95, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_6]), _S94, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_6]), _S95, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_6]), _S94, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_6]), _S95, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_6]), _S94, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_6]), _S95, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_6]), _S94, s_0[7U]));
                }
                uint pr_7 = p0_0 + 7U;
                uint kw_7;
                if(pr_7 < _S16)
                {
                    kw_7 = *(kernelContext_0->k_1+(keys_1 + pr_7));
                }
                else
                {
                    kw_7 = 0U;
                }
                float _S96 = attnLo_0(kw_7);
                float _S97 = attnHi_0(kw_7);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_7]), _S97, fma(attnLo_0((*kernelContext_0->qs_0)[pr_7]), _S96, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_7]), _S97, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_7]), _S96, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_7]), _S97, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_7]), _S96, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_7]), _S97, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_7]), _S96, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_7]), _S97, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_7]), _S96, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_7]), _S97, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_7]), _S96, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_7]), _S97, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_7]), _S96, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_7]), _S97, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_7]), _S96, s_0[7U]));
                }
                p0_0 = p0_0 + 8U;
            }
            for(;;)
            {
                for(;;)
                {
                    for(;;)
                    {
                        if(0U >= _S13)
                        {
                            _S78 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                        }
                        else
                        {
                            if((kernelContext_0->p_0->causal_0) == 0U)
                            {
                            }
                            else
                            {
                                uint _S98 = 0U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[j_0] = s_0[0U] * kernelContext_0->p_0->scale_0;
                        _S78 = int(4);
                        break;
                    }
                    if(_S78 != int(4))
                    {
                        _S77 = _S78;
                        break;
                    }
                    _S77 = int(3);
                    break;
                }
                if(_S77 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(1U >= _S13)
                        {
                            _S76 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                        }
                        else
                        {
                            if((kernelContext_0->p_0->causal_0) == 0U)
                            {
                            }
                            else
                            {
                                uint _S99 = 1U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[_S23 + j_0] = s_0[1U] * kernelContext_0->p_0->scale_0;
                        _S76 = int(4);
                        break;
                    }
                    if(_S76 != int(4))
                    {
                        _S75 = _S76;
                        break;
                    }
                    _S75 = int(3);
                    break;
                }
                if(_S75 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(2U >= _S13)
                        {
                            _S74 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                        }
                        else
                        {
                            if((kernelContext_0->p_0->causal_0) == 0U)
                            {
                            }
                            else
                            {
                                uint _S100 = 2U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[2U * _S23 + j_0] = s_0[2U] * kernelContext_0->p_0->scale_0;
                        _S74 = int(4);
                        break;
                    }
                    if(_S74 != int(4))
                    {
                        _S73 = _S74;
                        break;
                    }
                    _S73 = int(3);
                    break;
                }
                if(_S73 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(3U >= _S13)
                        {
                            _S72 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                        }
                        else
                        {
                            if((kernelContext_0->p_0->causal_0) == 0U)
                            {
                            }
                            else
                            {
                                uint _S101 = 3U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[3U * _S23 + j_0] = s_0[3U] * kernelContext_0->p_0->scale_0;
                        _S72 = int(4);
                        break;
                    }
                    if(_S72 != int(4))
                    {
                        _S71 = _S72;
                        break;
                    }
                    _S71 = int(3);
                    break;
                }
                if(_S71 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(4U >= _S13)
                        {
                            _S70 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                        }
                        else
                        {
                            if((kernelContext_0->p_0->causal_0) == 0U)
                            {
                            }
                            else
                            {
                                uint _S102 = 4U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[4U * _S23 + j_0] = s_0[4U] * kernelContext_0->p_0->scale_0;
                        _S70 = int(4);
                        break;
                    }
                    if(_S70 != int(4))
                    {
                        _S69 = _S70;
                        break;
                    }
                    _S69 = int(3);
                    break;
                }
                if(_S69 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(5U >= _S13)
                        {
                            _S68 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                        }
                        else
                        {
                            if((kernelContext_0->p_0->causal_0) == 0U)
                            {
                            }
                            else
                            {
                                uint _S103 = 5U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[5U * _S23 + j_0] = s_0[5U] * kernelContext_0->p_0->scale_0;
                        _S68 = int(4);
                        break;
                    }
                    if(_S68 != int(4))
                    {
                        _S67 = _S68;
                        break;
                    }
                    _S67 = int(3);
                    break;
                }
                if(_S67 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(6U >= _S13)
                        {
                            _S66 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                        }
                        else
                        {
                            if((kernelContext_0->p_0->causal_0) == 0U)
                            {
                            }
                            else
                            {
                                uint _S104 = 6U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[6U * _S23 + j_0] = s_0[6U] * kernelContext_0->p_0->scale_0;
                        _S66 = int(4);
                        break;
                    }
                    if(_S66 != int(4))
                    {
                        _S65 = _S66;
                        break;
                    }
                    _S65 = int(3);
                    break;
                }
                if(_S65 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(7U >= _S13)
                        {
                            _S64 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                        }
                        else
                        {
                            if((kernelContext_0->p_0->causal_0) == 0U)
                            {
                            }
                            else
                            {
                                uint _S105 = 7U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[7U * _S23 + j_0] = s_0[7U] * kernelContext_0->p_0->scale_0;
                        _S64 = int(4);
                        break;
                    }
                    if(_S64 != int(4))
                    {
                        _S63 = _S64;
                        break;
                    }
                    _S63 = int(3);
                    break;
                }
                if(_S63 != int(3))
                {
                    break;
                }
                break;
            }
            j_0 = j_0 + 128U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p0_0 = _S60;
        for(;;)
        {
            if(p0_0 < _S13)
            {
            }
            else
            {
                break;
            }
            float _S106 = dg_negative_infinity_0();
            kw_5 = lane_0;
            m_0 = _S106;
            for(;;)
            {
                if(kw_5 < 256U)
                {
                }
                else
                {
                    break;
                }
                float _S107 = max(m_0, (*kernelContext_0->ss_0)[p0_0 * _S23 + kw_5]);
                kw_5 = kw_5 + _S57;
                m_0 = _S107;
            }
            float m_1 = simd_max(m_0);
            float mOld_0 = (*kernelContext_0->rowM_0)[p0_0];
            float _S108 = max((*kernelContext_0->rowM_0)[p0_0], m_1);
            kw_4 = lane_0;
            sum_0 = 0.0;
            for(;;)
            {
                if(kw_4 < 256U)
                {
                }
                else
                {
                    break;
                }
                float sv_0 = (*kernelContext_0->ss_0)[p0_0 * _S23 + kw_4];
                if(((*kernelContext_0->ss_0)[p0_0 * _S23 + kw_4]) == _S106)
                {
                    w_3 = 0.0;
                }
                else
                {
                    w_3 = attentionExp_0(sv_0 - _S108);
                }
                (*kernelContext_0->ss_0)[p0_0 * _S23 + kw_4] = w_3;
                float sum_1 = sum_0 + w_3;
                kw_4 = kw_4 + _S57;
                sum_0 = sum_1;
            }
            float sum_2 = simd_sum(sum_0);
            if(mOld_0 == _S106)
            {
                w_3 = 0.0;
            }
            else
            {
                w_3 = attentionExp_0(mOld_0 - _S108);
            }
            if(_S58)
            {
                (*kernelContext_0->rowA_0)[p0_0] = w_3;
                (*kernelContext_0->rowL_0)[p0_0] = (*kernelContext_0->rowL_0)[p0_0] * w_3 + sum_2;
                (*kernelContext_0->rowM_0)[p0_0] = _S108;
            }
            p0_0 = p0_0 + *kernelContext_0->waves_0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(0U < _S13)
        {
            float a_2 = (*kernelContext_0->rowA_0)[0U];
            lo_1[0U] = lo_1[0U] * (*kernelContext_0->rowA_0)[0U];
            hi_1[0U] = hi_1[0U] * a_2;
        }
        if(1U < _S13)
        {
            float a_3 = (*kernelContext_0->rowA_0)[1U];
            lo_1[1U] = lo_1[1U] * (*kernelContext_0->rowA_0)[1U];
            hi_1[1U] = hi_1[1U] * a_3;
        }
        if(2U < _S13)
        {
            float a_4 = (*kernelContext_0->rowA_0)[2U];
            lo_1[2U] = lo_1[2U] * (*kernelContext_0->rowA_0)[2U];
            hi_1[2U] = hi_1[2U] * a_4;
        }
        if(3U < _S13)
        {
            float a_5 = (*kernelContext_0->rowA_0)[3U];
            lo_1[3U] = lo_1[3U] * (*kernelContext_0->rowA_0)[3U];
            hi_1[3U] = hi_1[3U] * a_5;
        }
        if(4U < _S13)
        {
            float a_6 = (*kernelContext_0->rowA_0)[4U];
            lo_1[4U] = lo_1[4U] * (*kernelContext_0->rowA_0)[4U];
            hi_1[4U] = hi_1[4U] * a_6;
        }
        if(5U < _S13)
        {
            float a_7 = (*kernelContext_0->rowA_0)[5U];
            lo_1[5U] = lo_1[5U] * (*kernelContext_0->rowA_0)[5U];
            hi_1[5U] = hi_1[5U] * a_7;
        }
        if(6U < _S13)
        {
            float a_8 = (*kernelContext_0->rowA_0)[6U];
            lo_1[6U] = lo_1[6U] * (*kernelContext_0->rowA_0)[6U];
            hi_1[6U] = hi_1[6U] * a_8;
        }
        if(7U < _S13)
        {
            float a_9 = (*kernelContext_0->rowA_0)[7U];
            lo_1[7U] = lo_1[7U] * (*kernelContext_0->rowA_0)[7U];
            hi_1[7U] = hi_1[7U] * a_9;
        }
        if(_S61 < _S16)
        {
            kw_5 = _S62;
            for(;;)
            {
                if(kw_5 < 256U)
                {
                }
                else
                {
                    break;
                }
                thread array<uint, int(8)> vw_0;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    keys_1 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + kw_5)) * _S16 + _S61;
                }
                else
                {
                    uint _S109 = c0_0 + kw_5;
                    uint _S110 = _S109 / kernelContext_0->p_0->pageSize_0;
                    uint _S111 = (*(kernelContext_0->table_0+(r_1 + _S110)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S112 = _S109 % kernelContext_0->p_0->pageSize_0;
                    keys_1 = (_S111 + _S112) * _S16 + _S61;
                }
                uint _S113 = *(kernelContext_0->v_0+keys_1);
                vw_0[0U] = _S113;
                uint j_1 = kw_5 + 2U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    e_1 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_1)) * _S16 + _S61;
                }
                else
                {
                    uint _S114 = c0_0 + j_1;
                    uint _S115 = _S114 / kernelContext_0->p_0->pageSize_0;
                    uint _S116 = (*(kernelContext_0->table_0+(r_1 + _S115)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S117 = _S114 % kernelContext_0->p_0->pageSize_0;
                    e_1 = (_S116 + _S117) * _S16 + _S61;
                }
                uint _S118 = *(kernelContext_0->v_0+e_1);
                vw_0[1U] = _S118;
                uint j_2 = kw_5 + 4U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    w_2 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_2)) * _S16 + _S61;
                }
                else
                {
                    uint _S119 = c0_0 + j_2;
                    uint _S120 = _S119 / kernelContext_0->p_0->pageSize_0;
                    uint _S121 = (*(kernelContext_0->table_0+(r_1 + _S120)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S122 = _S119 % kernelContext_0->p_0->pageSize_0;
                    w_2 = (_S121 + _S122) * _S16 + _S61;
                }
                uint _S123 = *(kernelContext_0->v_0+w_2);
                vw_0[2U] = _S123;
                uint j_3 = kw_5 + 6U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    kw_4 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_3)) * _S16 + _S61;
                }
                else
                {
                    uint _S124 = c0_0 + j_3;
                    uint _S125 = _S124 / kernelContext_0->p_0->pageSize_0;
                    uint _S126 = (*(kernelContext_0->table_0+(r_1 + _S125)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S127 = _S124 % kernelContext_0->p_0->pageSize_0;
                    kw_4 = (_S126 + _S127) * _S16 + _S61;
                }
                uint _S128 = *(kernelContext_0->v_0+kw_4);
                vw_0[3U] = _S128;
                uint j_4 = kw_5 + 8U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    kw_3 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_4)) * _S16 + _S61;
                }
                else
                {
                    uint _S129 = c0_0 + j_4;
                    uint _S130 = _S129 / kernelContext_0->p_0->pageSize_0;
                    uint _S131 = (*(kernelContext_0->table_0+(r_1 + _S130)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S132 = _S129 % kernelContext_0->p_0->pageSize_0;
                    kw_3 = (_S131 + _S132) * _S16 + _S61;
                }
                uint _S133 = *(kernelContext_0->v_0+kw_3);
                vw_0[4U] = _S133;
                uint j_5 = kw_5 + 10U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    kw_2 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_5)) * _S16 + _S61;
                }
                else
                {
                    uint _S134 = c0_0 + j_5;
                    uint _S135 = _S134 / kernelContext_0->p_0->pageSize_0;
                    uint _S136 = (*(kernelContext_0->table_0+(r_1 + _S135)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S137 = _S134 % kernelContext_0->p_0->pageSize_0;
                    kw_2 = (_S136 + _S137) * _S16 + _S61;
                }
                uint _S138 = *(kernelContext_0->v_0+kw_2);
                vw_0[5U] = _S138;
                uint j_6 = kw_5 + 12U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    kw_1 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_6)) * _S16 + _S61;
                }
                else
                {
                    uint _S139 = c0_0 + j_6;
                    uint _S140 = _S139 / kernelContext_0->p_0->pageSize_0;
                    uint _S141 = (*(kernelContext_0->table_0+(r_1 + _S140)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S142 = _S139 % kernelContext_0->p_0->pageSize_0;
                    kw_1 = (_S141 + _S142) * _S16 + _S61;
                }
                uint _S143 = *(kernelContext_0->v_0+kw_1);
                vw_0[6U] = _S143;
                uint j_7 = kw_5 + 14U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    kw_0 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_7)) * _S16 + _S61;
                }
                else
                {
                    uint _S144 = c0_0 + j_7;
                    uint _S145 = _S144 / kernelContext_0->p_0->pageSize_0;
                    uint _S146 = (*(kernelContext_0->table_0+(r_1 + _S145)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S147 = _S144 % kernelContext_0->p_0->pageSize_0;
                    kw_0 = (_S146 + _S147) * _S16 + _S61;
                }
                uint _S148 = *(kernelContext_0->v_0+kw_0);
                vw_0[7U] = _S148;
                for(;;)
                {
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S149 = attnLo_0(vw_0[0U]);
                            float _S150 = attnHi_0(vw_0[0U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        bool _S151 = 0U >= _S13;
                                        _S12 = _S151;
                                        if(_S151)
                                        {
                                            _S78 = int(5);
                                            break;
                                        }
                                        float pj_0 = (*kernelContext_0->ss_0)[kw_5];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[kw_5], _S149, lo_1[0U]);
                                        hi_1[0U] = fma(pj_0, _S150, hi_1[0U]);
                                        _S78 = int(7);
                                        break;
                                    }
                                    if(_S78 != int(7))
                                    {
                                        _S77 = _S78;
                                        break;
                                    }
                                    _S77 = int(6);
                                    break;
                                }
                                if(_S77 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S13)
                                        {
                                            _S76 = int(5);
                                            break;
                                        }
                                        float pj_1 = (*kernelContext_0->ss_0)[_S23 + kw_5];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S23 + kw_5], _S149, lo_1[1U]);
                                        hi_1[1U] = fma(pj_1, _S150, hi_1[1U]);
                                        _S76 = int(7);
                                        break;
                                    }
                                    if(_S76 != int(7))
                                    {
                                        _S75 = _S76;
                                        break;
                                    }
                                    _S75 = int(6);
                                    break;
                                }
                                if(_S75 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S13)
                                        {
                                            _S74 = int(5);
                                            break;
                                        }
                                        float pj_2 = (*kernelContext_0->ss_0)[2U * _S23 + kw_5];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S23 + kw_5], _S149, lo_1[2U]);
                                        hi_1[2U] = fma(pj_2, _S150, hi_1[2U]);
                                        _S74 = int(7);
                                        break;
                                    }
                                    if(_S74 != int(7))
                                    {
                                        _S73 = _S74;
                                        break;
                                    }
                                    _S73 = int(6);
                                    break;
                                }
                                if(_S73 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S13)
                                        {
                                            _S72 = int(5);
                                            break;
                                        }
                                        float pj_3 = (*kernelContext_0->ss_0)[3U * _S23 + kw_5];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S23 + kw_5], _S149, lo_1[3U]);
                                        hi_1[3U] = fma(pj_3, _S150, hi_1[3U]);
                                        _S72 = int(7);
                                        break;
                                    }
                                    if(_S72 != int(7))
                                    {
                                        _S71 = _S72;
                                        break;
                                    }
                                    _S71 = int(6);
                                    break;
                                }
                                if(_S71 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S13)
                                        {
                                            _S70 = int(5);
                                            break;
                                        }
                                        float pj_4 = (*kernelContext_0->ss_0)[4U * _S23 + kw_5];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S23 + kw_5], _S149, lo_1[4U]);
                                        hi_1[4U] = fma(pj_4, _S150, hi_1[4U]);
                                        _S70 = int(7);
                                        break;
                                    }
                                    if(_S70 != int(7))
                                    {
                                        _S69 = _S70;
                                        break;
                                    }
                                    _S69 = int(6);
                                    break;
                                }
                                if(_S69 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S13)
                                        {
                                            _S68 = int(5);
                                            break;
                                        }
                                        float pj_5 = (*kernelContext_0->ss_0)[5U * _S23 + kw_5];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S23 + kw_5], _S149, lo_1[5U]);
                                        hi_1[5U] = fma(pj_5, _S150, hi_1[5U]);
                                        _S68 = int(7);
                                        break;
                                    }
                                    if(_S68 != int(7))
                                    {
                                        _S67 = _S68;
                                        break;
                                    }
                                    _S67 = int(6);
                                    break;
                                }
                                if(_S67 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S13)
                                        {
                                            _S66 = int(5);
                                            break;
                                        }
                                        float pj_6 = (*kernelContext_0->ss_0)[6U * _S23 + kw_5];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S23 + kw_5], _S149, lo_1[6U]);
                                        hi_1[6U] = fma(pj_6, _S150, hi_1[6U]);
                                        _S66 = int(7);
                                        break;
                                    }
                                    if(_S66 != int(7))
                                    {
                                        _S65 = _S66;
                                        break;
                                    }
                                    _S65 = int(6);
                                    break;
                                }
                                if(_S65 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S13)
                                        {
                                            _S64 = int(5);
                                            break;
                                        }
                                        float pj_7 = (*kernelContext_0->ss_0)[7U * _S23 + kw_5];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S23 + kw_5], _S149, lo_1[7U]);
                                        hi_1[7U] = fma(pj_7, _S150, hi_1[7U]);
                                        _S64 = int(7);
                                        break;
                                    }
                                    if(_S64 != int(7))
                                    {
                                        _S63 = _S64;
                                        break;
                                    }
                                    _S63 = int(6);
                                    break;
                                }
                                if(_S63 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            break;
                        }
                        break;
                    }
                    int _S152;
                    int _S153;
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S154 = attnLo_0(vw_0[1U]);
                            float _S155 = attnHi_0(vw_0[1U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S12)
                                        {
                                            _S76 = int(5);
                                            break;
                                        }
                                        float pj_8 = (*kernelContext_0->ss_0)[j_1];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_1], _S154, lo_1[0U]);
                                        hi_1[0U] = fma(pj_8, _S155, hi_1[0U]);
                                        _S76 = int(7);
                                        break;
                                    }
                                    if(_S76 != int(7))
                                    {
                                        _S75 = _S76;
                                        break;
                                    }
                                    _S75 = int(6);
                                    break;
                                }
                                if(_S75 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S13)
                                        {
                                            _S74 = int(5);
                                            break;
                                        }
                                        float pj_9 = (*kernelContext_0->ss_0)[_S23 + j_1];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S23 + j_1], _S154, lo_1[1U]);
                                        hi_1[1U] = fma(pj_9, _S155, hi_1[1U]);
                                        _S74 = int(7);
                                        break;
                                    }
                                    if(_S74 != int(7))
                                    {
                                        _S73 = _S74;
                                        break;
                                    }
                                    _S73 = int(6);
                                    break;
                                }
                                if(_S73 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S13)
                                        {
                                            _S72 = int(5);
                                            break;
                                        }
                                        float pj_10 = (*kernelContext_0->ss_0)[2U * _S23 + j_1];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S23 + j_1], _S154, lo_1[2U]);
                                        hi_1[2U] = fma(pj_10, _S155, hi_1[2U]);
                                        _S72 = int(7);
                                        break;
                                    }
                                    if(_S72 != int(7))
                                    {
                                        _S71 = _S72;
                                        break;
                                    }
                                    _S71 = int(6);
                                    break;
                                }
                                if(_S71 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S13)
                                        {
                                            _S70 = int(5);
                                            break;
                                        }
                                        float pj_11 = (*kernelContext_0->ss_0)[3U * _S23 + j_1];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S23 + j_1], _S154, lo_1[3U]);
                                        hi_1[3U] = fma(pj_11, _S155, hi_1[3U]);
                                        _S70 = int(7);
                                        break;
                                    }
                                    if(_S70 != int(7))
                                    {
                                        _S69 = _S70;
                                        break;
                                    }
                                    _S69 = int(6);
                                    break;
                                }
                                if(_S69 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S13)
                                        {
                                            _S68 = int(5);
                                            break;
                                        }
                                        float pj_12 = (*kernelContext_0->ss_0)[4U * _S23 + j_1];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S23 + j_1], _S154, lo_1[4U]);
                                        hi_1[4U] = fma(pj_12, _S155, hi_1[4U]);
                                        _S68 = int(7);
                                        break;
                                    }
                                    if(_S68 != int(7))
                                    {
                                        _S67 = _S68;
                                        break;
                                    }
                                    _S67 = int(6);
                                    break;
                                }
                                if(_S67 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S13)
                                        {
                                            _S66 = int(5);
                                            break;
                                        }
                                        float pj_13 = (*kernelContext_0->ss_0)[5U * _S23 + j_1];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S23 + j_1], _S154, lo_1[5U]);
                                        hi_1[5U] = fma(pj_13, _S155, hi_1[5U]);
                                        _S66 = int(7);
                                        break;
                                    }
                                    if(_S66 != int(7))
                                    {
                                        _S65 = _S66;
                                        break;
                                    }
                                    _S65 = int(6);
                                    break;
                                }
                                if(_S65 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S13)
                                        {
                                            _S64 = int(5);
                                            break;
                                        }
                                        float pj_14 = (*kernelContext_0->ss_0)[6U * _S23 + j_1];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S23 + j_1], _S154, lo_1[6U]);
                                        hi_1[6U] = fma(pj_14, _S155, hi_1[6U]);
                                        _S64 = int(7);
                                        break;
                                    }
                                    if(_S64 != int(7))
                                    {
                                        _S63 = _S64;
                                        break;
                                    }
                                    _S63 = int(6);
                                    break;
                                }
                                if(_S63 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S13)
                                        {
                                            _S153 = int(5);
                                            break;
                                        }
                                        float pj_15 = (*kernelContext_0->ss_0)[7U * _S23 + j_1];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S23 + j_1], _S154, lo_1[7U]);
                                        hi_1[7U] = fma(pj_15, _S155, hi_1[7U]);
                                        _S153 = int(7);
                                        break;
                                    }
                                    if(_S153 != int(7))
                                    {
                                        _S152 = _S153;
                                        break;
                                    }
                                    _S152 = int(6);
                                    break;
                                }
                                if(_S152 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            break;
                        }
                        break;
                    }
                    int _S156;
                    int _S157;
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S158 = attnLo_0(vw_0[2U]);
                            float _S159 = attnHi_0(vw_0[2U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S12)
                                        {
                                            _S74 = int(5);
                                            break;
                                        }
                                        float pj_16 = (*kernelContext_0->ss_0)[j_2];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_2], _S158, lo_1[0U]);
                                        hi_1[0U] = fma(pj_16, _S159, hi_1[0U]);
                                        _S74 = int(7);
                                        break;
                                    }
                                    if(_S74 != int(7))
                                    {
                                        _S73 = _S74;
                                        break;
                                    }
                                    _S73 = int(6);
                                    break;
                                }
                                if(_S73 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S13)
                                        {
                                            _S72 = int(5);
                                            break;
                                        }
                                        float pj_17 = (*kernelContext_0->ss_0)[_S23 + j_2];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S23 + j_2], _S158, lo_1[1U]);
                                        hi_1[1U] = fma(pj_17, _S159, hi_1[1U]);
                                        _S72 = int(7);
                                        break;
                                    }
                                    if(_S72 != int(7))
                                    {
                                        _S71 = _S72;
                                        break;
                                    }
                                    _S71 = int(6);
                                    break;
                                }
                                if(_S71 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S13)
                                        {
                                            _S70 = int(5);
                                            break;
                                        }
                                        float pj_18 = (*kernelContext_0->ss_0)[2U * _S23 + j_2];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S23 + j_2], _S158, lo_1[2U]);
                                        hi_1[2U] = fma(pj_18, _S159, hi_1[2U]);
                                        _S70 = int(7);
                                        break;
                                    }
                                    if(_S70 != int(7))
                                    {
                                        _S69 = _S70;
                                        break;
                                    }
                                    _S69 = int(6);
                                    break;
                                }
                                if(_S69 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S13)
                                        {
                                            _S68 = int(5);
                                            break;
                                        }
                                        float pj_19 = (*kernelContext_0->ss_0)[3U * _S23 + j_2];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S23 + j_2], _S158, lo_1[3U]);
                                        hi_1[3U] = fma(pj_19, _S159, hi_1[3U]);
                                        _S68 = int(7);
                                        break;
                                    }
                                    if(_S68 != int(7))
                                    {
                                        _S67 = _S68;
                                        break;
                                    }
                                    _S67 = int(6);
                                    break;
                                }
                                if(_S67 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S13)
                                        {
                                            _S66 = int(5);
                                            break;
                                        }
                                        float pj_20 = (*kernelContext_0->ss_0)[4U * _S23 + j_2];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S23 + j_2], _S158, lo_1[4U]);
                                        hi_1[4U] = fma(pj_20, _S159, hi_1[4U]);
                                        _S66 = int(7);
                                        break;
                                    }
                                    if(_S66 != int(7))
                                    {
                                        _S65 = _S66;
                                        break;
                                    }
                                    _S65 = int(6);
                                    break;
                                }
                                if(_S65 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S13)
                                        {
                                            _S64 = int(5);
                                            break;
                                        }
                                        float pj_21 = (*kernelContext_0->ss_0)[5U * _S23 + j_2];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S23 + j_2], _S158, lo_1[5U]);
                                        hi_1[5U] = fma(pj_21, _S159, hi_1[5U]);
                                        _S64 = int(7);
                                        break;
                                    }
                                    if(_S64 != int(7))
                                    {
                                        _S63 = _S64;
                                        break;
                                    }
                                    _S63 = int(6);
                                    break;
                                }
                                if(_S63 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S13)
                                        {
                                            _S153 = int(5);
                                            break;
                                        }
                                        float pj_22 = (*kernelContext_0->ss_0)[6U * _S23 + j_2];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S23 + j_2], _S158, lo_1[6U]);
                                        hi_1[6U] = fma(pj_22, _S159, hi_1[6U]);
                                        _S153 = int(7);
                                        break;
                                    }
                                    if(_S153 != int(7))
                                    {
                                        _S152 = _S153;
                                        break;
                                    }
                                    _S152 = int(6);
                                    break;
                                }
                                if(_S152 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S13)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_23 = (*kernelContext_0->ss_0)[7U * _S23 + j_2];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S23 + j_2], _S158, lo_1[7U]);
                                        hi_1[7U] = fma(pj_23, _S159, hi_1[7U]);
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
                            break;
                        }
                        break;
                    }
                    int _S160;
                    int _S161;
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S162 = attnLo_0(vw_0[3U]);
                            float _S163 = attnHi_0(vw_0[3U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S12)
                                        {
                                            _S72 = int(5);
                                            break;
                                        }
                                        float pj_24 = (*kernelContext_0->ss_0)[j_3];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_3], _S162, lo_1[0U]);
                                        hi_1[0U] = fma(pj_24, _S163, hi_1[0U]);
                                        _S72 = int(7);
                                        break;
                                    }
                                    if(_S72 != int(7))
                                    {
                                        _S71 = _S72;
                                        break;
                                    }
                                    _S71 = int(6);
                                    break;
                                }
                                if(_S71 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S13)
                                        {
                                            _S70 = int(5);
                                            break;
                                        }
                                        float pj_25 = (*kernelContext_0->ss_0)[_S23 + j_3];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S23 + j_3], _S162, lo_1[1U]);
                                        hi_1[1U] = fma(pj_25, _S163, hi_1[1U]);
                                        _S70 = int(7);
                                        break;
                                    }
                                    if(_S70 != int(7))
                                    {
                                        _S69 = _S70;
                                        break;
                                    }
                                    _S69 = int(6);
                                    break;
                                }
                                if(_S69 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S13)
                                        {
                                            _S68 = int(5);
                                            break;
                                        }
                                        float pj_26 = (*kernelContext_0->ss_0)[2U * _S23 + j_3];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S23 + j_3], _S162, lo_1[2U]);
                                        hi_1[2U] = fma(pj_26, _S163, hi_1[2U]);
                                        _S68 = int(7);
                                        break;
                                    }
                                    if(_S68 != int(7))
                                    {
                                        _S67 = _S68;
                                        break;
                                    }
                                    _S67 = int(6);
                                    break;
                                }
                                if(_S67 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S13)
                                        {
                                            _S66 = int(5);
                                            break;
                                        }
                                        float pj_27 = (*kernelContext_0->ss_0)[3U * _S23 + j_3];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S23 + j_3], _S162, lo_1[3U]);
                                        hi_1[3U] = fma(pj_27, _S163, hi_1[3U]);
                                        _S66 = int(7);
                                        break;
                                    }
                                    if(_S66 != int(7))
                                    {
                                        _S65 = _S66;
                                        break;
                                    }
                                    _S65 = int(6);
                                    break;
                                }
                                if(_S65 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S13)
                                        {
                                            _S64 = int(5);
                                            break;
                                        }
                                        float pj_28 = (*kernelContext_0->ss_0)[4U * _S23 + j_3];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S23 + j_3], _S162, lo_1[4U]);
                                        hi_1[4U] = fma(pj_28, _S163, hi_1[4U]);
                                        _S64 = int(7);
                                        break;
                                    }
                                    if(_S64 != int(7))
                                    {
                                        _S63 = _S64;
                                        break;
                                    }
                                    _S63 = int(6);
                                    break;
                                }
                                if(_S63 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S13)
                                        {
                                            _S153 = int(5);
                                            break;
                                        }
                                        float pj_29 = (*kernelContext_0->ss_0)[5U * _S23 + j_3];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S23 + j_3], _S162, lo_1[5U]);
                                        hi_1[5U] = fma(pj_29, _S163, hi_1[5U]);
                                        _S153 = int(7);
                                        break;
                                    }
                                    if(_S153 != int(7))
                                    {
                                        _S152 = _S153;
                                        break;
                                    }
                                    _S152 = int(6);
                                    break;
                                }
                                if(_S152 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S13)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_30 = (*kernelContext_0->ss_0)[6U * _S23 + j_3];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S23 + j_3], _S162, lo_1[6U]);
                                        hi_1[6U] = fma(pj_30, _S163, hi_1[6U]);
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
                                        if(7U >= _S13)
                                        {
                                            _S161 = int(5);
                                            break;
                                        }
                                        float pj_31 = (*kernelContext_0->ss_0)[7U * _S23 + j_3];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S23 + j_3], _S162, lo_1[7U]);
                                        hi_1[7U] = fma(pj_31, _S163, hi_1[7U]);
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
                            break;
                        }
                        break;
                    }
                    int _S164;
                    int _S165;
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S166 = attnLo_0(vw_0[4U]);
                            float _S167 = attnHi_0(vw_0[4U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S12)
                                        {
                                            _S70 = int(5);
                                            break;
                                        }
                                        float pj_32 = (*kernelContext_0->ss_0)[j_4];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_4], _S166, lo_1[0U]);
                                        hi_1[0U] = fma(pj_32, _S167, hi_1[0U]);
                                        _S70 = int(7);
                                        break;
                                    }
                                    if(_S70 != int(7))
                                    {
                                        _S69 = _S70;
                                        break;
                                    }
                                    _S69 = int(6);
                                    break;
                                }
                                if(_S69 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S13)
                                        {
                                            _S68 = int(5);
                                            break;
                                        }
                                        float pj_33 = (*kernelContext_0->ss_0)[_S23 + j_4];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S23 + j_4], _S166, lo_1[1U]);
                                        hi_1[1U] = fma(pj_33, _S167, hi_1[1U]);
                                        _S68 = int(7);
                                        break;
                                    }
                                    if(_S68 != int(7))
                                    {
                                        _S67 = _S68;
                                        break;
                                    }
                                    _S67 = int(6);
                                    break;
                                }
                                if(_S67 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S13)
                                        {
                                            _S66 = int(5);
                                            break;
                                        }
                                        float pj_34 = (*kernelContext_0->ss_0)[2U * _S23 + j_4];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S23 + j_4], _S166, lo_1[2U]);
                                        hi_1[2U] = fma(pj_34, _S167, hi_1[2U]);
                                        _S66 = int(7);
                                        break;
                                    }
                                    if(_S66 != int(7))
                                    {
                                        _S65 = _S66;
                                        break;
                                    }
                                    _S65 = int(6);
                                    break;
                                }
                                if(_S65 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S13)
                                        {
                                            _S64 = int(5);
                                            break;
                                        }
                                        float pj_35 = (*kernelContext_0->ss_0)[3U * _S23 + j_4];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S23 + j_4], _S166, lo_1[3U]);
                                        hi_1[3U] = fma(pj_35, _S167, hi_1[3U]);
                                        _S64 = int(7);
                                        break;
                                    }
                                    if(_S64 != int(7))
                                    {
                                        _S63 = _S64;
                                        break;
                                    }
                                    _S63 = int(6);
                                    break;
                                }
                                if(_S63 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S13)
                                        {
                                            _S153 = int(5);
                                            break;
                                        }
                                        float pj_36 = (*kernelContext_0->ss_0)[4U * _S23 + j_4];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S23 + j_4], _S166, lo_1[4U]);
                                        hi_1[4U] = fma(pj_36, _S167, hi_1[4U]);
                                        _S153 = int(7);
                                        break;
                                    }
                                    if(_S153 != int(7))
                                    {
                                        _S152 = _S153;
                                        break;
                                    }
                                    _S152 = int(6);
                                    break;
                                }
                                if(_S152 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S13)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_37 = (*kernelContext_0->ss_0)[5U * _S23 + j_4];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S23 + j_4], _S166, lo_1[5U]);
                                        hi_1[5U] = fma(pj_37, _S167, hi_1[5U]);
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
                                        if(6U >= _S13)
                                        {
                                            _S161 = int(5);
                                            break;
                                        }
                                        float pj_38 = (*kernelContext_0->ss_0)[6U * _S23 + j_4];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S23 + j_4], _S166, lo_1[6U]);
                                        hi_1[6U] = fma(pj_38, _S167, hi_1[6U]);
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
                                        if(7U >= _S13)
                                        {
                                            _S165 = int(5);
                                            break;
                                        }
                                        float pj_39 = (*kernelContext_0->ss_0)[7U * _S23 + j_4];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S23 + j_4], _S166, lo_1[7U]);
                                        hi_1[7U] = fma(pj_39, _S167, hi_1[7U]);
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
                            break;
                        }
                        break;
                    }
                    int _S168;
                    int _S169;
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S170 = attnLo_0(vw_0[5U]);
                            float _S171 = attnHi_0(vw_0[5U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S12)
                                        {
                                            _S68 = int(5);
                                            break;
                                        }
                                        float pj_40 = (*kernelContext_0->ss_0)[j_5];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_5], _S170, lo_1[0U]);
                                        hi_1[0U] = fma(pj_40, _S171, hi_1[0U]);
                                        _S68 = int(7);
                                        break;
                                    }
                                    if(_S68 != int(7))
                                    {
                                        _S67 = _S68;
                                        break;
                                    }
                                    _S67 = int(6);
                                    break;
                                }
                                if(_S67 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S13)
                                        {
                                            _S66 = int(5);
                                            break;
                                        }
                                        float pj_41 = (*kernelContext_0->ss_0)[_S23 + j_5];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S23 + j_5], _S170, lo_1[1U]);
                                        hi_1[1U] = fma(pj_41, _S171, hi_1[1U]);
                                        _S66 = int(7);
                                        break;
                                    }
                                    if(_S66 != int(7))
                                    {
                                        _S65 = _S66;
                                        break;
                                    }
                                    _S65 = int(6);
                                    break;
                                }
                                if(_S65 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S13)
                                        {
                                            _S64 = int(5);
                                            break;
                                        }
                                        float pj_42 = (*kernelContext_0->ss_0)[2U * _S23 + j_5];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S23 + j_5], _S170, lo_1[2U]);
                                        hi_1[2U] = fma(pj_42, _S171, hi_1[2U]);
                                        _S64 = int(7);
                                        break;
                                    }
                                    if(_S64 != int(7))
                                    {
                                        _S63 = _S64;
                                        break;
                                    }
                                    _S63 = int(6);
                                    break;
                                }
                                if(_S63 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S13)
                                        {
                                            _S153 = int(5);
                                            break;
                                        }
                                        float pj_43 = (*kernelContext_0->ss_0)[3U * _S23 + j_5];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S23 + j_5], _S170, lo_1[3U]);
                                        hi_1[3U] = fma(pj_43, _S171, hi_1[3U]);
                                        _S153 = int(7);
                                        break;
                                    }
                                    if(_S153 != int(7))
                                    {
                                        _S152 = _S153;
                                        break;
                                    }
                                    _S152 = int(6);
                                    break;
                                }
                                if(_S152 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S13)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_44 = (*kernelContext_0->ss_0)[4U * _S23 + j_5];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S23 + j_5], _S170, lo_1[4U]);
                                        hi_1[4U] = fma(pj_44, _S171, hi_1[4U]);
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
                                        if(5U >= _S13)
                                        {
                                            _S161 = int(5);
                                            break;
                                        }
                                        float pj_45 = (*kernelContext_0->ss_0)[5U * _S23 + j_5];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S23 + j_5], _S170, lo_1[5U]);
                                        hi_1[5U] = fma(pj_45, _S171, hi_1[5U]);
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
                                        if(6U >= _S13)
                                        {
                                            _S165 = int(5);
                                            break;
                                        }
                                        float pj_46 = (*kernelContext_0->ss_0)[6U * _S23 + j_5];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S23 + j_5], _S170, lo_1[6U]);
                                        hi_1[6U] = fma(pj_46, _S171, hi_1[6U]);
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
                                        if(7U >= _S13)
                                        {
                                            _S169 = int(5);
                                            break;
                                        }
                                        float pj_47 = (*kernelContext_0->ss_0)[7U * _S23 + j_5];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S23 + j_5], _S170, lo_1[7U]);
                                        hi_1[7U] = fma(pj_47, _S171, hi_1[7U]);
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
                            break;
                        }
                        break;
                    }
                    int _S172;
                    int _S173;
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S174 = attnLo_0(vw_0[6U]);
                            float _S175 = attnHi_0(vw_0[6U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S12)
                                        {
                                            _S66 = int(5);
                                            break;
                                        }
                                        float pj_48 = (*kernelContext_0->ss_0)[j_6];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_6], _S174, lo_1[0U]);
                                        hi_1[0U] = fma(pj_48, _S175, hi_1[0U]);
                                        _S66 = int(7);
                                        break;
                                    }
                                    if(_S66 != int(7))
                                    {
                                        _S65 = _S66;
                                        break;
                                    }
                                    _S65 = int(6);
                                    break;
                                }
                                if(_S65 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S13)
                                        {
                                            _S64 = int(5);
                                            break;
                                        }
                                        float pj_49 = (*kernelContext_0->ss_0)[_S23 + j_6];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S23 + j_6], _S174, lo_1[1U]);
                                        hi_1[1U] = fma(pj_49, _S175, hi_1[1U]);
                                        _S64 = int(7);
                                        break;
                                    }
                                    if(_S64 != int(7))
                                    {
                                        _S63 = _S64;
                                        break;
                                    }
                                    _S63 = int(6);
                                    break;
                                }
                                if(_S63 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S13)
                                        {
                                            _S153 = int(5);
                                            break;
                                        }
                                        float pj_50 = (*kernelContext_0->ss_0)[2U * _S23 + j_6];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S23 + j_6], _S174, lo_1[2U]);
                                        hi_1[2U] = fma(pj_50, _S175, hi_1[2U]);
                                        _S153 = int(7);
                                        break;
                                    }
                                    if(_S153 != int(7))
                                    {
                                        _S152 = _S153;
                                        break;
                                    }
                                    _S152 = int(6);
                                    break;
                                }
                                if(_S152 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S13)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_51 = (*kernelContext_0->ss_0)[3U * _S23 + j_6];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S23 + j_6], _S174, lo_1[3U]);
                                        hi_1[3U] = fma(pj_51, _S175, hi_1[3U]);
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
                                        if(4U >= _S13)
                                        {
                                            _S161 = int(5);
                                            break;
                                        }
                                        float pj_52 = (*kernelContext_0->ss_0)[4U * _S23 + j_6];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S23 + j_6], _S174, lo_1[4U]);
                                        hi_1[4U] = fma(pj_52, _S175, hi_1[4U]);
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
                                        if(5U >= _S13)
                                        {
                                            _S165 = int(5);
                                            break;
                                        }
                                        float pj_53 = (*kernelContext_0->ss_0)[5U * _S23 + j_6];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S23 + j_6], _S174, lo_1[5U]);
                                        hi_1[5U] = fma(pj_53, _S175, hi_1[5U]);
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
                                        if(6U >= _S13)
                                        {
                                            _S169 = int(5);
                                            break;
                                        }
                                        float pj_54 = (*kernelContext_0->ss_0)[6U * _S23 + j_6];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S23 + j_6], _S174, lo_1[6U]);
                                        hi_1[6U] = fma(pj_54, _S175, hi_1[6U]);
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
                                        if(7U >= _S13)
                                        {
                                            _S173 = int(5);
                                            break;
                                        }
                                        float pj_55 = (*kernelContext_0->ss_0)[7U * _S23 + j_6];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S23 + j_6], _S174, lo_1[7U]);
                                        hi_1[7U] = fma(pj_55, _S175, hi_1[7U]);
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
                            break;
                        }
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S176 = attnLo_0(vw_0[7U]);
                            float _S177 = attnHi_0(vw_0[7U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S12)
                                        {
                                            _S64 = int(5);
                                            break;
                                        }
                                        float pj_56 = (*kernelContext_0->ss_0)[j_7];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_7], _S176, lo_1[0U]);
                                        hi_1[0U] = fma(pj_56, _S177, hi_1[0U]);
                                        _S64 = int(7);
                                        break;
                                    }
                                    if(_S64 != int(7))
                                    {
                                        _S63 = _S64;
                                        break;
                                    }
                                    _S63 = int(6);
                                    break;
                                }
                                if(_S63 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S13)
                                        {
                                            _S153 = int(5);
                                            break;
                                        }
                                        float pj_57 = (*kernelContext_0->ss_0)[_S23 + j_7];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S23 + j_7], _S176, lo_1[1U]);
                                        hi_1[1U] = fma(pj_57, _S177, hi_1[1U]);
                                        _S153 = int(7);
                                        break;
                                    }
                                    if(_S153 != int(7))
                                    {
                                        _S152 = _S153;
                                        break;
                                    }
                                    _S152 = int(6);
                                    break;
                                }
                                if(_S152 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S13)
                                        {
                                            _S157 = int(5);
                                            break;
                                        }
                                        float pj_58 = (*kernelContext_0->ss_0)[2U * _S23 + j_7];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S23 + j_7], _S176, lo_1[2U]);
                                        hi_1[2U] = fma(pj_58, _S177, hi_1[2U]);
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
                                        if(3U >= _S13)
                                        {
                                            _S161 = int(5);
                                            break;
                                        }
                                        float pj_59 = (*kernelContext_0->ss_0)[3U * _S23 + j_7];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S23 + j_7], _S176, lo_1[3U]);
                                        hi_1[3U] = fma(pj_59, _S177, hi_1[3U]);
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
                                        if(4U >= _S13)
                                        {
                                            _S165 = int(5);
                                            break;
                                        }
                                        float pj_60 = (*kernelContext_0->ss_0)[4U * _S23 + j_7];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S23 + j_7], _S176, lo_1[4U]);
                                        hi_1[4U] = fma(pj_60, _S177, hi_1[4U]);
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
                                        if(5U >= _S13)
                                        {
                                            _S169 = int(5);
                                            break;
                                        }
                                        float pj_61 = (*kernelContext_0->ss_0)[5U * _S23 + j_7];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S23 + j_7], _S176, lo_1[5U]);
                                        hi_1[5U] = fma(pj_61, _S177, hi_1[5U]);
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
                                        if(6U >= _S13)
                                        {
                                            _S173 = int(5);
                                            break;
                                        }
                                        float pj_62 = (*kernelContext_0->ss_0)[6U * _S23 + j_7];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S23 + j_7], _S176, lo_1[6U]);
                                        hi_1[6U] = fma(pj_62, _S177, hi_1[6U]);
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
                                int _S178;
                                for(;;)
                                {
                                    int _S179;
                                    for(;;)
                                    {
                                        if(7U >= _S13)
                                        {
                                            _S179 = int(5);
                                            break;
                                        }
                                        float pj_63 = (*kernelContext_0->ss_0)[7U * _S23 + j_7];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S23 + j_7], _S176, lo_1[7U]);
                                        hi_1[7U] = fma(pj_63, _S177, hi_1[7U]);
                                        _S179 = int(7);
                                        break;
                                    }
                                    if(_S179 != int(7))
                                    {
                                        _S178 = _S179;
                                        break;
                                    }
                                    _S178 = int(6);
                                    break;
                                }
                                if(_S178 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            break;
                        }
                        break;
                    }
                    break;
                }
                kw_5 = kw_5 + 16U;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0_0 = c0_0 + _S23;
    }
    r_1 = 0U;
    for(;;)
    {
        if(r_1 < _S13)
        {
        }
        else
        {
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(0U == r_1)
        {
            m_0 = lo_1[0U];
            sum_0 = hi_1[0U];
        }
        else
        {
            m_0 = 0.0;
            sum_0 = 0.0;
        }
        float b_2;
        if(1U == r_1)
        {
            w_3 = lo_1[1U];
            b_2 = hi_1[1U];
        }
        else
        {
            w_3 = m_0;
            b_2 = sum_0;
        }
        float a_10;
        float b_3;
        if(2U == r_1)
        {
            a_10 = lo_1[2U];
            b_3 = hi_1[2U];
        }
        else
        {
            a_10 = w_3;
            b_3 = b_2;
        }
        float a_11;
        float b_4;
        if(3U == r_1)
        {
            a_11 = lo_1[3U];
            b_4 = hi_1[3U];
        }
        else
        {
            a_11 = a_10;
            b_4 = b_3;
        }
        float a_12;
        float b_5;
        if(4U == r_1)
        {
            a_12 = lo_1[4U];
            b_5 = hi_1[4U];
        }
        else
        {
            a_12 = a_11;
            b_5 = b_4;
        }
        float a_13;
        float b_6;
        if(5U == r_1)
        {
            a_13 = lo_1[5U];
            b_6 = hi_1[5U];
        }
        else
        {
            a_13 = a_12;
            b_6 = b_5;
        }
        float a_14;
        float b_7;
        if(6U == r_1)
        {
            a_14 = lo_1[6U];
            b_7 = hi_1[6U];
        }
        else
        {
            a_14 = a_13;
            b_7 = b_6;
        }
        float a_15;
        float b_8;
        if(7U == r_1)
        {
            a_15 = lo_1[7U];
            b_8 = hi_1[7U];
        }
        else
        {
            a_15 = a_14;
            b_8 = b_7;
        }
        uint _S180 = 2U * _S61;
        uint _S181 = _S62 * 128U + _S180;
        (*kernelContext_0->ss_0)[_S181] = a_15;
        (*kernelContext_0->ss_0)[_S181 + 1U] = b_8;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(_S62 != 0U)
        {
            _S24 = true;
        }
        else
        {
            _S24 = _S61 >= _S16;
        }
        if(_S24)
        {
            r_1 = r_1 + 1U;
            continue;
        }
        uint _S182 = 128U + _S180;
        float a_16 = (*kernelContext_0->ss_0)[_S180] + (*kernelContext_0->ss_0)[_S182];
        float b_9 = (*kernelContext_0->ss_0)[_S180 + 1U] + (*kernelContext_0->ss_0)[_S182 + 1U];
        uint _S183 = r_1 / kernelContext_0->p_0->queries_0;
        uint h_4 = _S19 + _S183;
        uint i_2 = r_1 % kernelContext_0->p_0->queries_0;
        uint row_0 = _S14 + h_4 * kernelContext_0->p_0->queries_0 + i_2;
        float a_17;
        float b_10;
        if((kernelContext_0->p_0->splits_1) > 1U)
        {
            uint pr_8 = split_0 * _S15 + row_0;
            uint at_0 = attnAccBase_0(kernelContext_0->p_0->splits_1, _S15) + pr_8 * kernelContext_0->p_0->headDim_0 + _S180;
            if(_S61 == 0U)
            {
                uint _S184 = 2U * pr_8;
                float device* _S185 = kernelContext_0->partials_0+_S184;
                bool _S186 = _S21 == 0U;
                if(_S186)
                {
                    a_17 = dg_negative_infinity_0();
                }
                else
                {
                    a_17 = (*kernelContext_0->rowM_0)[r_1];
                }
                *_S185 = a_17;
                float device* _S187 = kernelContext_0->partials_0+(_S184 + 1U);
                if(_S186)
                {
                    b_10 = 0.0;
                }
                else
                {
                    b_10 = (*kernelContext_0->rowL_0)[r_1];
                }
                *_S187 = b_10;
            }
            float device* _S188 = kernelContext_0->partials_0+at_0;
            if(((*kernelContext_0->rowL_0)[r_1]) == 0.0)
            {
                a_17 = 0.0;
            }
            else
            {
                a_17 = a_16;
            }
            *_S188 = a_17;
            float device* _S189 = kernelContext_0->partials_0+(at_0 + 1U);
            if(((*kernelContext_0->rowL_0)[r_1]) == 0.0)
            {
                b_10 = 0.0;
            }
            else
            {
                b_10 = b_9;
            }
            *_S189 = b_10;
            r_1 = r_1 + 1U;
            continue;
        }
        float l_0 = (*kernelContext_0->rowL_0)[r_1];
        bool _S190 = ((*kernelContext_0->rowL_0)[r_1]) == 0.0;
        if(_S190)
        {
            a_17 = 0.0;
        }
        else
        {
            a_17 = a_16 / l_0;
        }
        if(_S190)
        {
            b_10 = 0.0;
        }
        else
        {
            b_10 = b_9 / l_0;
        }
        *(kernelContext_0->o_0+(row_0 * _S16 + _S61)) = attnPack_0(a_17, b_10);
        r_1 = r_1 + 1U;
    }
    return;
}

void decodePartition_1(uint3 group_1, uint3 local_1, KernelContext_0 thread* kernelContext_1)
{
    bool _S191;
    uint t_1 = local_1.x;
    uint kvHead_1 = group_1.y;
    uint split_1 = group_1.z;
    uint seq_1 = group_1.x;
    uint hpk_1 = kernelContext_1->p_0->heads_0 / kernelContext_1->p_0->kvHeads_0;
    uint _S192 = min(hpk_1 * kernelContext_1->p_0->queries_0, ROW_TIER_0);
    uint keys_2;
    if((kernelContext_1->p_0->batch_0) == 0U)
    {
        keys_2 = kernelContext_1->p_0->keys_0;
    }
    else
    {
        keys_2 = *(kernelContext_1->table_0+2U * seq_1);
    }
    uint r_3;
    if((kernelContext_1->p_0->batch_0) == 0U)
    {
        r_3 = 0U;
    }
    else
    {
        r_3 = 2U * kernelContext_1->p_0->batch_0 + *(kernelContext_1->table_0+(2U * seq_1 + 1U));
    }
    uint _S193 = seq_1 * kernelContext_1->p_0->heads_0 * kernelContext_1->p_0->queries_0;
    uint _S194 = max(kernelContext_1->p_0->batch_0, 1U) * kernelContext_1->p_0->heads_0 * kernelContext_1->p_0->queries_0;
    uint _S195 = kernelContext_1->p_0->headDim_0 / 2U;
    uint _S196 = keys_2 - kernelContext_1->p_0->queries_0;
    uint kStart_1 = split_1 * kernelContext_1->p_0->splitKeys_0;
    uint _S197 = min(keys_2, kStart_1 + kernelContext_1->p_0->splitKeys_0);
    uint _S198 = kvHead_1 * hpk_1;
    uint firstHead_2 = seq_1 * kernelContext_1->p_0->heads_0 + _S198;
    uint kEnd_1;
    if(USE_LENGTHS_0 != 0U)
    {
        uint _S199 = attnKeyEnd_0(kernelContext_1->lens_1, kernelContext_1->p_0->lengthGroup_1, firstHead_2, firstHead_2 + hpk_1 - 1U, _S197);
        kEnd_1 = _S199;
    }
    else
    {
        kEnd_1 = _S197;
    }
    uint _S200;
    if(kEnd_1 > kStart_1)
    {
        _S200 = kEnd_1 - kStart_1;
    }
    else
    {
        _S200 = 0U;
    }
    uint _S201 = 1024U / max(_S192, 1U);
    uint _S202 = max(128U, _S201 / 128U * 128U);
    thread array<uint, int(8)> limit_1;
    uint e_2;
    bool visible_0;
    if(USE_LENGTHS_0 != 0U)
    {
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S203 = 0U % kernelContext_1->p_0->queries_0;
            e_2 = _S203 + _S196 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[0U] = e_2;
        if(0U < _S192)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S204 = limit_1[0U];
            uint _S205 = firstHead_2 / kernelContext_1->p_0->lengthGroup_1;
            limit_1[0U] = min(_S204, *(kernelContext_1->lens_1+_S205));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S206 = 1U % kernelContext_1->p_0->queries_0;
            e_2 = _S206 + _S196 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[1U] = e_2;
        if(1U < _S192)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S207 = limit_1[1U];
            uint _S208 = 1U / kernelContext_1->p_0->queries_0;
            uint _S209 = (firstHead_2 + _S208) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[1U] = min(_S207, *(kernelContext_1->lens_1+_S209));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S210 = 2U % kernelContext_1->p_0->queries_0;
            e_2 = _S210 + _S196 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[2U] = e_2;
        if(2U < _S192)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S211 = limit_1[2U];
            uint _S212 = 2U / kernelContext_1->p_0->queries_0;
            uint _S213 = (firstHead_2 + _S212) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[2U] = min(_S211, *(kernelContext_1->lens_1+_S213));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S214 = 3U % kernelContext_1->p_0->queries_0;
            e_2 = _S214 + _S196 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[3U] = e_2;
        if(3U < _S192)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S215 = limit_1[3U];
            uint _S216 = 3U / kernelContext_1->p_0->queries_0;
            uint _S217 = (firstHead_2 + _S216) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[3U] = min(_S215, *(kernelContext_1->lens_1+_S217));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S218 = 4U % kernelContext_1->p_0->queries_0;
            e_2 = _S218 + _S196 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[4U] = e_2;
        if(4U < _S192)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S219 = limit_1[4U];
            uint _S220 = 4U / kernelContext_1->p_0->queries_0;
            uint _S221 = (firstHead_2 + _S220) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[4U] = min(_S219, *(kernelContext_1->lens_1+_S221));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S222 = 5U % kernelContext_1->p_0->queries_0;
            e_2 = _S222 + _S196 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[5U] = e_2;
        if(5U < _S192)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S223 = limit_1[5U];
            uint _S224 = 5U / kernelContext_1->p_0->queries_0;
            uint _S225 = (firstHead_2 + _S224) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[5U] = min(_S223, *(kernelContext_1->lens_1+_S225));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S226 = 6U % kernelContext_1->p_0->queries_0;
            e_2 = _S226 + _S196 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[6U] = e_2;
        if(6U < _S192)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S227 = limit_1[6U];
            uint _S228 = 6U / kernelContext_1->p_0->queries_0;
            uint _S229 = (firstHead_2 + _S228) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[6U] = min(_S227, *(kernelContext_1->lens_1+_S229));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S230 = 7U % kernelContext_1->p_0->queries_0;
            keys_2 = _S230 + _S196 + 1U;
        }
        limit_1[7U] = keys_2;
        if(7U < _S192)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S231 = limit_1[7U];
            uint _S232 = 7U / kernelContext_1->p_0->queries_0;
            uint _S233 = (firstHead_2 + _S232) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[7U] = min(_S231, *(kernelContext_1->lens_1+_S233));
        }
    }
    if(t_1 == 0U)
    {
        *kernelContext_1->waves_0 = 0U;
    }
    if(t_1 < 8U)
    {
        (*kernelContext_1->rowM_0)[t_1] = dg_negative_infinity_0();
        (*kernelContext_1->rowL_0)[t_1] = 0.0;
    }
    uint w_4;
    e_2 = t_1;
    for(;;)
    {
        if(e_2 < (ROW_TIER_0 * 64U))
        {
        }
        else
        {
            break;
        }
        uint r_4 = e_2 / 64U;
        uint pr_9 = e_2 % 64U;
        if(r_4 < _S192)
        {
            visible_0 = pr_9 < _S195;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S234 = r_4 / kernelContext_1->p_0->queries_0;
            uint h_5 = _S198 + _S234;
            uint i_3 = r_4 % kernelContext_1->p_0->queries_0;
            w_4 = *(kernelContext_1->q_0+((_S193 + h_5 * kernelContext_1->p_0->queries_0 + i_3) * _S195 + pr_9));
        }
        else
        {
            w_4 = 0U;
        }
        (*kernelContext_1->qs_0)[e_2] = w_4;
        e_2 = e_2 + 128U;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint _S235 = simd_sum(1U);
    uint lane_1 = simd_prefix_exclusive_sum(1U);
    bool _S236 = lane_1 == 0U;
    if(_S236)
    {
        uint _S237 = atomic_fetch_add_explicit(((atomic_uint threadgroup*)(kernelContext_1->waves_0)), 1U, memory_order_relaxed);
        w_4 = _S237;
    }
    else
    {
        w_4 = 0U;
    }
    uint _S238 = simd_sum(w_4);
    uint _S239 = t_1 % 64U;
    uint _S240 = t_1 / 64U;
    thread array<float, int(8)> lo_2;
    thread array<float, int(8)> hi_2;
    float w_5;
    float sum_3;
    float m_2;
    lo_2[0U] = 0.0;
    hi_2[0U] = 0.0;
    lo_2[1U] = 0.0;
    hi_2[1U] = 0.0;
    lo_2[2U] = 0.0;
    hi_2[2U] = 0.0;
    lo_2[3U] = 0.0;
    hi_2[3U] = 0.0;
    lo_2[4U] = 0.0;
    hi_2[4U] = 0.0;
    lo_2[5U] = 0.0;
    hi_2[5U] = 0.0;
    lo_2[6U] = 0.0;
    hi_2[6U] = 0.0;
    lo_2[7U] = 0.0;
    hi_2[7U] = 0.0;
    uint c0_1 = kStart_1;
    for(;;)
    {
        if(c0_1 < kEnd_1)
        {
        }
        else
        {
            break;
        }
        int _S241;
        int _S242;
        int _S243;
        int _S244;
        int _S245;
        int _S246;
        int _S247;
        int _S248;
        int _S249;
        int _S250;
        int _S251;
        int _S252;
        int _S253;
        int _S254;
        int _S255;
        int _S256;
        uint kw_8;
        uint kw_9;
        uint kw_10;
        uint kw_11;
        uint kw_12;
        uint kw_13;
        uint p0_1;
        uint _S257 = min(_S202, kEnd_1 - c0_1);
        uint j_8 = t_1;
        for(;;)
        {
            if(j_8 < _S257)
            {
            }
            else
            {
                break;
            }
            uint key_1 = c0_1 + j_8;
            if((kernelContext_1->p_0->pageSize_0) == 0U)
            {
                keys_2 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + key_1) * _S195;
            }
            else
            {
                uint _S258 = key_1 / kernelContext_1->p_0->pageSize_0;
                uint _S259 = (*(kernelContext_1->table_0+(r_3 + _S258)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                uint _S260 = key_1 % kernelContext_1->p_0->pageSize_0;
                keys_2 = (_S259 + _S260) * _S195;
            }
            thread array<float, int(8)> s_1;
            s_1[0U] = 0.0;
            s_1[1U] = 0.0;
            s_1[2U] = 0.0;
            s_1[3U] = 0.0;
            s_1[4U] = 0.0;
            s_1[5U] = 0.0;
            s_1[6U] = 0.0;
            s_1[7U] = 0.0;
            p0_1 = 0U;
            for(;;)
            {
                if(p0_1 < 64U)
                {
                }
                else
                {
                    break;
                }
                if(p0_1 < _S195)
                {
                    kw_13 = *(kernelContext_1->k_1+(keys_2 + p0_1));
                }
                else
                {
                    kw_13 = 0U;
                }
                float _S261 = attnLo_0(kw_13);
                float _S262 = attnHi_0(kw_13);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[p0_1]), _S262, fma(attnLo_0((*kernelContext_1->qs_0)[p0_1]), _S261, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + p0_1]), _S262, fma(attnLo_0((*kernelContext_1->qs_0)[64U + p0_1]), _S261, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + p0_1]), _S262, fma(attnLo_0((*kernelContext_1->qs_0)[128U + p0_1]), _S261, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + p0_1]), _S262, fma(attnLo_0((*kernelContext_1->qs_0)[192U + p0_1]), _S261, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + p0_1]), _S262, fma(attnLo_0((*kernelContext_1->qs_0)[256U + p0_1]), _S261, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + p0_1]), _S262, fma(attnLo_0((*kernelContext_1->qs_0)[320U + p0_1]), _S261, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + p0_1]), _S262, fma(attnLo_0((*kernelContext_1->qs_0)[384U + p0_1]), _S261, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + p0_1]), _S262, fma(attnLo_0((*kernelContext_1->qs_0)[448U + p0_1]), _S261, s_1[7U]));
                }
                uint pr_10 = p0_1 + 1U;
                if(pr_10 < _S195)
                {
                    kw_12 = *(kernelContext_1->k_1+(keys_2 + pr_10));
                }
                else
                {
                    kw_12 = 0U;
                }
                float _S263 = attnLo_0(kw_12);
                float _S264 = attnHi_0(kw_12);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_10]), _S264, fma(attnLo_0((*kernelContext_1->qs_0)[pr_10]), _S263, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_10]), _S264, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_10]), _S263, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_10]), _S264, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_10]), _S263, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_10]), _S264, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_10]), _S263, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_10]), _S264, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_10]), _S263, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_10]), _S264, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_10]), _S263, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_10]), _S264, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_10]), _S263, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_10]), _S264, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_10]), _S263, s_1[7U]));
                }
                uint pr_11 = p0_1 + 2U;
                if(pr_11 < _S195)
                {
                    kw_11 = *(kernelContext_1->k_1+(keys_2 + pr_11));
                }
                else
                {
                    kw_11 = 0U;
                }
                float _S265 = attnLo_0(kw_11);
                float _S266 = attnHi_0(kw_11);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_11]), _S266, fma(attnLo_0((*kernelContext_1->qs_0)[pr_11]), _S265, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_11]), _S266, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_11]), _S265, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_11]), _S266, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_11]), _S265, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_11]), _S266, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_11]), _S265, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_11]), _S266, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_11]), _S265, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_11]), _S266, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_11]), _S265, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_11]), _S266, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_11]), _S265, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_11]), _S266, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_11]), _S265, s_1[7U]));
                }
                uint pr_12 = p0_1 + 3U;
                if(pr_12 < _S195)
                {
                    kw_10 = *(kernelContext_1->k_1+(keys_2 + pr_12));
                }
                else
                {
                    kw_10 = 0U;
                }
                float _S267 = attnLo_0(kw_10);
                float _S268 = attnHi_0(kw_10);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_12]), _S268, fma(attnLo_0((*kernelContext_1->qs_0)[pr_12]), _S267, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_12]), _S268, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_12]), _S267, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_12]), _S268, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_12]), _S267, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_12]), _S268, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_12]), _S267, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_12]), _S268, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_12]), _S267, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_12]), _S268, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_12]), _S267, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_12]), _S268, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_12]), _S267, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_12]), _S268, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_12]), _S267, s_1[7U]));
                }
                uint pr_13 = p0_1 + 4U;
                if(pr_13 < _S195)
                {
                    kw_9 = *(kernelContext_1->k_1+(keys_2 + pr_13));
                }
                else
                {
                    kw_9 = 0U;
                }
                float _S269 = attnLo_0(kw_9);
                float _S270 = attnHi_0(kw_9);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_13]), _S270, fma(attnLo_0((*kernelContext_1->qs_0)[pr_13]), _S269, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_13]), _S270, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_13]), _S269, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_13]), _S270, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_13]), _S269, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_13]), _S270, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_13]), _S269, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_13]), _S270, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_13]), _S269, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_13]), _S270, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_13]), _S269, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_13]), _S270, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_13]), _S269, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_13]), _S270, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_13]), _S269, s_1[7U]));
                }
                uint pr_14 = p0_1 + 5U;
                if(pr_14 < _S195)
                {
                    kw_8 = *(kernelContext_1->k_1+(keys_2 + pr_14));
                }
                else
                {
                    kw_8 = 0U;
                }
                float _S271 = attnLo_0(kw_8);
                float _S272 = attnHi_0(kw_8);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_14]), _S272, fma(attnLo_0((*kernelContext_1->qs_0)[pr_14]), _S271, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_14]), _S272, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_14]), _S271, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_14]), _S272, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_14]), _S271, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_14]), _S272, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_14]), _S271, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_14]), _S272, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_14]), _S271, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_14]), _S272, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_14]), _S271, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_14]), _S272, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_14]), _S271, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_14]), _S272, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_14]), _S271, s_1[7U]));
                }
                uint pr_15 = p0_1 + 6U;
                uint kw_14;
                if(pr_15 < _S195)
                {
                    kw_14 = *(kernelContext_1->k_1+(keys_2 + pr_15));
                }
                else
                {
                    kw_14 = 0U;
                }
                float _S273 = attnLo_0(kw_14);
                float _S274 = attnHi_0(kw_14);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_15]), _S274, fma(attnLo_0((*kernelContext_1->qs_0)[pr_15]), _S273, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_15]), _S274, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_15]), _S273, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_15]), _S274, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_15]), _S273, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_15]), _S274, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_15]), _S273, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_15]), _S274, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_15]), _S273, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_15]), _S274, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_15]), _S273, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_15]), _S274, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_15]), _S273, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_15]), _S274, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_15]), _S273, s_1[7U]));
                }
                uint pr_16 = p0_1 + 7U;
                uint kw_15;
                if(pr_16 < _S195)
                {
                    kw_15 = *(kernelContext_1->k_1+(keys_2 + pr_16));
                }
                else
                {
                    kw_15 = 0U;
                }
                float _S275 = attnLo_0(kw_15);
                float _S276 = attnHi_0(kw_15);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_16]), _S276, fma(attnLo_0((*kernelContext_1->qs_0)[pr_16]), _S275, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_16]), _S276, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_16]), _S275, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_16]), _S276, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_16]), _S275, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_16]), _S276, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_16]), _S275, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_16]), _S276, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_16]), _S275, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_16]), _S276, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_16]), _S275, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_16]), _S276, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_16]), _S275, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_16]), _S276, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_16]), _S275, s_1[7U]));
                }
                p0_1 = p0_1 + 8U;
            }
            for(;;)
            {
                for(;;)
                {
                    for(;;)
                    {
                        if(0U >= _S192)
                        {
                            _S256 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_1 < limit_1[0U];
                        }
                        else
                        {
                            if((kernelContext_1->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S277 = 0U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S277 + _S196);
                            }
                        }
                        if(visible_0)
                        {
                            m_2 = s_1[0U] * kernelContext_1->p_0->scale_0;
                        }
                        else
                        {
                            m_2 = dg_negative_infinity_0();
                        }
                        (*kernelContext_1->ss_0)[j_8] = m_2;
                        _S256 = int(4);
                        break;
                    }
                    if(_S256 != int(4))
                    {
                        _S255 = _S256;
                        break;
                    }
                    _S255 = int(3);
                    break;
                }
                if(_S255 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(1U >= _S192)
                        {
                            _S254 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_1 < limit_1[1U];
                        }
                        else
                        {
                            if((kernelContext_1->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S278 = 1U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S278 + _S196);
                            }
                        }
                        if(visible_0)
                        {
                            m_2 = s_1[1U] * kernelContext_1->p_0->scale_0;
                        }
                        else
                        {
                            m_2 = dg_negative_infinity_0();
                        }
                        (*kernelContext_1->ss_0)[_S202 + j_8] = m_2;
                        _S254 = int(4);
                        break;
                    }
                    if(_S254 != int(4))
                    {
                        _S253 = _S254;
                        break;
                    }
                    _S253 = int(3);
                    break;
                }
                if(_S253 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(2U >= _S192)
                        {
                            _S252 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_1 < limit_1[2U];
                        }
                        else
                        {
                            if((kernelContext_1->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S279 = 2U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S279 + _S196);
                            }
                        }
                        if(visible_0)
                        {
                            m_2 = s_1[2U] * kernelContext_1->p_0->scale_0;
                        }
                        else
                        {
                            m_2 = dg_negative_infinity_0();
                        }
                        (*kernelContext_1->ss_0)[2U * _S202 + j_8] = m_2;
                        _S252 = int(4);
                        break;
                    }
                    if(_S252 != int(4))
                    {
                        _S251 = _S252;
                        break;
                    }
                    _S251 = int(3);
                    break;
                }
                if(_S251 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(3U >= _S192)
                        {
                            _S250 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_1 < limit_1[3U];
                        }
                        else
                        {
                            if((kernelContext_1->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S280 = 3U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S280 + _S196);
                            }
                        }
                        if(visible_0)
                        {
                            m_2 = s_1[3U] * kernelContext_1->p_0->scale_0;
                        }
                        else
                        {
                            m_2 = dg_negative_infinity_0();
                        }
                        (*kernelContext_1->ss_0)[3U * _S202 + j_8] = m_2;
                        _S250 = int(4);
                        break;
                    }
                    if(_S250 != int(4))
                    {
                        _S249 = _S250;
                        break;
                    }
                    _S249 = int(3);
                    break;
                }
                if(_S249 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(4U >= _S192)
                        {
                            _S248 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_1 < limit_1[4U];
                        }
                        else
                        {
                            if((kernelContext_1->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S281 = 4U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S281 + _S196);
                            }
                        }
                        if(visible_0)
                        {
                            m_2 = s_1[4U] * kernelContext_1->p_0->scale_0;
                        }
                        else
                        {
                            m_2 = dg_negative_infinity_0();
                        }
                        (*kernelContext_1->ss_0)[4U * _S202 + j_8] = m_2;
                        _S248 = int(4);
                        break;
                    }
                    if(_S248 != int(4))
                    {
                        _S247 = _S248;
                        break;
                    }
                    _S247 = int(3);
                    break;
                }
                if(_S247 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(5U >= _S192)
                        {
                            _S246 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_1 < limit_1[5U];
                        }
                        else
                        {
                            if((kernelContext_1->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S282 = 5U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S282 + _S196);
                            }
                        }
                        if(visible_0)
                        {
                            m_2 = s_1[5U] * kernelContext_1->p_0->scale_0;
                        }
                        else
                        {
                            m_2 = dg_negative_infinity_0();
                        }
                        (*kernelContext_1->ss_0)[5U * _S202 + j_8] = m_2;
                        _S246 = int(4);
                        break;
                    }
                    if(_S246 != int(4))
                    {
                        _S245 = _S246;
                        break;
                    }
                    _S245 = int(3);
                    break;
                }
                if(_S245 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(6U >= _S192)
                        {
                            _S244 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_1 < limit_1[6U];
                        }
                        else
                        {
                            if((kernelContext_1->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S283 = 6U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S283 + _S196);
                            }
                        }
                        if(visible_0)
                        {
                            m_2 = s_1[6U] * kernelContext_1->p_0->scale_0;
                        }
                        else
                        {
                            m_2 = dg_negative_infinity_0();
                        }
                        (*kernelContext_1->ss_0)[6U * _S202 + j_8] = m_2;
                        _S244 = int(4);
                        break;
                    }
                    if(_S244 != int(4))
                    {
                        _S243 = _S244;
                        break;
                    }
                    _S243 = int(3);
                    break;
                }
                if(_S243 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(7U >= _S192)
                        {
                            _S242 = int(2);
                            break;
                        }
                        if(USE_LENGTHS_0 != 0U)
                        {
                            visible_0 = key_1 < limit_1[7U];
                        }
                        else
                        {
                            if((kernelContext_1->p_0->causal_0) == 0U)
                            {
                                visible_0 = true;
                            }
                            else
                            {
                                uint _S284 = 7U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S284 + _S196);
                            }
                        }
                        if(visible_0)
                        {
                            m_2 = s_1[7U] * kernelContext_1->p_0->scale_0;
                        }
                        else
                        {
                            m_2 = dg_negative_infinity_0();
                        }
                        (*kernelContext_1->ss_0)[7U * _S202 + j_8] = m_2;
                        _S242 = int(4);
                        break;
                    }
                    if(_S242 != int(4))
                    {
                        _S241 = _S242;
                        break;
                    }
                    _S241 = int(3);
                    break;
                }
                if(_S241 != int(3))
                {
                    break;
                }
                break;
            }
            j_8 = j_8 + 128U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p0_1 = _S238;
        for(;;)
        {
            if(p0_1 < _S192)
            {
            }
            else
            {
                break;
            }
            float _S285 = dg_negative_infinity_0();
            kw_13 = lane_1;
            m_2 = _S285;
            for(;;)
            {
                if(kw_13 < _S257)
                {
                }
                else
                {
                    break;
                }
                float _S286 = max(m_2, (*kernelContext_1->ss_0)[p0_1 * _S202 + kw_13]);
                kw_13 = kw_13 + _S235;
                m_2 = _S286;
            }
            float m_3 = simd_max(m_2);
            float mOld_1 = (*kernelContext_1->rowM_0)[p0_1];
            float _S287 = max((*kernelContext_1->rowM_0)[p0_1], m_3);
            kw_12 = lane_1;
            sum_3 = 0.0;
            for(;;)
            {
                if(kw_12 < _S257)
                {
                }
                else
                {
                    break;
                }
                float sv_1 = (*kernelContext_1->ss_0)[p0_1 * _S202 + kw_12];
                if(((*kernelContext_1->ss_0)[p0_1 * _S202 + kw_12]) == _S285)
                {
                    w_5 = 0.0;
                }
                else
                {
                    w_5 = attentionExp_0(sv_1 - _S287);
                }
                (*kernelContext_1->ss_0)[p0_1 * _S202 + kw_12] = w_5;
                float sum_4 = sum_3 + w_5;
                kw_12 = kw_12 + _S235;
                sum_3 = sum_4;
            }
            float sum_5 = simd_sum(sum_3);
            if(mOld_1 == _S285)
            {
                w_5 = 0.0;
            }
            else
            {
                w_5 = attentionExp_0(mOld_1 - _S287);
            }
            if(_S236)
            {
                (*kernelContext_1->rowA_0)[p0_1] = w_5;
                (*kernelContext_1->rowL_0)[p0_1] = (*kernelContext_1->rowL_0)[p0_1] * w_5 + sum_5;
                (*kernelContext_1->rowM_0)[p0_1] = _S287;
            }
            p0_1 = p0_1 + *kernelContext_1->waves_0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(0U < _S192)
        {
            float a_18 = (*kernelContext_1->rowA_0)[0U];
            lo_2[0U] = lo_2[0U] * (*kernelContext_1->rowA_0)[0U];
            hi_2[0U] = hi_2[0U] * a_18;
        }
        if(1U < _S192)
        {
            float a_19 = (*kernelContext_1->rowA_0)[1U];
            lo_2[1U] = lo_2[1U] * (*kernelContext_1->rowA_0)[1U];
            hi_2[1U] = hi_2[1U] * a_19;
        }
        if(2U < _S192)
        {
            float a_20 = (*kernelContext_1->rowA_0)[2U];
            lo_2[2U] = lo_2[2U] * (*kernelContext_1->rowA_0)[2U];
            hi_2[2U] = hi_2[2U] * a_20;
        }
        if(3U < _S192)
        {
            float a_21 = (*kernelContext_1->rowA_0)[3U];
            lo_2[3U] = lo_2[3U] * (*kernelContext_1->rowA_0)[3U];
            hi_2[3U] = hi_2[3U] * a_21;
        }
        if(4U < _S192)
        {
            float a_22 = (*kernelContext_1->rowA_0)[4U];
            lo_2[4U] = lo_2[4U] * (*kernelContext_1->rowA_0)[4U];
            hi_2[4U] = hi_2[4U] * a_22;
        }
        if(5U < _S192)
        {
            float a_23 = (*kernelContext_1->rowA_0)[5U];
            lo_2[5U] = lo_2[5U] * (*kernelContext_1->rowA_0)[5U];
            hi_2[5U] = hi_2[5U] * a_23;
        }
        if(6U < _S192)
        {
            float a_24 = (*kernelContext_1->rowA_0)[6U];
            lo_2[6U] = lo_2[6U] * (*kernelContext_1->rowA_0)[6U];
            hi_2[6U] = hi_2[6U] * a_24;
        }
        if(7U < _S192)
        {
            float a_25 = (*kernelContext_1->rowA_0)[7U];
            lo_2[7U] = lo_2[7U] * (*kernelContext_1->rowA_0)[7U];
            hi_2[7U] = hi_2[7U] * a_25;
        }
        if(_S239 < _S195)
        {
            kw_13 = _S240;
            for(;;)
            {
                bool _S288 = kw_13 < _S257;
                if(_S288)
                {
                }
                else
                {
                    break;
                }
                thread array<uint, int(8)> vw_1;
                if(_S288)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        keys_2 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + kw_13)) * _S195 + _S239;
                    }
                    else
                    {
                        uint _S289 = c0_1 + kw_13;
                        uint _S290 = _S289 / kernelContext_1->p_0->pageSize_0;
                        uint _S291 = (*(kernelContext_1->table_0+(r_3 + _S290)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S292 = _S289 % kernelContext_1->p_0->pageSize_0;
                        keys_2 = (_S291 + _S292) * _S195 + _S239;
                    }
                    keys_2 = *(kernelContext_1->v_0+keys_2);
                }
                else
                {
                    keys_2 = 0U;
                }
                vw_1[0U] = keys_2;
                uint j_9 = kw_13 + 2U;
                if(j_9 < _S257)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        e_2 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_9)) * _S195 + _S239;
                    }
                    else
                    {
                        uint _S293 = c0_1 + j_9;
                        uint _S294 = _S293 / kernelContext_1->p_0->pageSize_0;
                        uint _S295 = (*(kernelContext_1->table_0+(r_3 + _S294)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S296 = _S293 % kernelContext_1->p_0->pageSize_0;
                        e_2 = (_S295 + _S296) * _S195 + _S239;
                    }
                    e_2 = *(kernelContext_1->v_0+e_2);
                }
                else
                {
                    e_2 = 0U;
                }
                vw_1[1U] = e_2;
                uint j_10 = kw_13 + 4U;
                if(j_10 < _S257)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        w_4 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_10)) * _S195 + _S239;
                    }
                    else
                    {
                        uint _S297 = c0_1 + j_10;
                        uint _S298 = _S297 / kernelContext_1->p_0->pageSize_0;
                        uint _S299 = (*(kernelContext_1->table_0+(r_3 + _S298)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S300 = _S297 % kernelContext_1->p_0->pageSize_0;
                        w_4 = (_S299 + _S300) * _S195 + _S239;
                    }
                    w_4 = *(kernelContext_1->v_0+w_4);
                }
                else
                {
                    w_4 = 0U;
                }
                vw_1[2U] = w_4;
                uint j_11 = kw_13 + 6U;
                if(j_11 < _S257)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        kw_12 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_11)) * _S195 + _S239;
                    }
                    else
                    {
                        uint _S301 = c0_1 + j_11;
                        uint _S302 = _S301 / kernelContext_1->p_0->pageSize_0;
                        uint _S303 = (*(kernelContext_1->table_0+(r_3 + _S302)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S304 = _S301 % kernelContext_1->p_0->pageSize_0;
                        kw_12 = (_S303 + _S304) * _S195 + _S239;
                    }
                    kw_12 = *(kernelContext_1->v_0+kw_12);
                }
                else
                {
                    kw_12 = 0U;
                }
                vw_1[3U] = kw_12;
                uint j_12 = kw_13 + 8U;
                if(j_12 < _S257)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        kw_11 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_12)) * _S195 + _S239;
                    }
                    else
                    {
                        uint _S305 = c0_1 + j_12;
                        uint _S306 = _S305 / kernelContext_1->p_0->pageSize_0;
                        uint _S307 = (*(kernelContext_1->table_0+(r_3 + _S306)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S308 = _S305 % kernelContext_1->p_0->pageSize_0;
                        kw_11 = (_S307 + _S308) * _S195 + _S239;
                    }
                    kw_11 = *(kernelContext_1->v_0+kw_11);
                }
                else
                {
                    kw_11 = 0U;
                }
                vw_1[4U] = kw_11;
                uint j_13 = kw_13 + 10U;
                if(j_13 < _S257)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        kw_10 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_13)) * _S195 + _S239;
                    }
                    else
                    {
                        uint _S309 = c0_1 + j_13;
                        uint _S310 = _S309 / kernelContext_1->p_0->pageSize_0;
                        uint _S311 = (*(kernelContext_1->table_0+(r_3 + _S310)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S312 = _S309 % kernelContext_1->p_0->pageSize_0;
                        kw_10 = (_S311 + _S312) * _S195 + _S239;
                    }
                    kw_10 = *(kernelContext_1->v_0+kw_10);
                }
                else
                {
                    kw_10 = 0U;
                }
                vw_1[5U] = kw_10;
                uint j_14 = kw_13 + 12U;
                if(j_14 < _S257)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        kw_9 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_14)) * _S195 + _S239;
                    }
                    else
                    {
                        uint _S313 = c0_1 + j_14;
                        uint _S314 = _S313 / kernelContext_1->p_0->pageSize_0;
                        uint _S315 = (*(kernelContext_1->table_0+(r_3 + _S314)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S316 = _S313 % kernelContext_1->p_0->pageSize_0;
                        kw_9 = (_S315 + _S316) * _S195 + _S239;
                    }
                    kw_9 = *(kernelContext_1->v_0+kw_9);
                }
                else
                {
                    kw_9 = 0U;
                }
                vw_1[6U] = kw_9;
                uint j_15 = kw_13 + 14U;
                if(j_15 < _S257)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        kw_8 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_15)) * _S195 + _S239;
                    }
                    else
                    {
                        uint _S317 = c0_1 + j_15;
                        uint _S318 = _S317 / kernelContext_1->p_0->pageSize_0;
                        uint _S319 = (*(kernelContext_1->table_0+(r_3 + _S318)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S320 = _S317 % kernelContext_1->p_0->pageSize_0;
                        kw_8 = (_S319 + _S320) * _S195 + _S239;
                    }
                    kw_8 = *(kernelContext_1->v_0+kw_8);
                }
                else
                {
                    kw_8 = 0U;
                }
                vw_1[7U] = kw_8;
                for(;;)
                {
                    for(;;)
                    {
                        for(;;)
                        {
                            if(kw_13 >= _S257)
                            {
                                _S256 = int(2);
                                visible_0 = false;
                                break;
                            }
                            float _S321 = attnLo_0(vw_1[0U]);
                            float _S322 = attnHi_0(vw_1[0U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        bool _S323 = 0U >= _S192;
                                        _S191 = _S323;
                                        if(_S323)
                                        {
                                            _S256 = int(5);
                                            break;
                                        }
                                        float pj_64 = (*kernelContext_1->ss_0)[kw_13];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[kw_13], _S321, lo_2[0U]);
                                        hi_2[0U] = fma(pj_64, _S322, hi_2[0U]);
                                        _S256 = int(7);
                                        break;
                                    }
                                    if(_S256 != int(7))
                                    {
                                        _S255 = _S256;
                                        break;
                                    }
                                    _S255 = int(6);
                                    break;
                                }
                                if(_S255 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S192)
                                        {
                                            _S254 = int(5);
                                            break;
                                        }
                                        float pj_65 = (*kernelContext_1->ss_0)[_S202 + kw_13];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S202 + kw_13], _S321, lo_2[1U]);
                                        hi_2[1U] = fma(pj_65, _S322, hi_2[1U]);
                                        _S254 = int(7);
                                        break;
                                    }
                                    if(_S254 != int(7))
                                    {
                                        _S253 = _S254;
                                        break;
                                    }
                                    _S253 = int(6);
                                    break;
                                }
                                if(_S253 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S192)
                                        {
                                            _S252 = int(5);
                                            break;
                                        }
                                        float pj_66 = (*kernelContext_1->ss_0)[2U * _S202 + kw_13];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S202 + kw_13], _S321, lo_2[2U]);
                                        hi_2[2U] = fma(pj_66, _S322, hi_2[2U]);
                                        _S252 = int(7);
                                        break;
                                    }
                                    if(_S252 != int(7))
                                    {
                                        _S251 = _S252;
                                        break;
                                    }
                                    _S251 = int(6);
                                    break;
                                }
                                if(_S251 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S192)
                                        {
                                            _S250 = int(5);
                                            break;
                                        }
                                        float pj_67 = (*kernelContext_1->ss_0)[3U * _S202 + kw_13];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S202 + kw_13], _S321, lo_2[3U]);
                                        hi_2[3U] = fma(pj_67, _S322, hi_2[3U]);
                                        _S250 = int(7);
                                        break;
                                    }
                                    if(_S250 != int(7))
                                    {
                                        _S249 = _S250;
                                        break;
                                    }
                                    _S249 = int(6);
                                    break;
                                }
                                if(_S249 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S192)
                                        {
                                            _S248 = int(5);
                                            break;
                                        }
                                        float pj_68 = (*kernelContext_1->ss_0)[4U * _S202 + kw_13];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S202 + kw_13], _S321, lo_2[4U]);
                                        hi_2[4U] = fma(pj_68, _S322, hi_2[4U]);
                                        _S248 = int(7);
                                        break;
                                    }
                                    if(_S248 != int(7))
                                    {
                                        _S247 = _S248;
                                        break;
                                    }
                                    _S247 = int(6);
                                    break;
                                }
                                if(_S247 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S192)
                                        {
                                            _S246 = int(5);
                                            break;
                                        }
                                        float pj_69 = (*kernelContext_1->ss_0)[5U * _S202 + kw_13];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S202 + kw_13], _S321, lo_2[5U]);
                                        hi_2[5U] = fma(pj_69, _S322, hi_2[5U]);
                                        _S246 = int(7);
                                        break;
                                    }
                                    if(_S246 != int(7))
                                    {
                                        _S245 = _S246;
                                        break;
                                    }
                                    _S245 = int(6);
                                    break;
                                }
                                if(_S245 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S192)
                                        {
                                            _S244 = int(5);
                                            break;
                                        }
                                        float pj_70 = (*kernelContext_1->ss_0)[6U * _S202 + kw_13];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S202 + kw_13], _S321, lo_2[6U]);
                                        hi_2[6U] = fma(pj_70, _S322, hi_2[6U]);
                                        _S244 = int(7);
                                        break;
                                    }
                                    if(_S244 != int(7))
                                    {
                                        _S243 = _S244;
                                        break;
                                    }
                                    _S243 = int(6);
                                    break;
                                }
                                if(_S243 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S192)
                                        {
                                            _S242 = int(5);
                                            break;
                                        }
                                        float pj_71 = (*kernelContext_1->ss_0)[7U * _S202 + kw_13];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S202 + kw_13], _S321, lo_2[7U]);
                                        hi_2[7U] = fma(pj_71, _S322, hi_2[7U]);
                                        _S242 = int(7);
                                        break;
                                    }
                                    if(_S242 != int(7))
                                    {
                                        _S241 = _S242;
                                        break;
                                    }
                                    _S241 = int(6);
                                    break;
                                }
                                if(_S241 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S256 = int(4);
                            visible_0 = _S191;
                            break;
                        }
                        if(_S256 != int(4))
                        {
                            _S255 = _S256;
                            break;
                        }
                        _S255 = int(3);
                        break;
                    }
                    if(_S255 != int(3))
                    {
                        break;
                    }
                    int _S324;
                    int _S325;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_9 >= _S257)
                            {
                                _S254 = int(2);
                                break;
                            }
                            float _S326 = attnLo_0(vw_1[1U]);
                            float _S327 = attnHi_0(vw_1[1U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S254 = int(5);
                                            break;
                                        }
                                        float pj_72 = (*kernelContext_1->ss_0)[j_9];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_9], _S326, lo_2[0U]);
                                        hi_2[0U] = fma(pj_72, _S327, hi_2[0U]);
                                        _S254 = int(7);
                                        break;
                                    }
                                    if(_S254 != int(7))
                                    {
                                        _S253 = _S254;
                                        break;
                                    }
                                    _S253 = int(6);
                                    break;
                                }
                                if(_S253 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S192)
                                        {
                                            _S252 = int(5);
                                            break;
                                        }
                                        float pj_73 = (*kernelContext_1->ss_0)[_S202 + j_9];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S202 + j_9], _S326, lo_2[1U]);
                                        hi_2[1U] = fma(pj_73, _S327, hi_2[1U]);
                                        _S252 = int(7);
                                        break;
                                    }
                                    if(_S252 != int(7))
                                    {
                                        _S251 = _S252;
                                        break;
                                    }
                                    _S251 = int(6);
                                    break;
                                }
                                if(_S251 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S192)
                                        {
                                            _S250 = int(5);
                                            break;
                                        }
                                        float pj_74 = (*kernelContext_1->ss_0)[2U * _S202 + j_9];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S202 + j_9], _S326, lo_2[2U]);
                                        hi_2[2U] = fma(pj_74, _S327, hi_2[2U]);
                                        _S250 = int(7);
                                        break;
                                    }
                                    if(_S250 != int(7))
                                    {
                                        _S249 = _S250;
                                        break;
                                    }
                                    _S249 = int(6);
                                    break;
                                }
                                if(_S249 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S192)
                                        {
                                            _S248 = int(5);
                                            break;
                                        }
                                        float pj_75 = (*kernelContext_1->ss_0)[3U * _S202 + j_9];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S202 + j_9], _S326, lo_2[3U]);
                                        hi_2[3U] = fma(pj_75, _S327, hi_2[3U]);
                                        _S248 = int(7);
                                        break;
                                    }
                                    if(_S248 != int(7))
                                    {
                                        _S247 = _S248;
                                        break;
                                    }
                                    _S247 = int(6);
                                    break;
                                }
                                if(_S247 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S192)
                                        {
                                            _S246 = int(5);
                                            break;
                                        }
                                        float pj_76 = (*kernelContext_1->ss_0)[4U * _S202 + j_9];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S202 + j_9], _S326, lo_2[4U]);
                                        hi_2[4U] = fma(pj_76, _S327, hi_2[4U]);
                                        _S246 = int(7);
                                        break;
                                    }
                                    if(_S246 != int(7))
                                    {
                                        _S245 = _S246;
                                        break;
                                    }
                                    _S245 = int(6);
                                    break;
                                }
                                if(_S245 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S192)
                                        {
                                            _S244 = int(5);
                                            break;
                                        }
                                        float pj_77 = (*kernelContext_1->ss_0)[5U * _S202 + j_9];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S202 + j_9], _S326, lo_2[5U]);
                                        hi_2[5U] = fma(pj_77, _S327, hi_2[5U]);
                                        _S244 = int(7);
                                        break;
                                    }
                                    if(_S244 != int(7))
                                    {
                                        _S243 = _S244;
                                        break;
                                    }
                                    _S243 = int(6);
                                    break;
                                }
                                if(_S243 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S192)
                                        {
                                            _S242 = int(5);
                                            break;
                                        }
                                        float pj_78 = (*kernelContext_1->ss_0)[6U * _S202 + j_9];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S202 + j_9], _S326, lo_2[6U]);
                                        hi_2[6U] = fma(pj_78, _S327, hi_2[6U]);
                                        _S242 = int(7);
                                        break;
                                    }
                                    if(_S242 != int(7))
                                    {
                                        _S241 = _S242;
                                        break;
                                    }
                                    _S241 = int(6);
                                    break;
                                }
                                if(_S241 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S192)
                                        {
                                            _S325 = int(5);
                                            break;
                                        }
                                        float pj_79 = (*kernelContext_1->ss_0)[7U * _S202 + j_9];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S202 + j_9], _S326, lo_2[7U]);
                                        hi_2[7U] = fma(pj_79, _S327, hi_2[7U]);
                                        _S325 = int(7);
                                        break;
                                    }
                                    if(_S325 != int(7))
                                    {
                                        _S324 = _S325;
                                        break;
                                    }
                                    _S324 = int(6);
                                    break;
                                }
                                if(_S324 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S254 = int(4);
                            break;
                        }
                        if(_S254 != int(4))
                        {
                            _S253 = _S254;
                            break;
                        }
                        _S253 = int(3);
                        break;
                    }
                    if(_S253 != int(3))
                    {
                        break;
                    }
                    int _S328;
                    int _S329;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_10 >= _S257)
                            {
                                _S252 = int(2);
                                break;
                            }
                            float _S330 = attnLo_0(vw_1[2U]);
                            float _S331 = attnHi_0(vw_1[2U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S252 = int(5);
                                            break;
                                        }
                                        float pj_80 = (*kernelContext_1->ss_0)[j_10];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_10], _S330, lo_2[0U]);
                                        hi_2[0U] = fma(pj_80, _S331, hi_2[0U]);
                                        _S252 = int(7);
                                        break;
                                    }
                                    if(_S252 != int(7))
                                    {
                                        _S251 = _S252;
                                        break;
                                    }
                                    _S251 = int(6);
                                    break;
                                }
                                if(_S251 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S192)
                                        {
                                            _S250 = int(5);
                                            break;
                                        }
                                        float pj_81 = (*kernelContext_1->ss_0)[_S202 + j_10];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S202 + j_10], _S330, lo_2[1U]);
                                        hi_2[1U] = fma(pj_81, _S331, hi_2[1U]);
                                        _S250 = int(7);
                                        break;
                                    }
                                    if(_S250 != int(7))
                                    {
                                        _S249 = _S250;
                                        break;
                                    }
                                    _S249 = int(6);
                                    break;
                                }
                                if(_S249 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S192)
                                        {
                                            _S248 = int(5);
                                            break;
                                        }
                                        float pj_82 = (*kernelContext_1->ss_0)[2U * _S202 + j_10];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S202 + j_10], _S330, lo_2[2U]);
                                        hi_2[2U] = fma(pj_82, _S331, hi_2[2U]);
                                        _S248 = int(7);
                                        break;
                                    }
                                    if(_S248 != int(7))
                                    {
                                        _S247 = _S248;
                                        break;
                                    }
                                    _S247 = int(6);
                                    break;
                                }
                                if(_S247 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S192)
                                        {
                                            _S246 = int(5);
                                            break;
                                        }
                                        float pj_83 = (*kernelContext_1->ss_0)[3U * _S202 + j_10];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S202 + j_10], _S330, lo_2[3U]);
                                        hi_2[3U] = fma(pj_83, _S331, hi_2[3U]);
                                        _S246 = int(7);
                                        break;
                                    }
                                    if(_S246 != int(7))
                                    {
                                        _S245 = _S246;
                                        break;
                                    }
                                    _S245 = int(6);
                                    break;
                                }
                                if(_S245 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S192)
                                        {
                                            _S244 = int(5);
                                            break;
                                        }
                                        float pj_84 = (*kernelContext_1->ss_0)[4U * _S202 + j_10];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S202 + j_10], _S330, lo_2[4U]);
                                        hi_2[4U] = fma(pj_84, _S331, hi_2[4U]);
                                        _S244 = int(7);
                                        break;
                                    }
                                    if(_S244 != int(7))
                                    {
                                        _S243 = _S244;
                                        break;
                                    }
                                    _S243 = int(6);
                                    break;
                                }
                                if(_S243 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S192)
                                        {
                                            _S242 = int(5);
                                            break;
                                        }
                                        float pj_85 = (*kernelContext_1->ss_0)[5U * _S202 + j_10];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S202 + j_10], _S330, lo_2[5U]);
                                        hi_2[5U] = fma(pj_85, _S331, hi_2[5U]);
                                        _S242 = int(7);
                                        break;
                                    }
                                    if(_S242 != int(7))
                                    {
                                        _S241 = _S242;
                                        break;
                                    }
                                    _S241 = int(6);
                                    break;
                                }
                                if(_S241 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S192)
                                        {
                                            _S325 = int(5);
                                            break;
                                        }
                                        float pj_86 = (*kernelContext_1->ss_0)[6U * _S202 + j_10];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S202 + j_10], _S330, lo_2[6U]);
                                        hi_2[6U] = fma(pj_86, _S331, hi_2[6U]);
                                        _S325 = int(7);
                                        break;
                                    }
                                    if(_S325 != int(7))
                                    {
                                        _S324 = _S325;
                                        break;
                                    }
                                    _S324 = int(6);
                                    break;
                                }
                                if(_S324 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S192)
                                        {
                                            _S329 = int(5);
                                            break;
                                        }
                                        float pj_87 = (*kernelContext_1->ss_0)[7U * _S202 + j_10];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S202 + j_10], _S330, lo_2[7U]);
                                        hi_2[7U] = fma(pj_87, _S331, hi_2[7U]);
                                        _S329 = int(7);
                                        break;
                                    }
                                    if(_S329 != int(7))
                                    {
                                        _S328 = _S329;
                                        break;
                                    }
                                    _S328 = int(6);
                                    break;
                                }
                                if(_S328 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S252 = int(4);
                            break;
                        }
                        if(_S252 != int(4))
                        {
                            _S251 = _S252;
                            break;
                        }
                        _S251 = int(3);
                        break;
                    }
                    if(_S251 != int(3))
                    {
                        break;
                    }
                    int _S332;
                    int _S333;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_11 >= _S257)
                            {
                                _S250 = int(2);
                                break;
                            }
                            float _S334 = attnLo_0(vw_1[3U]);
                            float _S335 = attnHi_0(vw_1[3U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S250 = int(5);
                                            break;
                                        }
                                        float pj_88 = (*kernelContext_1->ss_0)[j_11];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_11], _S334, lo_2[0U]);
                                        hi_2[0U] = fma(pj_88, _S335, hi_2[0U]);
                                        _S250 = int(7);
                                        break;
                                    }
                                    if(_S250 != int(7))
                                    {
                                        _S249 = _S250;
                                        break;
                                    }
                                    _S249 = int(6);
                                    break;
                                }
                                if(_S249 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S192)
                                        {
                                            _S248 = int(5);
                                            break;
                                        }
                                        float pj_89 = (*kernelContext_1->ss_0)[_S202 + j_11];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S202 + j_11], _S334, lo_2[1U]);
                                        hi_2[1U] = fma(pj_89, _S335, hi_2[1U]);
                                        _S248 = int(7);
                                        break;
                                    }
                                    if(_S248 != int(7))
                                    {
                                        _S247 = _S248;
                                        break;
                                    }
                                    _S247 = int(6);
                                    break;
                                }
                                if(_S247 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S192)
                                        {
                                            _S246 = int(5);
                                            break;
                                        }
                                        float pj_90 = (*kernelContext_1->ss_0)[2U * _S202 + j_11];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S202 + j_11], _S334, lo_2[2U]);
                                        hi_2[2U] = fma(pj_90, _S335, hi_2[2U]);
                                        _S246 = int(7);
                                        break;
                                    }
                                    if(_S246 != int(7))
                                    {
                                        _S245 = _S246;
                                        break;
                                    }
                                    _S245 = int(6);
                                    break;
                                }
                                if(_S245 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S192)
                                        {
                                            _S244 = int(5);
                                            break;
                                        }
                                        float pj_91 = (*kernelContext_1->ss_0)[3U * _S202 + j_11];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S202 + j_11], _S334, lo_2[3U]);
                                        hi_2[3U] = fma(pj_91, _S335, hi_2[3U]);
                                        _S244 = int(7);
                                        break;
                                    }
                                    if(_S244 != int(7))
                                    {
                                        _S243 = _S244;
                                        break;
                                    }
                                    _S243 = int(6);
                                    break;
                                }
                                if(_S243 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S192)
                                        {
                                            _S242 = int(5);
                                            break;
                                        }
                                        float pj_92 = (*kernelContext_1->ss_0)[4U * _S202 + j_11];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S202 + j_11], _S334, lo_2[4U]);
                                        hi_2[4U] = fma(pj_92, _S335, hi_2[4U]);
                                        _S242 = int(7);
                                        break;
                                    }
                                    if(_S242 != int(7))
                                    {
                                        _S241 = _S242;
                                        break;
                                    }
                                    _S241 = int(6);
                                    break;
                                }
                                if(_S241 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S192)
                                        {
                                            _S325 = int(5);
                                            break;
                                        }
                                        float pj_93 = (*kernelContext_1->ss_0)[5U * _S202 + j_11];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S202 + j_11], _S334, lo_2[5U]);
                                        hi_2[5U] = fma(pj_93, _S335, hi_2[5U]);
                                        _S325 = int(7);
                                        break;
                                    }
                                    if(_S325 != int(7))
                                    {
                                        _S324 = _S325;
                                        break;
                                    }
                                    _S324 = int(6);
                                    break;
                                }
                                if(_S324 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S192)
                                        {
                                            _S329 = int(5);
                                            break;
                                        }
                                        float pj_94 = (*kernelContext_1->ss_0)[6U * _S202 + j_11];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S202 + j_11], _S334, lo_2[6U]);
                                        hi_2[6U] = fma(pj_94, _S335, hi_2[6U]);
                                        _S329 = int(7);
                                        break;
                                    }
                                    if(_S329 != int(7))
                                    {
                                        _S328 = _S329;
                                        break;
                                    }
                                    _S328 = int(6);
                                    break;
                                }
                                if(_S328 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S192)
                                        {
                                            _S333 = int(5);
                                            break;
                                        }
                                        float pj_95 = (*kernelContext_1->ss_0)[7U * _S202 + j_11];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S202 + j_11], _S334, lo_2[7U]);
                                        hi_2[7U] = fma(pj_95, _S335, hi_2[7U]);
                                        _S333 = int(7);
                                        break;
                                    }
                                    if(_S333 != int(7))
                                    {
                                        _S332 = _S333;
                                        break;
                                    }
                                    _S332 = int(6);
                                    break;
                                }
                                if(_S332 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S250 = int(4);
                            break;
                        }
                        if(_S250 != int(4))
                        {
                            _S249 = _S250;
                            break;
                        }
                        _S249 = int(3);
                        break;
                    }
                    if(_S249 != int(3))
                    {
                        break;
                    }
                    int _S336;
                    int _S337;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_12 >= _S257)
                            {
                                _S248 = int(2);
                                break;
                            }
                            float _S338 = attnLo_0(vw_1[4U]);
                            float _S339 = attnHi_0(vw_1[4U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S248 = int(5);
                                            break;
                                        }
                                        float pj_96 = (*kernelContext_1->ss_0)[j_12];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_12], _S338, lo_2[0U]);
                                        hi_2[0U] = fma(pj_96, _S339, hi_2[0U]);
                                        _S248 = int(7);
                                        break;
                                    }
                                    if(_S248 != int(7))
                                    {
                                        _S247 = _S248;
                                        break;
                                    }
                                    _S247 = int(6);
                                    break;
                                }
                                if(_S247 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S192)
                                        {
                                            _S246 = int(5);
                                            break;
                                        }
                                        float pj_97 = (*kernelContext_1->ss_0)[_S202 + j_12];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S202 + j_12], _S338, lo_2[1U]);
                                        hi_2[1U] = fma(pj_97, _S339, hi_2[1U]);
                                        _S246 = int(7);
                                        break;
                                    }
                                    if(_S246 != int(7))
                                    {
                                        _S245 = _S246;
                                        break;
                                    }
                                    _S245 = int(6);
                                    break;
                                }
                                if(_S245 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S192)
                                        {
                                            _S244 = int(5);
                                            break;
                                        }
                                        float pj_98 = (*kernelContext_1->ss_0)[2U * _S202 + j_12];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S202 + j_12], _S338, lo_2[2U]);
                                        hi_2[2U] = fma(pj_98, _S339, hi_2[2U]);
                                        _S244 = int(7);
                                        break;
                                    }
                                    if(_S244 != int(7))
                                    {
                                        _S243 = _S244;
                                        break;
                                    }
                                    _S243 = int(6);
                                    break;
                                }
                                if(_S243 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S192)
                                        {
                                            _S242 = int(5);
                                            break;
                                        }
                                        float pj_99 = (*kernelContext_1->ss_0)[3U * _S202 + j_12];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S202 + j_12], _S338, lo_2[3U]);
                                        hi_2[3U] = fma(pj_99, _S339, hi_2[3U]);
                                        _S242 = int(7);
                                        break;
                                    }
                                    if(_S242 != int(7))
                                    {
                                        _S241 = _S242;
                                        break;
                                    }
                                    _S241 = int(6);
                                    break;
                                }
                                if(_S241 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S192)
                                        {
                                            _S325 = int(5);
                                            break;
                                        }
                                        float pj_100 = (*kernelContext_1->ss_0)[4U * _S202 + j_12];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S202 + j_12], _S338, lo_2[4U]);
                                        hi_2[4U] = fma(pj_100, _S339, hi_2[4U]);
                                        _S325 = int(7);
                                        break;
                                    }
                                    if(_S325 != int(7))
                                    {
                                        _S324 = _S325;
                                        break;
                                    }
                                    _S324 = int(6);
                                    break;
                                }
                                if(_S324 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S192)
                                        {
                                            _S329 = int(5);
                                            break;
                                        }
                                        float pj_101 = (*kernelContext_1->ss_0)[5U * _S202 + j_12];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S202 + j_12], _S338, lo_2[5U]);
                                        hi_2[5U] = fma(pj_101, _S339, hi_2[5U]);
                                        _S329 = int(7);
                                        break;
                                    }
                                    if(_S329 != int(7))
                                    {
                                        _S328 = _S329;
                                        break;
                                    }
                                    _S328 = int(6);
                                    break;
                                }
                                if(_S328 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S192)
                                        {
                                            _S333 = int(5);
                                            break;
                                        }
                                        float pj_102 = (*kernelContext_1->ss_0)[6U * _S202 + j_12];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S202 + j_12], _S338, lo_2[6U]);
                                        hi_2[6U] = fma(pj_102, _S339, hi_2[6U]);
                                        _S333 = int(7);
                                        break;
                                    }
                                    if(_S333 != int(7))
                                    {
                                        _S332 = _S333;
                                        break;
                                    }
                                    _S332 = int(6);
                                    break;
                                }
                                if(_S332 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S192)
                                        {
                                            _S337 = int(5);
                                            break;
                                        }
                                        float pj_103 = (*kernelContext_1->ss_0)[7U * _S202 + j_12];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S202 + j_12], _S338, lo_2[7U]);
                                        hi_2[7U] = fma(pj_103, _S339, hi_2[7U]);
                                        _S337 = int(7);
                                        break;
                                    }
                                    if(_S337 != int(7))
                                    {
                                        _S336 = _S337;
                                        break;
                                    }
                                    _S336 = int(6);
                                    break;
                                }
                                if(_S336 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S248 = int(4);
                            break;
                        }
                        if(_S248 != int(4))
                        {
                            _S247 = _S248;
                            break;
                        }
                        _S247 = int(3);
                        break;
                    }
                    if(_S247 != int(3))
                    {
                        break;
                    }
                    int _S340;
                    int _S341;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_13 >= _S257)
                            {
                                _S246 = int(2);
                                break;
                            }
                            float _S342 = attnLo_0(vw_1[5U]);
                            float _S343 = attnHi_0(vw_1[5U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S246 = int(5);
                                            break;
                                        }
                                        float pj_104 = (*kernelContext_1->ss_0)[j_13];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_13], _S342, lo_2[0U]);
                                        hi_2[0U] = fma(pj_104, _S343, hi_2[0U]);
                                        _S246 = int(7);
                                        break;
                                    }
                                    if(_S246 != int(7))
                                    {
                                        _S245 = _S246;
                                        break;
                                    }
                                    _S245 = int(6);
                                    break;
                                }
                                if(_S245 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S192)
                                        {
                                            _S244 = int(5);
                                            break;
                                        }
                                        float pj_105 = (*kernelContext_1->ss_0)[_S202 + j_13];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S202 + j_13], _S342, lo_2[1U]);
                                        hi_2[1U] = fma(pj_105, _S343, hi_2[1U]);
                                        _S244 = int(7);
                                        break;
                                    }
                                    if(_S244 != int(7))
                                    {
                                        _S243 = _S244;
                                        break;
                                    }
                                    _S243 = int(6);
                                    break;
                                }
                                if(_S243 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S192)
                                        {
                                            _S242 = int(5);
                                            break;
                                        }
                                        float pj_106 = (*kernelContext_1->ss_0)[2U * _S202 + j_13];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S202 + j_13], _S342, lo_2[2U]);
                                        hi_2[2U] = fma(pj_106, _S343, hi_2[2U]);
                                        _S242 = int(7);
                                        break;
                                    }
                                    if(_S242 != int(7))
                                    {
                                        _S241 = _S242;
                                        break;
                                    }
                                    _S241 = int(6);
                                    break;
                                }
                                if(_S241 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S192)
                                        {
                                            _S325 = int(5);
                                            break;
                                        }
                                        float pj_107 = (*kernelContext_1->ss_0)[3U * _S202 + j_13];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S202 + j_13], _S342, lo_2[3U]);
                                        hi_2[3U] = fma(pj_107, _S343, hi_2[3U]);
                                        _S325 = int(7);
                                        break;
                                    }
                                    if(_S325 != int(7))
                                    {
                                        _S324 = _S325;
                                        break;
                                    }
                                    _S324 = int(6);
                                    break;
                                }
                                if(_S324 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S192)
                                        {
                                            _S329 = int(5);
                                            break;
                                        }
                                        float pj_108 = (*kernelContext_1->ss_0)[4U * _S202 + j_13];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S202 + j_13], _S342, lo_2[4U]);
                                        hi_2[4U] = fma(pj_108, _S343, hi_2[4U]);
                                        _S329 = int(7);
                                        break;
                                    }
                                    if(_S329 != int(7))
                                    {
                                        _S328 = _S329;
                                        break;
                                    }
                                    _S328 = int(6);
                                    break;
                                }
                                if(_S328 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S192)
                                        {
                                            _S333 = int(5);
                                            break;
                                        }
                                        float pj_109 = (*kernelContext_1->ss_0)[5U * _S202 + j_13];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S202 + j_13], _S342, lo_2[5U]);
                                        hi_2[5U] = fma(pj_109, _S343, hi_2[5U]);
                                        _S333 = int(7);
                                        break;
                                    }
                                    if(_S333 != int(7))
                                    {
                                        _S332 = _S333;
                                        break;
                                    }
                                    _S332 = int(6);
                                    break;
                                }
                                if(_S332 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S192)
                                        {
                                            _S337 = int(5);
                                            break;
                                        }
                                        float pj_110 = (*kernelContext_1->ss_0)[6U * _S202 + j_13];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S202 + j_13], _S342, lo_2[6U]);
                                        hi_2[6U] = fma(pj_110, _S343, hi_2[6U]);
                                        _S337 = int(7);
                                        break;
                                    }
                                    if(_S337 != int(7))
                                    {
                                        _S336 = _S337;
                                        break;
                                    }
                                    _S336 = int(6);
                                    break;
                                }
                                if(_S336 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S192)
                                        {
                                            _S341 = int(5);
                                            break;
                                        }
                                        float pj_111 = (*kernelContext_1->ss_0)[7U * _S202 + j_13];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S202 + j_13], _S342, lo_2[7U]);
                                        hi_2[7U] = fma(pj_111, _S343, hi_2[7U]);
                                        _S341 = int(7);
                                        break;
                                    }
                                    if(_S341 != int(7))
                                    {
                                        _S340 = _S341;
                                        break;
                                    }
                                    _S340 = int(6);
                                    break;
                                }
                                if(_S340 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S246 = int(4);
                            break;
                        }
                        if(_S246 != int(4))
                        {
                            _S245 = _S246;
                            break;
                        }
                        _S245 = int(3);
                        break;
                    }
                    if(_S245 != int(3))
                    {
                        break;
                    }
                    int _S344;
                    int _S345;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_14 >= _S257)
                            {
                                _S244 = int(2);
                                break;
                            }
                            float _S346 = attnLo_0(vw_1[6U]);
                            float _S347 = attnHi_0(vw_1[6U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S244 = int(5);
                                            break;
                                        }
                                        float pj_112 = (*kernelContext_1->ss_0)[j_14];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_14], _S346, lo_2[0U]);
                                        hi_2[0U] = fma(pj_112, _S347, hi_2[0U]);
                                        _S244 = int(7);
                                        break;
                                    }
                                    if(_S244 != int(7))
                                    {
                                        _S243 = _S244;
                                        break;
                                    }
                                    _S243 = int(6);
                                    break;
                                }
                                if(_S243 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S192)
                                        {
                                            _S242 = int(5);
                                            break;
                                        }
                                        float pj_113 = (*kernelContext_1->ss_0)[_S202 + j_14];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S202 + j_14], _S346, lo_2[1U]);
                                        hi_2[1U] = fma(pj_113, _S347, hi_2[1U]);
                                        _S242 = int(7);
                                        break;
                                    }
                                    if(_S242 != int(7))
                                    {
                                        _S241 = _S242;
                                        break;
                                    }
                                    _S241 = int(6);
                                    break;
                                }
                                if(_S241 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S192)
                                        {
                                            _S325 = int(5);
                                            break;
                                        }
                                        float pj_114 = (*kernelContext_1->ss_0)[2U * _S202 + j_14];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S202 + j_14], _S346, lo_2[2U]);
                                        hi_2[2U] = fma(pj_114, _S347, hi_2[2U]);
                                        _S325 = int(7);
                                        break;
                                    }
                                    if(_S325 != int(7))
                                    {
                                        _S324 = _S325;
                                        break;
                                    }
                                    _S324 = int(6);
                                    break;
                                }
                                if(_S324 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S192)
                                        {
                                            _S329 = int(5);
                                            break;
                                        }
                                        float pj_115 = (*kernelContext_1->ss_0)[3U * _S202 + j_14];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S202 + j_14], _S346, lo_2[3U]);
                                        hi_2[3U] = fma(pj_115, _S347, hi_2[3U]);
                                        _S329 = int(7);
                                        break;
                                    }
                                    if(_S329 != int(7))
                                    {
                                        _S328 = _S329;
                                        break;
                                    }
                                    _S328 = int(6);
                                    break;
                                }
                                if(_S328 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S192)
                                        {
                                            _S333 = int(5);
                                            break;
                                        }
                                        float pj_116 = (*kernelContext_1->ss_0)[4U * _S202 + j_14];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S202 + j_14], _S346, lo_2[4U]);
                                        hi_2[4U] = fma(pj_116, _S347, hi_2[4U]);
                                        _S333 = int(7);
                                        break;
                                    }
                                    if(_S333 != int(7))
                                    {
                                        _S332 = _S333;
                                        break;
                                    }
                                    _S332 = int(6);
                                    break;
                                }
                                if(_S332 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S192)
                                        {
                                            _S337 = int(5);
                                            break;
                                        }
                                        float pj_117 = (*kernelContext_1->ss_0)[5U * _S202 + j_14];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S202 + j_14], _S346, lo_2[5U]);
                                        hi_2[5U] = fma(pj_117, _S347, hi_2[5U]);
                                        _S337 = int(7);
                                        break;
                                    }
                                    if(_S337 != int(7))
                                    {
                                        _S336 = _S337;
                                        break;
                                    }
                                    _S336 = int(6);
                                    break;
                                }
                                if(_S336 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S192)
                                        {
                                            _S341 = int(5);
                                            break;
                                        }
                                        float pj_118 = (*kernelContext_1->ss_0)[6U * _S202 + j_14];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S202 + j_14], _S346, lo_2[6U]);
                                        hi_2[6U] = fma(pj_118, _S347, hi_2[6U]);
                                        _S341 = int(7);
                                        break;
                                    }
                                    if(_S341 != int(7))
                                    {
                                        _S340 = _S341;
                                        break;
                                    }
                                    _S340 = int(6);
                                    break;
                                }
                                if(_S340 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S192)
                                        {
                                            _S345 = int(5);
                                            break;
                                        }
                                        float pj_119 = (*kernelContext_1->ss_0)[7U * _S202 + j_14];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S202 + j_14], _S346, lo_2[7U]);
                                        hi_2[7U] = fma(pj_119, _S347, hi_2[7U]);
                                        _S345 = int(7);
                                        break;
                                    }
                                    if(_S345 != int(7))
                                    {
                                        _S344 = _S345;
                                        break;
                                    }
                                    _S344 = int(6);
                                    break;
                                }
                                if(_S344 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S244 = int(4);
                            break;
                        }
                        if(_S244 != int(4))
                        {
                            _S243 = _S244;
                            break;
                        }
                        _S243 = int(3);
                        break;
                    }
                    if(_S243 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_15 >= _S257)
                            {
                                _S242 = int(2);
                                break;
                            }
                            float _S348 = attnLo_0(vw_1[7U]);
                            float _S349 = attnHi_0(vw_1[7U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S242 = int(5);
                                            break;
                                        }
                                        float pj_120 = (*kernelContext_1->ss_0)[j_15];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_15], _S348, lo_2[0U]);
                                        hi_2[0U] = fma(pj_120, _S349, hi_2[0U]);
                                        _S242 = int(7);
                                        break;
                                    }
                                    if(_S242 != int(7))
                                    {
                                        _S241 = _S242;
                                        break;
                                    }
                                    _S241 = int(6);
                                    break;
                                }
                                if(_S241 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S192)
                                        {
                                            _S325 = int(5);
                                            break;
                                        }
                                        float pj_121 = (*kernelContext_1->ss_0)[_S202 + j_15];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S202 + j_15], _S348, lo_2[1U]);
                                        hi_2[1U] = fma(pj_121, _S349, hi_2[1U]);
                                        _S325 = int(7);
                                        break;
                                    }
                                    if(_S325 != int(7))
                                    {
                                        _S324 = _S325;
                                        break;
                                    }
                                    _S324 = int(6);
                                    break;
                                }
                                if(_S324 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S192)
                                        {
                                            _S329 = int(5);
                                            break;
                                        }
                                        float pj_122 = (*kernelContext_1->ss_0)[2U * _S202 + j_15];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S202 + j_15], _S348, lo_2[2U]);
                                        hi_2[2U] = fma(pj_122, _S349, hi_2[2U]);
                                        _S329 = int(7);
                                        break;
                                    }
                                    if(_S329 != int(7))
                                    {
                                        _S328 = _S329;
                                        break;
                                    }
                                    _S328 = int(6);
                                    break;
                                }
                                if(_S328 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S192)
                                        {
                                            _S333 = int(5);
                                            break;
                                        }
                                        float pj_123 = (*kernelContext_1->ss_0)[3U * _S202 + j_15];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S202 + j_15], _S348, lo_2[3U]);
                                        hi_2[3U] = fma(pj_123, _S349, hi_2[3U]);
                                        _S333 = int(7);
                                        break;
                                    }
                                    if(_S333 != int(7))
                                    {
                                        _S332 = _S333;
                                        break;
                                    }
                                    _S332 = int(6);
                                    break;
                                }
                                if(_S332 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S192)
                                        {
                                            _S337 = int(5);
                                            break;
                                        }
                                        float pj_124 = (*kernelContext_1->ss_0)[4U * _S202 + j_15];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S202 + j_15], _S348, lo_2[4U]);
                                        hi_2[4U] = fma(pj_124, _S349, hi_2[4U]);
                                        _S337 = int(7);
                                        break;
                                    }
                                    if(_S337 != int(7))
                                    {
                                        _S336 = _S337;
                                        break;
                                    }
                                    _S336 = int(6);
                                    break;
                                }
                                if(_S336 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S192)
                                        {
                                            _S341 = int(5);
                                            break;
                                        }
                                        float pj_125 = (*kernelContext_1->ss_0)[5U * _S202 + j_15];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S202 + j_15], _S348, lo_2[5U]);
                                        hi_2[5U] = fma(pj_125, _S349, hi_2[5U]);
                                        _S341 = int(7);
                                        break;
                                    }
                                    if(_S341 != int(7))
                                    {
                                        _S340 = _S341;
                                        break;
                                    }
                                    _S340 = int(6);
                                    break;
                                }
                                if(_S340 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S192)
                                        {
                                            _S345 = int(5);
                                            break;
                                        }
                                        float pj_126 = (*kernelContext_1->ss_0)[6U * _S202 + j_15];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S202 + j_15], _S348, lo_2[6U]);
                                        hi_2[6U] = fma(pj_126, _S349, hi_2[6U]);
                                        _S345 = int(7);
                                        break;
                                    }
                                    if(_S345 != int(7))
                                    {
                                        _S344 = _S345;
                                        break;
                                    }
                                    _S344 = int(6);
                                    break;
                                }
                                if(_S344 != int(6))
                                {
                                    break;
                                }
                                int _S350;
                                for(;;)
                                {
                                    int _S351;
                                    for(;;)
                                    {
                                        if(7U >= _S192)
                                        {
                                            _S351 = int(5);
                                            break;
                                        }
                                        float pj_127 = (*kernelContext_1->ss_0)[7U * _S202 + j_15];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S202 + j_15], _S348, lo_2[7U]);
                                        hi_2[7U] = fma(pj_127, _S349, hi_2[7U]);
                                        _S351 = int(7);
                                        break;
                                    }
                                    if(_S351 != int(7))
                                    {
                                        _S350 = _S351;
                                        break;
                                    }
                                    _S350 = int(6);
                                    break;
                                }
                                if(_S350 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S242 = int(4);
                            break;
                        }
                        if(_S242 != int(4))
                        {
                            _S241 = _S242;
                            break;
                        }
                        _S241 = int(3);
                        break;
                    }
                    if(_S241 != int(3))
                    {
                        break;
                    }
                    break;
                }
                kw_13 = kw_13 + 16U;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0_1 = c0_1 + _S202;
    }
    r_3 = 0U;
    for(;;)
    {
        if(r_3 < _S192)
        {
        }
        else
        {
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(0U == r_3)
        {
            m_2 = lo_2[0U];
            sum_3 = hi_2[0U];
        }
        else
        {
            m_2 = 0.0;
            sum_3 = 0.0;
        }
        float b_11;
        if(1U == r_3)
        {
            w_5 = lo_2[1U];
            b_11 = hi_2[1U];
        }
        else
        {
            w_5 = m_2;
            b_11 = sum_3;
        }
        float a_26;
        float b_12;
        if(2U == r_3)
        {
            a_26 = lo_2[2U];
            b_12 = hi_2[2U];
        }
        else
        {
            a_26 = w_5;
            b_12 = b_11;
        }
        float a_27;
        float b_13;
        if(3U == r_3)
        {
            a_27 = lo_2[3U];
            b_13 = hi_2[3U];
        }
        else
        {
            a_27 = a_26;
            b_13 = b_12;
        }
        float a_28;
        float b_14;
        if(4U == r_3)
        {
            a_28 = lo_2[4U];
            b_14 = hi_2[4U];
        }
        else
        {
            a_28 = a_27;
            b_14 = b_13;
        }
        float a_29;
        float b_15;
        if(5U == r_3)
        {
            a_29 = lo_2[5U];
            b_15 = hi_2[5U];
        }
        else
        {
            a_29 = a_28;
            b_15 = b_14;
        }
        float a_30;
        float b_16;
        if(6U == r_3)
        {
            a_30 = lo_2[6U];
            b_16 = hi_2[6U];
        }
        else
        {
            a_30 = a_29;
            b_16 = b_15;
        }
        float a_31;
        float b_17;
        if(7U == r_3)
        {
            a_31 = lo_2[7U];
            b_17 = hi_2[7U];
        }
        else
        {
            a_31 = a_30;
            b_17 = b_16;
        }
        uint _S352 = 2U * _S239;
        uint _S353 = _S240 * 128U + _S352;
        (*kernelContext_1->ss_0)[_S353] = a_31;
        (*kernelContext_1->ss_0)[_S353 + 1U] = b_17;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(_S240 != 0U)
        {
            visible_0 = true;
        }
        else
        {
            visible_0 = _S239 >= _S195;
        }
        if(visible_0)
        {
            r_3 = r_3 + 1U;
            continue;
        }
        uint _S354 = 128U + _S352;
        float a_32 = (*kernelContext_1->ss_0)[_S352] + (*kernelContext_1->ss_0)[_S354];
        float b_18 = (*kernelContext_1->ss_0)[_S352 + 1U] + (*kernelContext_1->ss_0)[_S354 + 1U];
        uint _S355 = r_3 / kernelContext_1->p_0->queries_0;
        uint h_6 = _S198 + _S355;
        uint i_4 = r_3 % kernelContext_1->p_0->queries_0;
        uint row_1 = _S193 + h_6 * kernelContext_1->p_0->queries_0 + i_4;
        float a_33;
        float b_19;
        if((kernelContext_1->p_0->splits_1) > 1U)
        {
            uint pr_17 = split_1 * _S194 + row_1;
            uint at_1 = attnAccBase_0(kernelContext_1->p_0->splits_1, _S194) + pr_17 * kernelContext_1->p_0->headDim_0 + _S352;
            if(_S239 == 0U)
            {
                uint _S356 = 2U * pr_17;
                float device* _S357 = kernelContext_1->partials_0+_S356;
                bool _S358 = _S200 == 0U;
                if(_S358)
                {
                    a_33 = dg_negative_infinity_0();
                }
                else
                {
                    a_33 = (*kernelContext_1->rowM_0)[r_3];
                }
                *_S357 = a_33;
                float device* _S359 = kernelContext_1->partials_0+(_S356 + 1U);
                if(_S358)
                {
                    b_19 = 0.0;
                }
                else
                {
                    b_19 = (*kernelContext_1->rowL_0)[r_3];
                }
                *_S359 = b_19;
            }
            float device* _S360 = kernelContext_1->partials_0+at_1;
            if(((*kernelContext_1->rowL_0)[r_3]) == 0.0)
            {
                a_33 = 0.0;
            }
            else
            {
                a_33 = a_32;
            }
            *_S360 = a_33;
            float device* _S361 = kernelContext_1->partials_0+(at_1 + 1U);
            if(((*kernelContext_1->rowL_0)[r_3]) == 0.0)
            {
                b_19 = 0.0;
            }
            else
            {
                b_19 = b_18;
            }
            *_S361 = b_19;
            r_3 = r_3 + 1U;
            continue;
        }
        float l_1 = (*kernelContext_1->rowL_0)[r_3];
        bool _S362 = ((*kernelContext_1->rowL_0)[r_3]) == 0.0;
        if(_S362)
        {
            a_33 = 0.0;
        }
        else
        {
            a_33 = a_32 / l_1;
        }
        if(_S362)
        {
            b_19 = 0.0;
        }
        else
        {
            b_19 = b_18 / l_1;
        }
        *(kernelContext_1->o_0+(row_1 * _S195 + _S239)) = attnPack_0(a_33, b_19);
        r_3 = r_3 + 1U;
    }
    return;
}

[[kernel]] void attn_decode_wave_128_full256(uint3 group_2 [[threadgroup_position_in_grid]], uint3 local_2 [[thread_position_in_threadgroup]], AttnParams_0 constant* p_1 [[buffer(7)]], uint device* table_1 [[buffer(5)]], uint device* lens_2 [[buffer(6)]], uint device* q_1 [[buffer(0)]], uint device* k_2 [[buffer(1)]], uint device* v_1 [[buffer(2)]], float device* partials_1 [[buffer(4)]], uint device* o_1 [[buffer(3)]])
{
    thread KernelContext_0 kernelContext_2;
    (&kernelContext_2)->p_0 = p_1;
    (&kernelContext_2)->table_0 = table_1;
    (&kernelContext_2)->lens_1 = lens_2;
    (&kernelContext_2)->q_0 = q_1;
    (&kernelContext_2)->k_1 = k_2;
    (&kernelContext_2)->v_0 = v_1;
    (&kernelContext_2)->partials_0 = partials_1;
    (&kernelContext_2)->o_0 = o_1;
    threadgroup uint waves_1;
    (&kernelContext_2)->waves_0 = &waves_1;
    threadgroup array<float, int(8)> rowM_1;
    (&kernelContext_2)->rowM_0 = &rowM_1;
    threadgroup array<float, int(8)> rowL_1;
    (&kernelContext_2)->rowL_0 = &rowL_1;
    threadgroup array<uint, int(512)> qs_1;
    (&kernelContext_2)->qs_0 = &qs_1;
    threadgroup array<float, int(1024)> ss_1;
    (&kernelContext_2)->ss_0 = &ss_1;
    threadgroup array<float, int(8)> rowA_1;
    (&kernelContext_2)->rowA_0 = &rowA_1;
    bool complete_0;
    if((p_1->batch_0) == 0U)
    {
        complete_0 = ((&kernelContext_2)->p_0->queries_0) == 1U;
    }
    else
    {
        complete_0 = false;
    }
    if(complete_0)
    {
        complete_0 = ((&kernelContext_2)->p_0->heads_0) == 32U;
    }
    else
    {
        complete_0 = false;
    }
    if(complete_0)
    {
        complete_0 = ((&kernelContext_2)->p_0->kvHeads_0) == 8U;
    }
    else
    {
        complete_0 = false;
    }
    if(complete_0)
    {
        complete_0 = ((&kernelContext_2)->p_0->headDim_0) == 128U;
    }
    else
    {
        complete_0 = false;
    }
    if(complete_0)
    {
        complete_0 = ((&kernelContext_2)->p_0->pageSize_0) == 64U;
    }
    else
    {
        complete_0 = false;
    }
    if(complete_0)
    {
        complete_0 = ((&kernelContext_2)->p_0->lengthGroup_1) == 0U;
    }
    else
    {
        complete_0 = false;
    }
    if(complete_0)
    {
        complete_0 = ((&kernelContext_2)->p_0->causal_0) != 0U;
    }
    else
    {
        complete_0 = false;
    }
    if(complete_0)
    {
        complete_0 = ((&kernelContext_2)->p_0->splitKeys_0) == 256U;
    }
    else
    {
        complete_0 = false;
    }
    if(complete_0)
    {
        complete_0 = (group_2.z) < ((&kernelContext_2)->p_0->keys_0 / 256U);
    }
    else
    {
        complete_0 = false;
    }
    if(complete_0)
    {
        decodePartition_0(group_2, local_2, &kernelContext_2);
    }
    else
    {
        decodePartition_1(group_2, local_2, &kernelContext_2);
    }
    return;
}


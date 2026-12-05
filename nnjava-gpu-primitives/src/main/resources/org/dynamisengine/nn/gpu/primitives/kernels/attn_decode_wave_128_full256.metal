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

uint attnAccBase_0(uint splits_0, uint rows_0)
{
    return 2U * splits_0 * rows_0;
}

uint qF32ToF16_0(float f_0)
{
    uint x_0 = (as_type<uint>((f_0)));
    uint sign_0 = (x_0 >> 16U) & 32768U;
    uint e_0 = (x_0 >> 23U) & 255U;
    uint mant_0 = x_0 & 8388607U;
    uint h_0;
    if(e_0 == 255U)
    {
        uint _S5 = sign_0 | 31744U;
        if(mant_0 != 0U)
        {
            h_0 = 512U | (mant_0 >> 13U);
        }
        else
        {
            h_0 = 0U;
        }
        return _S5 | h_0;
    }
    int exp_0 = int(e_0) - int(112);
    if(exp_0 >= int(31))
    {
        return sign_0 | 31744U;
    }
    bool _S6;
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
            _S6 = true;
        }
        else
        {
            if(rem_0 == halfway_0)
            {
                _S6 = (h_1 & 1U) != 0U;
            }
            else
            {
                _S6 = false;
            }
        }
        if(_S6)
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
        _S6 = true;
    }
    else
    {
        if(rem_1 == 4096U)
        {
            _S6 = (h_2 & 1U) != 0U;
        }
        else
        {
            _S6 = false;
        }
    }
    if(_S6)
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
    uint device* k_0;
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
    bool _S7;
    uint t_0 = local_0.x;
    uint kvHead_0 = group_0.y;
    uint split_0 = group_0.z;
    uint seq_0 = group_0.x;
    uint hpk_0 = kernelContext_0->p_0->heads_0 / kernelContext_0->p_0->kvHeads_0;
    uint _S8 = min(hpk_0 * kernelContext_0->p_0->queries_0, ROW_TIER_0);
    uint keys_1;
    if((kernelContext_0->p_0->batch_0) == 0U)
    {
        keys_1 = kernelContext_0->p_0->keys_0;
    }
    else
    {
        keys_1 = *(kernelContext_0->table_0+2U * seq_0);
    }
    uint r_0;
    if((kernelContext_0->p_0->batch_0) == 0U)
    {
        r_0 = 0U;
    }
    else
    {
        r_0 = 2U * kernelContext_0->p_0->batch_0 + *(kernelContext_0->table_0+(2U * seq_0 + 1U));
    }
    uint _S9 = seq_0 * kernelContext_0->p_0->heads_0 * kernelContext_0->p_0->queries_0;
    uint _S10 = max(kernelContext_0->p_0->batch_0, 1U) * kernelContext_0->p_0->heads_0 * kernelContext_0->p_0->queries_0;
    uint _S11 = kernelContext_0->p_0->headDim_0 / 2U;
    uint _S12 = keys_1 - kernelContext_0->p_0->queries_0;
    uint kStart_0 = split_0 * kernelContext_0->p_0->splitKeys_0;
    uint _S13 = min(keys_1, kStart_0 + kernelContext_0->p_0->splitKeys_0);
    uint _S14 = kvHead_0 * hpk_0;
    uint firstHead_1 = seq_0 * kernelContext_0->p_0->heads_0 + _S14;
    uint kEnd_0;
    if(USE_LENGTHS_0 != 0U)
    {
        uint _S15 = attnKeyEnd_0(kernelContext_0->lens_1, kernelContext_0->p_0->lengthGroup_1, firstHead_1, firstHead_1 + hpk_0 - 1U, _S13);
        kEnd_0 = _S15;
    }
    else
    {
        kEnd_0 = _S13;
    }
    uint _S16;
    if(kEnd_0 > kStart_0)
    {
        _S16 = kEnd_0 - kStart_0;
    }
    else
    {
        _S16 = 0U;
    }
    uint _S17 = 1024U / max(_S8, 1U);
    uint _S18 = max(128U, _S17 / 128U * 128U);
    thread array<uint, int(8)> limit_0;
    uint e_1;
    bool _S19;
    if(USE_LENGTHS_0 != 0U)
    {
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S20 = 0U % kernelContext_0->p_0->queries_0;
            e_1 = _S20 + _S12 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[0U] = e_1;
        if(0U < _S8)
        {
            _S19 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S19 = false;
        }
        if(_S19)
        {
            uint _S21 = limit_0[0U];
            uint _S22 = firstHead_1 / kernelContext_0->p_0->lengthGroup_1;
            limit_0[0U] = min(_S21, *(kernelContext_0->lens_1+_S22));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S23 = 1U % kernelContext_0->p_0->queries_0;
            e_1 = _S23 + _S12 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[1U] = e_1;
        if(1U < _S8)
        {
            _S19 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S19 = false;
        }
        if(_S19)
        {
            uint _S24 = limit_0[1U];
            uint _S25 = 1U / kernelContext_0->p_0->queries_0;
            uint _S26 = (firstHead_1 + _S25) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[1U] = min(_S24, *(kernelContext_0->lens_1+_S26));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S27 = 2U % kernelContext_0->p_0->queries_0;
            e_1 = _S27 + _S12 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[2U] = e_1;
        if(2U < _S8)
        {
            _S19 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S19 = false;
        }
        if(_S19)
        {
            uint _S28 = limit_0[2U];
            uint _S29 = 2U / kernelContext_0->p_0->queries_0;
            uint _S30 = (firstHead_1 + _S29) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[2U] = min(_S28, *(kernelContext_0->lens_1+_S30));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S31 = 3U % kernelContext_0->p_0->queries_0;
            e_1 = _S31 + _S12 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[3U] = e_1;
        if(3U < _S8)
        {
            _S19 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S19 = false;
        }
        if(_S19)
        {
            uint _S32 = limit_0[3U];
            uint _S33 = 3U / kernelContext_0->p_0->queries_0;
            uint _S34 = (firstHead_1 + _S33) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[3U] = min(_S32, *(kernelContext_0->lens_1+_S34));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S35 = 4U % kernelContext_0->p_0->queries_0;
            e_1 = _S35 + _S12 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[4U] = e_1;
        if(4U < _S8)
        {
            _S19 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S19 = false;
        }
        if(_S19)
        {
            uint _S36 = limit_0[4U];
            uint _S37 = 4U / kernelContext_0->p_0->queries_0;
            uint _S38 = (firstHead_1 + _S37) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[4U] = min(_S36, *(kernelContext_0->lens_1+_S38));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S39 = 5U % kernelContext_0->p_0->queries_0;
            e_1 = _S39 + _S12 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[5U] = e_1;
        if(5U < _S8)
        {
            _S19 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S19 = false;
        }
        if(_S19)
        {
            uint _S40 = limit_0[5U];
            uint _S41 = 5U / kernelContext_0->p_0->queries_0;
            uint _S42 = (firstHead_1 + _S41) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[5U] = min(_S40, *(kernelContext_0->lens_1+_S42));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S43 = 6U % kernelContext_0->p_0->queries_0;
            e_1 = _S43 + _S12 + 1U;
        }
        else
        {
            e_1 = keys_1;
        }
        limit_0[6U] = e_1;
        if(6U < _S8)
        {
            _S19 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S19 = false;
        }
        if(_S19)
        {
            uint _S44 = limit_0[6U];
            uint _S45 = 6U / kernelContext_0->p_0->queries_0;
            uint _S46 = (firstHead_1 + _S45) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[6U] = min(_S44, *(kernelContext_0->lens_1+_S46));
        }
        if((kernelContext_0->p_0->causal_0) != 0U)
        {
            uint _S47 = 7U % kernelContext_0->p_0->queries_0;
            keys_1 = _S47 + _S12 + 1U;
        }
        limit_0[7U] = keys_1;
        if(7U < _S8)
        {
            _S19 = (kernelContext_0->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            _S19 = false;
        }
        if(_S19)
        {
            uint _S48 = limit_0[7U];
            uint _S49 = 7U / kernelContext_0->p_0->queries_0;
            uint _S50 = (firstHead_1 + _S49) / kernelContext_0->p_0->lengthGroup_1;
            limit_0[7U] = min(_S48, *(kernelContext_0->lens_1+_S50));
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
        uint r_1 = e_1 / 64U;
        uint pr_0 = e_1 % 64U;
        if(r_1 < _S8)
        {
            _S19 = pr_0 < _S11;
        }
        else
        {
            _S19 = false;
        }
        if(_S19)
        {
            uint _S51 = r_1 / kernelContext_0->p_0->queries_0;
            uint h_3 = _S14 + _S51;
            uint i_1 = r_1 % kernelContext_0->p_0->queries_0;
            w_2 = *(kernelContext_0->q_0+((_S9 + h_3 * kernelContext_0->p_0->queries_0 + i_1) * _S11 + pr_0));
        }
        else
        {
            w_2 = 0U;
        }
        (*kernelContext_0->qs_0)[e_1] = w_2;
        e_1 = e_1 + 128U;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint _S52 = simd_sum(1U);
    uint lane_0 = simd_prefix_exclusive_sum(1U);
    bool _S53 = lane_0 == 0U;
    if(_S53)
    {
        uint _S54 = atomic_fetch_add_explicit(((atomic_uint threadgroup*)(kernelContext_0->waves_0)), 1U, memory_order_relaxed);
        w_2 = _S54;
    }
    else
    {
        w_2 = 0U;
    }
    uint _S55 = simd_sum(w_2);
    uint _S56 = t_0 % 64U;
    uint _S57 = t_0 / 64U;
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
        int _S58;
        int _S59;
        int _S60;
        int _S61;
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
                keys_1 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + key_0) * _S11;
            }
            else
            {
                uint _S74 = key_0 / kernelContext_0->p_0->pageSize_0;
                uint _S75 = (*(kernelContext_0->table_0+(r_0 + _S74)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                uint _S76 = key_0 % kernelContext_0->p_0->pageSize_0;
                keys_1 = (_S75 + _S76) * _S11;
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
                if(p0_0 < _S11)
                {
                    kw_5 = *(kernelContext_0->k_0+(keys_1 + p0_0));
                }
                else
                {
                    kw_5 = 0U;
                }
                float _S77 = attnLo_0(kw_5);
                float _S78 = attnHi_0(kw_5);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[p0_0]), _S78, fma(attnLo_0((*kernelContext_0->qs_0)[p0_0]), _S77, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + p0_0]), _S78, fma(attnLo_0((*kernelContext_0->qs_0)[64U + p0_0]), _S77, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + p0_0]), _S78, fma(attnLo_0((*kernelContext_0->qs_0)[128U + p0_0]), _S77, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + p0_0]), _S78, fma(attnLo_0((*kernelContext_0->qs_0)[192U + p0_0]), _S77, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + p0_0]), _S78, fma(attnLo_0((*kernelContext_0->qs_0)[256U + p0_0]), _S77, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + p0_0]), _S78, fma(attnLo_0((*kernelContext_0->qs_0)[320U + p0_0]), _S77, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + p0_0]), _S78, fma(attnLo_0((*kernelContext_0->qs_0)[384U + p0_0]), _S77, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + p0_0]), _S78, fma(attnLo_0((*kernelContext_0->qs_0)[448U + p0_0]), _S77, s_0[7U]));
                }
                uint pr_1 = p0_0 + 1U;
                if(pr_1 < _S11)
                {
                    kw_4 = *(kernelContext_0->k_0+(keys_1 + pr_1));
                }
                else
                {
                    kw_4 = 0U;
                }
                float _S79 = attnLo_0(kw_4);
                float _S80 = attnHi_0(kw_4);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_1]), _S80, fma(attnLo_0((*kernelContext_0->qs_0)[pr_1]), _S79, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_1]), _S80, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_1]), _S79, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_1]), _S80, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_1]), _S79, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_1]), _S80, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_1]), _S79, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_1]), _S80, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_1]), _S79, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_1]), _S80, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_1]), _S79, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_1]), _S80, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_1]), _S79, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_1]), _S80, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_1]), _S79, s_0[7U]));
                }
                uint pr_2 = p0_0 + 2U;
                if(pr_2 < _S11)
                {
                    kw_3 = *(kernelContext_0->k_0+(keys_1 + pr_2));
                }
                else
                {
                    kw_3 = 0U;
                }
                float _S81 = attnLo_0(kw_3);
                float _S82 = attnHi_0(kw_3);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_2]), _S82, fma(attnLo_0((*kernelContext_0->qs_0)[pr_2]), _S81, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_2]), _S82, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_2]), _S81, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_2]), _S82, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_2]), _S81, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_2]), _S82, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_2]), _S81, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_2]), _S82, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_2]), _S81, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_2]), _S82, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_2]), _S81, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_2]), _S82, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_2]), _S81, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_2]), _S82, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_2]), _S81, s_0[7U]));
                }
                uint pr_3 = p0_0 + 3U;
                if(pr_3 < _S11)
                {
                    kw_2 = *(kernelContext_0->k_0+(keys_1 + pr_3));
                }
                else
                {
                    kw_2 = 0U;
                }
                float _S83 = attnLo_0(kw_2);
                float _S84 = attnHi_0(kw_2);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_3]), _S84, fma(attnLo_0((*kernelContext_0->qs_0)[pr_3]), _S83, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_3]), _S84, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_3]), _S83, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_3]), _S84, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_3]), _S83, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_3]), _S84, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_3]), _S83, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_3]), _S84, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_3]), _S83, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_3]), _S84, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_3]), _S83, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_3]), _S84, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_3]), _S83, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_3]), _S84, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_3]), _S83, s_0[7U]));
                }
                uint pr_4 = p0_0 + 4U;
                if(pr_4 < _S11)
                {
                    kw_1 = *(kernelContext_0->k_0+(keys_1 + pr_4));
                }
                else
                {
                    kw_1 = 0U;
                }
                float _S85 = attnLo_0(kw_1);
                float _S86 = attnHi_0(kw_1);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_4]), _S86, fma(attnLo_0((*kernelContext_0->qs_0)[pr_4]), _S85, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_4]), _S86, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_4]), _S85, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_4]), _S86, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_4]), _S85, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_4]), _S86, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_4]), _S85, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_4]), _S86, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_4]), _S85, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_4]), _S86, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_4]), _S85, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_4]), _S86, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_4]), _S85, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_4]), _S86, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_4]), _S85, s_0[7U]));
                }
                uint pr_5 = p0_0 + 5U;
                if(pr_5 < _S11)
                {
                    kw_0 = *(kernelContext_0->k_0+(keys_1 + pr_5));
                }
                else
                {
                    kw_0 = 0U;
                }
                float _S87 = attnLo_0(kw_0);
                float _S88 = attnHi_0(kw_0);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_5]), _S88, fma(attnLo_0((*kernelContext_0->qs_0)[pr_5]), _S87, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_5]), _S88, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_5]), _S87, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_5]), _S88, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_5]), _S87, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_5]), _S88, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_5]), _S87, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_5]), _S88, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_5]), _S87, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_5]), _S88, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_5]), _S87, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_5]), _S88, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_5]), _S87, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_5]), _S88, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_5]), _S87, s_0[7U]));
                }
                uint pr_6 = p0_0 + 6U;
                uint kw_6;
                if(pr_6 < _S11)
                {
                    kw_6 = *(kernelContext_0->k_0+(keys_1 + pr_6));
                }
                else
                {
                    kw_6 = 0U;
                }
                float _S89 = attnLo_0(kw_6);
                float _S90 = attnHi_0(kw_6);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_6]), _S90, fma(attnLo_0((*kernelContext_0->qs_0)[pr_6]), _S89, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_6]), _S90, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_6]), _S89, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_6]), _S90, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_6]), _S89, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_6]), _S90, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_6]), _S89, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_6]), _S90, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_6]), _S89, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_6]), _S90, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_6]), _S89, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_6]), _S90, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_6]), _S89, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_6]), _S90, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_6]), _S89, s_0[7U]));
                }
                uint pr_7 = p0_0 + 7U;
                uint kw_7;
                if(pr_7 < _S11)
                {
                    kw_7 = *(kernelContext_0->k_0+(keys_1 + pr_7));
                }
                else
                {
                    kw_7 = 0U;
                }
                float _S91 = attnLo_0(kw_7);
                float _S92 = attnHi_0(kw_7);
                if(0U < ROW_TIER_0)
                {
                    s_0[0U] = fma(attnHi_0((*kernelContext_0->qs_0)[pr_7]), _S92, fma(attnLo_0((*kernelContext_0->qs_0)[pr_7]), _S91, s_0[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_0[1U] = fma(attnHi_0((*kernelContext_0->qs_0)[64U + pr_7]), _S92, fma(attnLo_0((*kernelContext_0->qs_0)[64U + pr_7]), _S91, s_0[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_0[2U] = fma(attnHi_0((*kernelContext_0->qs_0)[128U + pr_7]), _S92, fma(attnLo_0((*kernelContext_0->qs_0)[128U + pr_7]), _S91, s_0[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_0[3U] = fma(attnHi_0((*kernelContext_0->qs_0)[192U + pr_7]), _S92, fma(attnLo_0((*kernelContext_0->qs_0)[192U + pr_7]), _S91, s_0[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_0[4U] = fma(attnHi_0((*kernelContext_0->qs_0)[256U + pr_7]), _S92, fma(attnLo_0((*kernelContext_0->qs_0)[256U + pr_7]), _S91, s_0[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_0[5U] = fma(attnHi_0((*kernelContext_0->qs_0)[320U + pr_7]), _S92, fma(attnLo_0((*kernelContext_0->qs_0)[320U + pr_7]), _S91, s_0[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_0[6U] = fma(attnHi_0((*kernelContext_0->qs_0)[384U + pr_7]), _S92, fma(attnLo_0((*kernelContext_0->qs_0)[384U + pr_7]), _S91, s_0[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_0[7U] = fma(attnHi_0((*kernelContext_0->qs_0)[448U + pr_7]), _S92, fma(attnLo_0((*kernelContext_0->qs_0)[448U + pr_7]), _S91, s_0[7U]));
                }
                p0_0 = p0_0 + 8U;
            }
            for(;;)
            {
                for(;;)
                {
                    for(;;)
                    {
                        if(0U >= _S8)
                        {
                            _S73 = int(2);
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
                                uint _S93 = 0U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[j_0] = s_0[0U] * kernelContext_0->p_0->scale_0;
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
                        if(1U >= _S8)
                        {
                            _S71 = int(2);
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
                                uint _S94 = 1U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[_S18 + j_0] = s_0[1U] * kernelContext_0->p_0->scale_0;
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
                        if(2U >= _S8)
                        {
                            _S69 = int(2);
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
                                uint _S95 = 2U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[2U * _S18 + j_0] = s_0[2U] * kernelContext_0->p_0->scale_0;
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
                        if(3U >= _S8)
                        {
                            _S67 = int(2);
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
                                uint _S96 = 3U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[3U * _S18 + j_0] = s_0[3U] * kernelContext_0->p_0->scale_0;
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
                        if(4U >= _S8)
                        {
                            _S65 = int(2);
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
                                uint _S97 = 4U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[4U * _S18 + j_0] = s_0[4U] * kernelContext_0->p_0->scale_0;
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
                        if(5U >= _S8)
                        {
                            _S63 = int(2);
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
                                uint _S98 = 5U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[5U * _S18 + j_0] = s_0[5U] * kernelContext_0->p_0->scale_0;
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
                for(;;)
                {
                    for(;;)
                    {
                        if(6U >= _S8)
                        {
                            _S61 = int(2);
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
                                uint _S99 = 6U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[6U * _S18 + j_0] = s_0[6U] * kernelContext_0->p_0->scale_0;
                        _S61 = int(4);
                        break;
                    }
                    if(_S61 != int(4))
                    {
                        _S60 = _S61;
                        break;
                    }
                    _S60 = int(3);
                    break;
                }
                if(_S60 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(7U >= _S8)
                        {
                            _S59 = int(2);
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
                                uint _S100 = 7U % kernelContext_0->p_0->queries_0;
                            }
                        }
                        (*kernelContext_0->ss_0)[7U * _S18 + j_0] = s_0[7U] * kernelContext_0->p_0->scale_0;
                        _S59 = int(4);
                        break;
                    }
                    if(_S59 != int(4))
                    {
                        _S58 = _S59;
                        break;
                    }
                    _S58 = int(3);
                    break;
                }
                if(_S58 != int(3))
                {
                    break;
                }
                break;
            }
            j_0 = j_0 + 128U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p0_0 = _S55;
        for(;;)
        {
            if(p0_0 < _S8)
            {
            }
            else
            {
                break;
            }
            float _S101 = dg_negative_infinity_0();
            kw_5 = lane_0;
            m_0 = _S101;
            for(;;)
            {
                if(kw_5 < 256U)
                {
                }
                else
                {
                    break;
                }
                float _S102 = max(m_0, (*kernelContext_0->ss_0)[p0_0 * _S18 + kw_5]);
                kw_5 = kw_5 + _S52;
                m_0 = _S102;
            }
            float m_1 = simd_max(m_0);
            float mOld_0 = (*kernelContext_0->rowM_0)[p0_0];
            float _S103 = max((*kernelContext_0->rowM_0)[p0_0], m_1);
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
                float sv_0 = (*kernelContext_0->ss_0)[p0_0 * _S18 + kw_4];
                if(((*kernelContext_0->ss_0)[p0_0 * _S18 + kw_4]) == _S101)
                {
                    w_3 = 0.0;
                }
                else
                {
                    w_3 = exp(sv_0 - _S103);
                }
                (*kernelContext_0->ss_0)[p0_0 * _S18 + kw_4] = w_3;
                float sum_1 = sum_0 + w_3;
                kw_4 = kw_4 + _S52;
                sum_0 = sum_1;
            }
            float sum_2 = simd_sum(sum_0);
            if(mOld_0 == _S101)
            {
                w_3 = 0.0;
            }
            else
            {
                w_3 = exp(mOld_0 - _S103);
            }
            if(_S53)
            {
                (*kernelContext_0->rowA_0)[p0_0] = w_3;
                (*kernelContext_0->rowL_0)[p0_0] = (*kernelContext_0->rowL_0)[p0_0] * w_3 + sum_2;
                (*kernelContext_0->rowM_0)[p0_0] = _S103;
            }
            p0_0 = p0_0 + *kernelContext_0->waves_0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(0U < _S8)
        {
            float a_0 = (*kernelContext_0->rowA_0)[0U];
            lo_1[0U] = lo_1[0U] * (*kernelContext_0->rowA_0)[0U];
            hi_1[0U] = hi_1[0U] * a_0;
        }
        if(1U < _S8)
        {
            float a_1 = (*kernelContext_0->rowA_0)[1U];
            lo_1[1U] = lo_1[1U] * (*kernelContext_0->rowA_0)[1U];
            hi_1[1U] = hi_1[1U] * a_1;
        }
        if(2U < _S8)
        {
            float a_2 = (*kernelContext_0->rowA_0)[2U];
            lo_1[2U] = lo_1[2U] * (*kernelContext_0->rowA_0)[2U];
            hi_1[2U] = hi_1[2U] * a_2;
        }
        if(3U < _S8)
        {
            float a_3 = (*kernelContext_0->rowA_0)[3U];
            lo_1[3U] = lo_1[3U] * (*kernelContext_0->rowA_0)[3U];
            hi_1[3U] = hi_1[3U] * a_3;
        }
        if(4U < _S8)
        {
            float a_4 = (*kernelContext_0->rowA_0)[4U];
            lo_1[4U] = lo_1[4U] * (*kernelContext_0->rowA_0)[4U];
            hi_1[4U] = hi_1[4U] * a_4;
        }
        if(5U < _S8)
        {
            float a_5 = (*kernelContext_0->rowA_0)[5U];
            lo_1[5U] = lo_1[5U] * (*kernelContext_0->rowA_0)[5U];
            hi_1[5U] = hi_1[5U] * a_5;
        }
        if(6U < _S8)
        {
            float a_6 = (*kernelContext_0->rowA_0)[6U];
            lo_1[6U] = lo_1[6U] * (*kernelContext_0->rowA_0)[6U];
            hi_1[6U] = hi_1[6U] * a_6;
        }
        if(7U < _S8)
        {
            float a_7 = (*kernelContext_0->rowA_0)[7U];
            lo_1[7U] = lo_1[7U] * (*kernelContext_0->rowA_0)[7U];
            hi_1[7U] = hi_1[7U] * a_7;
        }
        if(_S56 < _S11)
        {
            kw_5 = _S57;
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
                    keys_1 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + kw_5)) * _S11 + _S56;
                }
                else
                {
                    uint _S104 = c0_0 + kw_5;
                    uint _S105 = _S104 / kernelContext_0->p_0->pageSize_0;
                    uint _S106 = (*(kernelContext_0->table_0+(r_0 + _S105)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S107 = _S104 % kernelContext_0->p_0->pageSize_0;
                    keys_1 = (_S106 + _S107) * _S11 + _S56;
                }
                uint _S108 = *(kernelContext_0->v_0+keys_1);
                vw_0[0U] = _S108;
                uint j_1 = kw_5 + 2U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    e_1 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_1)) * _S11 + _S56;
                }
                else
                {
                    uint _S109 = c0_0 + j_1;
                    uint _S110 = _S109 / kernelContext_0->p_0->pageSize_0;
                    uint _S111 = (*(kernelContext_0->table_0+(r_0 + _S110)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S112 = _S109 % kernelContext_0->p_0->pageSize_0;
                    e_1 = (_S111 + _S112) * _S11 + _S56;
                }
                uint _S113 = *(kernelContext_0->v_0+e_1);
                vw_0[1U] = _S113;
                uint j_2 = kw_5 + 4U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    w_2 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_2)) * _S11 + _S56;
                }
                else
                {
                    uint _S114 = c0_0 + j_2;
                    uint _S115 = _S114 / kernelContext_0->p_0->pageSize_0;
                    uint _S116 = (*(kernelContext_0->table_0+(r_0 + _S115)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S117 = _S114 % kernelContext_0->p_0->pageSize_0;
                    w_2 = (_S116 + _S117) * _S11 + _S56;
                }
                uint _S118 = *(kernelContext_0->v_0+w_2);
                vw_0[2U] = _S118;
                uint j_3 = kw_5 + 6U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    kw_4 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_3)) * _S11 + _S56;
                }
                else
                {
                    uint _S119 = c0_0 + j_3;
                    uint _S120 = _S119 / kernelContext_0->p_0->pageSize_0;
                    uint _S121 = (*(kernelContext_0->table_0+(r_0 + _S120)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S122 = _S119 % kernelContext_0->p_0->pageSize_0;
                    kw_4 = (_S121 + _S122) * _S11 + _S56;
                }
                uint _S123 = *(kernelContext_0->v_0+kw_4);
                vw_0[3U] = _S123;
                uint j_4 = kw_5 + 8U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    kw_3 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_4)) * _S11 + _S56;
                }
                else
                {
                    uint _S124 = c0_0 + j_4;
                    uint _S125 = _S124 / kernelContext_0->p_0->pageSize_0;
                    uint _S126 = (*(kernelContext_0->table_0+(r_0 + _S125)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S127 = _S124 % kernelContext_0->p_0->pageSize_0;
                    kw_3 = (_S126 + _S127) * _S11 + _S56;
                }
                uint _S128 = *(kernelContext_0->v_0+kw_3);
                vw_0[4U] = _S128;
                uint j_5 = kw_5 + 10U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    kw_2 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_5)) * _S11 + _S56;
                }
                else
                {
                    uint _S129 = c0_0 + j_5;
                    uint _S130 = _S129 / kernelContext_0->p_0->pageSize_0;
                    uint _S131 = (*(kernelContext_0->table_0+(r_0 + _S130)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S132 = _S129 % kernelContext_0->p_0->pageSize_0;
                    kw_2 = (_S131 + _S132) * _S11 + _S56;
                }
                uint _S133 = *(kernelContext_0->v_0+kw_2);
                vw_0[5U] = _S133;
                uint j_6 = kw_5 + 12U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    kw_1 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_6)) * _S11 + _S56;
                }
                else
                {
                    uint _S134 = c0_0 + j_6;
                    uint _S135 = _S134 / kernelContext_0->p_0->pageSize_0;
                    uint _S136 = (*(kernelContext_0->table_0+(r_0 + _S135)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S137 = _S134 % kernelContext_0->p_0->pageSize_0;
                    kw_1 = (_S136 + _S137) * _S11 + _S56;
                }
                uint _S138 = *(kernelContext_0->v_0+kw_1);
                vw_0[6U] = _S138;
                uint j_7 = kw_5 + 14U;
                if((kernelContext_0->p_0->pageSize_0) == 0U)
                {
                    kw_0 = (kvHead_0 * kernelContext_0->p_0->cacheKeys_0 + (c0_0 + j_7)) * _S11 + _S56;
                }
                else
                {
                    uint _S139 = c0_0 + j_7;
                    uint _S140 = _S139 / kernelContext_0->p_0->pageSize_0;
                    uint _S141 = (*(kernelContext_0->table_0+(r_0 + _S140)) * kernelContext_0->p_0->kvHeads_0 + kvHead_0) * kernelContext_0->p_0->pageSize_0;
                    uint _S142 = _S139 % kernelContext_0->p_0->pageSize_0;
                    kw_0 = (_S141 + _S142) * _S11 + _S56;
                }
                uint _S143 = *(kernelContext_0->v_0+kw_0);
                vw_0[7U] = _S143;
                for(;;)
                {
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S144 = attnLo_0(vw_0[0U]);
                            float _S145 = attnHi_0(vw_0[0U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        bool _S146 = 0U >= _S8;
                                        _S7 = _S146;
                                        if(_S146)
                                        {
                                            _S73 = int(5);
                                            break;
                                        }
                                        float pj_0 = (*kernelContext_0->ss_0)[kw_5];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[kw_5], _S144, lo_1[0U]);
                                        hi_1[0U] = fma(pj_0, _S145, hi_1[0U]);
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
                                        if(1U >= _S8)
                                        {
                                            _S71 = int(5);
                                            break;
                                        }
                                        float pj_1 = (*kernelContext_0->ss_0)[_S18 + kw_5];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S18 + kw_5], _S144, lo_1[1U]);
                                        hi_1[1U] = fma(pj_1, _S145, hi_1[1U]);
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
                                        if(2U >= _S8)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_2 = (*kernelContext_0->ss_0)[2U * _S18 + kw_5];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S18 + kw_5], _S144, lo_1[2U]);
                                        hi_1[2U] = fma(pj_2, _S145, hi_1[2U]);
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
                                        if(3U >= _S8)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_3 = (*kernelContext_0->ss_0)[3U * _S18 + kw_5];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S18 + kw_5], _S144, lo_1[3U]);
                                        hi_1[3U] = fma(pj_3, _S145, hi_1[3U]);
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
                                        if(4U >= _S8)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_4 = (*kernelContext_0->ss_0)[4U * _S18 + kw_5];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S18 + kw_5], _S144, lo_1[4U]);
                                        hi_1[4U] = fma(pj_4, _S145, hi_1[4U]);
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
                                        if(5U >= _S8)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_5 = (*kernelContext_0->ss_0)[5U * _S18 + kw_5];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S18 + kw_5], _S144, lo_1[5U]);
                                        hi_1[5U] = fma(pj_5, _S145, hi_1[5U]);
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
                                        if(6U >= _S8)
                                        {
                                            _S61 = int(5);
                                            break;
                                        }
                                        float pj_6 = (*kernelContext_0->ss_0)[6U * _S18 + kw_5];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S18 + kw_5], _S144, lo_1[6U]);
                                        hi_1[6U] = fma(pj_6, _S145, hi_1[6U]);
                                        _S61 = int(7);
                                        break;
                                    }
                                    if(_S61 != int(7))
                                    {
                                        _S60 = _S61;
                                        break;
                                    }
                                    _S60 = int(6);
                                    break;
                                }
                                if(_S60 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S8)
                                        {
                                            _S59 = int(5);
                                            break;
                                        }
                                        float pj_7 = (*kernelContext_0->ss_0)[7U * _S18 + kw_5];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S18 + kw_5], _S144, lo_1[7U]);
                                        hi_1[7U] = fma(pj_7, _S145, hi_1[7U]);
                                        _S59 = int(7);
                                        break;
                                    }
                                    if(_S59 != int(7))
                                    {
                                        _S58 = _S59;
                                        break;
                                    }
                                    _S58 = int(6);
                                    break;
                                }
                                if(_S58 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            break;
                        }
                        break;
                    }
                    int _S147;
                    int _S148;
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S149 = attnLo_0(vw_0[1U]);
                            float _S150 = attnHi_0(vw_0[1U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S7)
                                        {
                                            _S71 = int(5);
                                            break;
                                        }
                                        float pj_8 = (*kernelContext_0->ss_0)[j_1];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_1], _S149, lo_1[0U]);
                                        hi_1[0U] = fma(pj_8, _S150, hi_1[0U]);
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
                                        if(1U >= _S8)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_9 = (*kernelContext_0->ss_0)[_S18 + j_1];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S18 + j_1], _S149, lo_1[1U]);
                                        hi_1[1U] = fma(pj_9, _S150, hi_1[1U]);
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
                                        if(2U >= _S8)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_10 = (*kernelContext_0->ss_0)[2U * _S18 + j_1];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S18 + j_1], _S149, lo_1[2U]);
                                        hi_1[2U] = fma(pj_10, _S150, hi_1[2U]);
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
                                        if(3U >= _S8)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_11 = (*kernelContext_0->ss_0)[3U * _S18 + j_1];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S18 + j_1], _S149, lo_1[3U]);
                                        hi_1[3U] = fma(pj_11, _S150, hi_1[3U]);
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
                                        if(4U >= _S8)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_12 = (*kernelContext_0->ss_0)[4U * _S18 + j_1];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S18 + j_1], _S149, lo_1[4U]);
                                        hi_1[4U] = fma(pj_12, _S150, hi_1[4U]);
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
                                        if(5U >= _S8)
                                        {
                                            _S61 = int(5);
                                            break;
                                        }
                                        float pj_13 = (*kernelContext_0->ss_0)[5U * _S18 + j_1];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S18 + j_1], _S149, lo_1[5U]);
                                        hi_1[5U] = fma(pj_13, _S150, hi_1[5U]);
                                        _S61 = int(7);
                                        break;
                                    }
                                    if(_S61 != int(7))
                                    {
                                        _S60 = _S61;
                                        break;
                                    }
                                    _S60 = int(6);
                                    break;
                                }
                                if(_S60 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S8)
                                        {
                                            _S59 = int(5);
                                            break;
                                        }
                                        float pj_14 = (*kernelContext_0->ss_0)[6U * _S18 + j_1];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S18 + j_1], _S149, lo_1[6U]);
                                        hi_1[6U] = fma(pj_14, _S150, hi_1[6U]);
                                        _S59 = int(7);
                                        break;
                                    }
                                    if(_S59 != int(7))
                                    {
                                        _S58 = _S59;
                                        break;
                                    }
                                    _S58 = int(6);
                                    break;
                                }
                                if(_S58 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S8)
                                        {
                                            _S148 = int(5);
                                            break;
                                        }
                                        float pj_15 = (*kernelContext_0->ss_0)[7U * _S18 + j_1];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S18 + j_1], _S149, lo_1[7U]);
                                        hi_1[7U] = fma(pj_15, _S150, hi_1[7U]);
                                        _S148 = int(7);
                                        break;
                                    }
                                    if(_S148 != int(7))
                                    {
                                        _S147 = _S148;
                                        break;
                                    }
                                    _S147 = int(6);
                                    break;
                                }
                                if(_S147 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            break;
                        }
                        break;
                    }
                    int _S151;
                    int _S152;
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S153 = attnLo_0(vw_0[2U]);
                            float _S154 = attnHi_0(vw_0[2U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S7)
                                        {
                                            _S69 = int(5);
                                            break;
                                        }
                                        float pj_16 = (*kernelContext_0->ss_0)[j_2];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_2], _S153, lo_1[0U]);
                                        hi_1[0U] = fma(pj_16, _S154, hi_1[0U]);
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
                                        if(1U >= _S8)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_17 = (*kernelContext_0->ss_0)[_S18 + j_2];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S18 + j_2], _S153, lo_1[1U]);
                                        hi_1[1U] = fma(pj_17, _S154, hi_1[1U]);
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
                                        if(2U >= _S8)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_18 = (*kernelContext_0->ss_0)[2U * _S18 + j_2];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S18 + j_2], _S153, lo_1[2U]);
                                        hi_1[2U] = fma(pj_18, _S154, hi_1[2U]);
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
                                        if(3U >= _S8)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_19 = (*kernelContext_0->ss_0)[3U * _S18 + j_2];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S18 + j_2], _S153, lo_1[3U]);
                                        hi_1[3U] = fma(pj_19, _S154, hi_1[3U]);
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
                                        if(4U >= _S8)
                                        {
                                            _S61 = int(5);
                                            break;
                                        }
                                        float pj_20 = (*kernelContext_0->ss_0)[4U * _S18 + j_2];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S18 + j_2], _S153, lo_1[4U]);
                                        hi_1[4U] = fma(pj_20, _S154, hi_1[4U]);
                                        _S61 = int(7);
                                        break;
                                    }
                                    if(_S61 != int(7))
                                    {
                                        _S60 = _S61;
                                        break;
                                    }
                                    _S60 = int(6);
                                    break;
                                }
                                if(_S60 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S8)
                                        {
                                            _S59 = int(5);
                                            break;
                                        }
                                        float pj_21 = (*kernelContext_0->ss_0)[5U * _S18 + j_2];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S18 + j_2], _S153, lo_1[5U]);
                                        hi_1[5U] = fma(pj_21, _S154, hi_1[5U]);
                                        _S59 = int(7);
                                        break;
                                    }
                                    if(_S59 != int(7))
                                    {
                                        _S58 = _S59;
                                        break;
                                    }
                                    _S58 = int(6);
                                    break;
                                }
                                if(_S58 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S8)
                                        {
                                            _S148 = int(5);
                                            break;
                                        }
                                        float pj_22 = (*kernelContext_0->ss_0)[6U * _S18 + j_2];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S18 + j_2], _S153, lo_1[6U]);
                                        hi_1[6U] = fma(pj_22, _S154, hi_1[6U]);
                                        _S148 = int(7);
                                        break;
                                    }
                                    if(_S148 != int(7))
                                    {
                                        _S147 = _S148;
                                        break;
                                    }
                                    _S147 = int(6);
                                    break;
                                }
                                if(_S147 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S8)
                                        {
                                            _S152 = int(5);
                                            break;
                                        }
                                        float pj_23 = (*kernelContext_0->ss_0)[7U * _S18 + j_2];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S18 + j_2], _S153, lo_1[7U]);
                                        hi_1[7U] = fma(pj_23, _S154, hi_1[7U]);
                                        _S152 = int(7);
                                        break;
                                    }
                                    if(_S152 != int(7))
                                    {
                                        _S151 = _S152;
                                        break;
                                    }
                                    _S151 = int(6);
                                    break;
                                }
                                if(_S151 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            break;
                        }
                        break;
                    }
                    int _S155;
                    int _S156;
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S157 = attnLo_0(vw_0[3U]);
                            float _S158 = attnHi_0(vw_0[3U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S7)
                                        {
                                            _S67 = int(5);
                                            break;
                                        }
                                        float pj_24 = (*kernelContext_0->ss_0)[j_3];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_3], _S157, lo_1[0U]);
                                        hi_1[0U] = fma(pj_24, _S158, hi_1[0U]);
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
                                        if(1U >= _S8)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_25 = (*kernelContext_0->ss_0)[_S18 + j_3];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S18 + j_3], _S157, lo_1[1U]);
                                        hi_1[1U] = fma(pj_25, _S158, hi_1[1U]);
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
                                        if(2U >= _S8)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_26 = (*kernelContext_0->ss_0)[2U * _S18 + j_3];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S18 + j_3], _S157, lo_1[2U]);
                                        hi_1[2U] = fma(pj_26, _S158, hi_1[2U]);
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
                                        if(3U >= _S8)
                                        {
                                            _S61 = int(5);
                                            break;
                                        }
                                        float pj_27 = (*kernelContext_0->ss_0)[3U * _S18 + j_3];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S18 + j_3], _S157, lo_1[3U]);
                                        hi_1[3U] = fma(pj_27, _S158, hi_1[3U]);
                                        _S61 = int(7);
                                        break;
                                    }
                                    if(_S61 != int(7))
                                    {
                                        _S60 = _S61;
                                        break;
                                    }
                                    _S60 = int(6);
                                    break;
                                }
                                if(_S60 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S8)
                                        {
                                            _S59 = int(5);
                                            break;
                                        }
                                        float pj_28 = (*kernelContext_0->ss_0)[4U * _S18 + j_3];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S18 + j_3], _S157, lo_1[4U]);
                                        hi_1[4U] = fma(pj_28, _S158, hi_1[4U]);
                                        _S59 = int(7);
                                        break;
                                    }
                                    if(_S59 != int(7))
                                    {
                                        _S58 = _S59;
                                        break;
                                    }
                                    _S58 = int(6);
                                    break;
                                }
                                if(_S58 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S8)
                                        {
                                            _S148 = int(5);
                                            break;
                                        }
                                        float pj_29 = (*kernelContext_0->ss_0)[5U * _S18 + j_3];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S18 + j_3], _S157, lo_1[5U]);
                                        hi_1[5U] = fma(pj_29, _S158, hi_1[5U]);
                                        _S148 = int(7);
                                        break;
                                    }
                                    if(_S148 != int(7))
                                    {
                                        _S147 = _S148;
                                        break;
                                    }
                                    _S147 = int(6);
                                    break;
                                }
                                if(_S147 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S8)
                                        {
                                            _S152 = int(5);
                                            break;
                                        }
                                        float pj_30 = (*kernelContext_0->ss_0)[6U * _S18 + j_3];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S18 + j_3], _S157, lo_1[6U]);
                                        hi_1[6U] = fma(pj_30, _S158, hi_1[6U]);
                                        _S152 = int(7);
                                        break;
                                    }
                                    if(_S152 != int(7))
                                    {
                                        _S151 = _S152;
                                        break;
                                    }
                                    _S151 = int(6);
                                    break;
                                }
                                if(_S151 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S8)
                                        {
                                            _S156 = int(5);
                                            break;
                                        }
                                        float pj_31 = (*kernelContext_0->ss_0)[7U * _S18 + j_3];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S18 + j_3], _S157, lo_1[7U]);
                                        hi_1[7U] = fma(pj_31, _S158, hi_1[7U]);
                                        _S156 = int(7);
                                        break;
                                    }
                                    if(_S156 != int(7))
                                    {
                                        _S155 = _S156;
                                        break;
                                    }
                                    _S155 = int(6);
                                    break;
                                }
                                if(_S155 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            break;
                        }
                        break;
                    }
                    int _S159;
                    int _S160;
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S161 = attnLo_0(vw_0[4U]);
                            float _S162 = attnHi_0(vw_0[4U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S7)
                                        {
                                            _S65 = int(5);
                                            break;
                                        }
                                        float pj_32 = (*kernelContext_0->ss_0)[j_4];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_4], _S161, lo_1[0U]);
                                        hi_1[0U] = fma(pj_32, _S162, hi_1[0U]);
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
                                        if(1U >= _S8)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_33 = (*kernelContext_0->ss_0)[_S18 + j_4];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S18 + j_4], _S161, lo_1[1U]);
                                        hi_1[1U] = fma(pj_33, _S162, hi_1[1U]);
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
                                        if(2U >= _S8)
                                        {
                                            _S61 = int(5);
                                            break;
                                        }
                                        float pj_34 = (*kernelContext_0->ss_0)[2U * _S18 + j_4];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S18 + j_4], _S161, lo_1[2U]);
                                        hi_1[2U] = fma(pj_34, _S162, hi_1[2U]);
                                        _S61 = int(7);
                                        break;
                                    }
                                    if(_S61 != int(7))
                                    {
                                        _S60 = _S61;
                                        break;
                                    }
                                    _S60 = int(6);
                                    break;
                                }
                                if(_S60 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S8)
                                        {
                                            _S59 = int(5);
                                            break;
                                        }
                                        float pj_35 = (*kernelContext_0->ss_0)[3U * _S18 + j_4];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S18 + j_4], _S161, lo_1[3U]);
                                        hi_1[3U] = fma(pj_35, _S162, hi_1[3U]);
                                        _S59 = int(7);
                                        break;
                                    }
                                    if(_S59 != int(7))
                                    {
                                        _S58 = _S59;
                                        break;
                                    }
                                    _S58 = int(6);
                                    break;
                                }
                                if(_S58 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S8)
                                        {
                                            _S148 = int(5);
                                            break;
                                        }
                                        float pj_36 = (*kernelContext_0->ss_0)[4U * _S18 + j_4];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S18 + j_4], _S161, lo_1[4U]);
                                        hi_1[4U] = fma(pj_36, _S162, hi_1[4U]);
                                        _S148 = int(7);
                                        break;
                                    }
                                    if(_S148 != int(7))
                                    {
                                        _S147 = _S148;
                                        break;
                                    }
                                    _S147 = int(6);
                                    break;
                                }
                                if(_S147 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S8)
                                        {
                                            _S152 = int(5);
                                            break;
                                        }
                                        float pj_37 = (*kernelContext_0->ss_0)[5U * _S18 + j_4];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S18 + j_4], _S161, lo_1[5U]);
                                        hi_1[5U] = fma(pj_37, _S162, hi_1[5U]);
                                        _S152 = int(7);
                                        break;
                                    }
                                    if(_S152 != int(7))
                                    {
                                        _S151 = _S152;
                                        break;
                                    }
                                    _S151 = int(6);
                                    break;
                                }
                                if(_S151 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S8)
                                        {
                                            _S156 = int(5);
                                            break;
                                        }
                                        float pj_38 = (*kernelContext_0->ss_0)[6U * _S18 + j_4];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S18 + j_4], _S161, lo_1[6U]);
                                        hi_1[6U] = fma(pj_38, _S162, hi_1[6U]);
                                        _S156 = int(7);
                                        break;
                                    }
                                    if(_S156 != int(7))
                                    {
                                        _S155 = _S156;
                                        break;
                                    }
                                    _S155 = int(6);
                                    break;
                                }
                                if(_S155 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S8)
                                        {
                                            _S160 = int(5);
                                            break;
                                        }
                                        float pj_39 = (*kernelContext_0->ss_0)[7U * _S18 + j_4];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S18 + j_4], _S161, lo_1[7U]);
                                        hi_1[7U] = fma(pj_39, _S162, hi_1[7U]);
                                        _S160 = int(7);
                                        break;
                                    }
                                    if(_S160 != int(7))
                                    {
                                        _S159 = _S160;
                                        break;
                                    }
                                    _S159 = int(6);
                                    break;
                                }
                                if(_S159 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            break;
                        }
                        break;
                    }
                    int _S163;
                    int _S164;
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S165 = attnLo_0(vw_0[5U]);
                            float _S166 = attnHi_0(vw_0[5U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S7)
                                        {
                                            _S63 = int(5);
                                            break;
                                        }
                                        float pj_40 = (*kernelContext_0->ss_0)[j_5];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_5], _S165, lo_1[0U]);
                                        hi_1[0U] = fma(pj_40, _S166, hi_1[0U]);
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
                                        if(1U >= _S8)
                                        {
                                            _S61 = int(5);
                                            break;
                                        }
                                        float pj_41 = (*kernelContext_0->ss_0)[_S18 + j_5];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S18 + j_5], _S165, lo_1[1U]);
                                        hi_1[1U] = fma(pj_41, _S166, hi_1[1U]);
                                        _S61 = int(7);
                                        break;
                                    }
                                    if(_S61 != int(7))
                                    {
                                        _S60 = _S61;
                                        break;
                                    }
                                    _S60 = int(6);
                                    break;
                                }
                                if(_S60 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S8)
                                        {
                                            _S59 = int(5);
                                            break;
                                        }
                                        float pj_42 = (*kernelContext_0->ss_0)[2U * _S18 + j_5];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S18 + j_5], _S165, lo_1[2U]);
                                        hi_1[2U] = fma(pj_42, _S166, hi_1[2U]);
                                        _S59 = int(7);
                                        break;
                                    }
                                    if(_S59 != int(7))
                                    {
                                        _S58 = _S59;
                                        break;
                                    }
                                    _S58 = int(6);
                                    break;
                                }
                                if(_S58 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S8)
                                        {
                                            _S148 = int(5);
                                            break;
                                        }
                                        float pj_43 = (*kernelContext_0->ss_0)[3U * _S18 + j_5];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S18 + j_5], _S165, lo_1[3U]);
                                        hi_1[3U] = fma(pj_43, _S166, hi_1[3U]);
                                        _S148 = int(7);
                                        break;
                                    }
                                    if(_S148 != int(7))
                                    {
                                        _S147 = _S148;
                                        break;
                                    }
                                    _S147 = int(6);
                                    break;
                                }
                                if(_S147 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S8)
                                        {
                                            _S152 = int(5);
                                            break;
                                        }
                                        float pj_44 = (*kernelContext_0->ss_0)[4U * _S18 + j_5];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S18 + j_5], _S165, lo_1[4U]);
                                        hi_1[4U] = fma(pj_44, _S166, hi_1[4U]);
                                        _S152 = int(7);
                                        break;
                                    }
                                    if(_S152 != int(7))
                                    {
                                        _S151 = _S152;
                                        break;
                                    }
                                    _S151 = int(6);
                                    break;
                                }
                                if(_S151 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S8)
                                        {
                                            _S156 = int(5);
                                            break;
                                        }
                                        float pj_45 = (*kernelContext_0->ss_0)[5U * _S18 + j_5];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S18 + j_5], _S165, lo_1[5U]);
                                        hi_1[5U] = fma(pj_45, _S166, hi_1[5U]);
                                        _S156 = int(7);
                                        break;
                                    }
                                    if(_S156 != int(7))
                                    {
                                        _S155 = _S156;
                                        break;
                                    }
                                    _S155 = int(6);
                                    break;
                                }
                                if(_S155 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S8)
                                        {
                                            _S160 = int(5);
                                            break;
                                        }
                                        float pj_46 = (*kernelContext_0->ss_0)[6U * _S18 + j_5];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S18 + j_5], _S165, lo_1[6U]);
                                        hi_1[6U] = fma(pj_46, _S166, hi_1[6U]);
                                        _S160 = int(7);
                                        break;
                                    }
                                    if(_S160 != int(7))
                                    {
                                        _S159 = _S160;
                                        break;
                                    }
                                    _S159 = int(6);
                                    break;
                                }
                                if(_S159 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S8)
                                        {
                                            _S164 = int(5);
                                            break;
                                        }
                                        float pj_47 = (*kernelContext_0->ss_0)[7U * _S18 + j_5];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S18 + j_5], _S165, lo_1[7U]);
                                        hi_1[7U] = fma(pj_47, _S166, hi_1[7U]);
                                        _S164 = int(7);
                                        break;
                                    }
                                    if(_S164 != int(7))
                                    {
                                        _S163 = _S164;
                                        break;
                                    }
                                    _S163 = int(6);
                                    break;
                                }
                                if(_S163 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            break;
                        }
                        break;
                    }
                    int _S167;
                    int _S168;
                    for(;;)
                    {
                        for(;;)
                        {
                            float _S169 = attnLo_0(vw_0[6U]);
                            float _S170 = attnHi_0(vw_0[6U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S7)
                                        {
                                            _S61 = int(5);
                                            break;
                                        }
                                        float pj_48 = (*kernelContext_0->ss_0)[j_6];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_6], _S169, lo_1[0U]);
                                        hi_1[0U] = fma(pj_48, _S170, hi_1[0U]);
                                        _S61 = int(7);
                                        break;
                                    }
                                    if(_S61 != int(7))
                                    {
                                        _S60 = _S61;
                                        break;
                                    }
                                    _S60 = int(6);
                                    break;
                                }
                                if(_S60 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S8)
                                        {
                                            _S59 = int(5);
                                            break;
                                        }
                                        float pj_49 = (*kernelContext_0->ss_0)[_S18 + j_6];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S18 + j_6], _S169, lo_1[1U]);
                                        hi_1[1U] = fma(pj_49, _S170, hi_1[1U]);
                                        _S59 = int(7);
                                        break;
                                    }
                                    if(_S59 != int(7))
                                    {
                                        _S58 = _S59;
                                        break;
                                    }
                                    _S58 = int(6);
                                    break;
                                }
                                if(_S58 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S8)
                                        {
                                            _S148 = int(5);
                                            break;
                                        }
                                        float pj_50 = (*kernelContext_0->ss_0)[2U * _S18 + j_6];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S18 + j_6], _S169, lo_1[2U]);
                                        hi_1[2U] = fma(pj_50, _S170, hi_1[2U]);
                                        _S148 = int(7);
                                        break;
                                    }
                                    if(_S148 != int(7))
                                    {
                                        _S147 = _S148;
                                        break;
                                    }
                                    _S147 = int(6);
                                    break;
                                }
                                if(_S147 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S8)
                                        {
                                            _S152 = int(5);
                                            break;
                                        }
                                        float pj_51 = (*kernelContext_0->ss_0)[3U * _S18 + j_6];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S18 + j_6], _S169, lo_1[3U]);
                                        hi_1[3U] = fma(pj_51, _S170, hi_1[3U]);
                                        _S152 = int(7);
                                        break;
                                    }
                                    if(_S152 != int(7))
                                    {
                                        _S151 = _S152;
                                        break;
                                    }
                                    _S151 = int(6);
                                    break;
                                }
                                if(_S151 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S8)
                                        {
                                            _S156 = int(5);
                                            break;
                                        }
                                        float pj_52 = (*kernelContext_0->ss_0)[4U * _S18 + j_6];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S18 + j_6], _S169, lo_1[4U]);
                                        hi_1[4U] = fma(pj_52, _S170, hi_1[4U]);
                                        _S156 = int(7);
                                        break;
                                    }
                                    if(_S156 != int(7))
                                    {
                                        _S155 = _S156;
                                        break;
                                    }
                                    _S155 = int(6);
                                    break;
                                }
                                if(_S155 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S8)
                                        {
                                            _S160 = int(5);
                                            break;
                                        }
                                        float pj_53 = (*kernelContext_0->ss_0)[5U * _S18 + j_6];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S18 + j_6], _S169, lo_1[5U]);
                                        hi_1[5U] = fma(pj_53, _S170, hi_1[5U]);
                                        _S160 = int(7);
                                        break;
                                    }
                                    if(_S160 != int(7))
                                    {
                                        _S159 = _S160;
                                        break;
                                    }
                                    _S159 = int(6);
                                    break;
                                }
                                if(_S159 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S8)
                                        {
                                            _S164 = int(5);
                                            break;
                                        }
                                        float pj_54 = (*kernelContext_0->ss_0)[6U * _S18 + j_6];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S18 + j_6], _S169, lo_1[6U]);
                                        hi_1[6U] = fma(pj_54, _S170, hi_1[6U]);
                                        _S164 = int(7);
                                        break;
                                    }
                                    if(_S164 != int(7))
                                    {
                                        _S163 = _S164;
                                        break;
                                    }
                                    _S163 = int(6);
                                    break;
                                }
                                if(_S163 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S8)
                                        {
                                            _S168 = int(5);
                                            break;
                                        }
                                        float pj_55 = (*kernelContext_0->ss_0)[7U * _S18 + j_6];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S18 + j_6], _S169, lo_1[7U]);
                                        hi_1[7U] = fma(pj_55, _S170, hi_1[7U]);
                                        _S168 = int(7);
                                        break;
                                    }
                                    if(_S168 != int(7))
                                    {
                                        _S167 = _S168;
                                        break;
                                    }
                                    _S167 = int(6);
                                    break;
                                }
                                if(_S167 != int(6))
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
                            float _S171 = attnLo_0(vw_0[7U]);
                            float _S172 = attnHi_0(vw_0[7U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(_S7)
                                        {
                                            _S59 = int(5);
                                            break;
                                        }
                                        float pj_56 = (*kernelContext_0->ss_0)[j_7];
                                        lo_1[0U] = fma((*kernelContext_0->ss_0)[j_7], _S171, lo_1[0U]);
                                        hi_1[0U] = fma(pj_56, _S172, hi_1[0U]);
                                        _S59 = int(7);
                                        break;
                                    }
                                    if(_S59 != int(7))
                                    {
                                        _S58 = _S59;
                                        break;
                                    }
                                    _S58 = int(6);
                                    break;
                                }
                                if(_S58 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S8)
                                        {
                                            _S148 = int(5);
                                            break;
                                        }
                                        float pj_57 = (*kernelContext_0->ss_0)[_S18 + j_7];
                                        lo_1[1U] = fma((*kernelContext_0->ss_0)[_S18 + j_7], _S171, lo_1[1U]);
                                        hi_1[1U] = fma(pj_57, _S172, hi_1[1U]);
                                        _S148 = int(7);
                                        break;
                                    }
                                    if(_S148 != int(7))
                                    {
                                        _S147 = _S148;
                                        break;
                                    }
                                    _S147 = int(6);
                                    break;
                                }
                                if(_S147 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S8)
                                        {
                                            _S152 = int(5);
                                            break;
                                        }
                                        float pj_58 = (*kernelContext_0->ss_0)[2U * _S18 + j_7];
                                        lo_1[2U] = fma((*kernelContext_0->ss_0)[2U * _S18 + j_7], _S171, lo_1[2U]);
                                        hi_1[2U] = fma(pj_58, _S172, hi_1[2U]);
                                        _S152 = int(7);
                                        break;
                                    }
                                    if(_S152 != int(7))
                                    {
                                        _S151 = _S152;
                                        break;
                                    }
                                    _S151 = int(6);
                                    break;
                                }
                                if(_S151 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S8)
                                        {
                                            _S156 = int(5);
                                            break;
                                        }
                                        float pj_59 = (*kernelContext_0->ss_0)[3U * _S18 + j_7];
                                        lo_1[3U] = fma((*kernelContext_0->ss_0)[3U * _S18 + j_7], _S171, lo_1[3U]);
                                        hi_1[3U] = fma(pj_59, _S172, hi_1[3U]);
                                        _S156 = int(7);
                                        break;
                                    }
                                    if(_S156 != int(7))
                                    {
                                        _S155 = _S156;
                                        break;
                                    }
                                    _S155 = int(6);
                                    break;
                                }
                                if(_S155 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S8)
                                        {
                                            _S160 = int(5);
                                            break;
                                        }
                                        float pj_60 = (*kernelContext_0->ss_0)[4U * _S18 + j_7];
                                        lo_1[4U] = fma((*kernelContext_0->ss_0)[4U * _S18 + j_7], _S171, lo_1[4U]);
                                        hi_1[4U] = fma(pj_60, _S172, hi_1[4U]);
                                        _S160 = int(7);
                                        break;
                                    }
                                    if(_S160 != int(7))
                                    {
                                        _S159 = _S160;
                                        break;
                                    }
                                    _S159 = int(6);
                                    break;
                                }
                                if(_S159 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S8)
                                        {
                                            _S164 = int(5);
                                            break;
                                        }
                                        float pj_61 = (*kernelContext_0->ss_0)[5U * _S18 + j_7];
                                        lo_1[5U] = fma((*kernelContext_0->ss_0)[5U * _S18 + j_7], _S171, lo_1[5U]);
                                        hi_1[5U] = fma(pj_61, _S172, hi_1[5U]);
                                        _S164 = int(7);
                                        break;
                                    }
                                    if(_S164 != int(7))
                                    {
                                        _S163 = _S164;
                                        break;
                                    }
                                    _S163 = int(6);
                                    break;
                                }
                                if(_S163 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S8)
                                        {
                                            _S168 = int(5);
                                            break;
                                        }
                                        float pj_62 = (*kernelContext_0->ss_0)[6U * _S18 + j_7];
                                        lo_1[6U] = fma((*kernelContext_0->ss_0)[6U * _S18 + j_7], _S171, lo_1[6U]);
                                        hi_1[6U] = fma(pj_62, _S172, hi_1[6U]);
                                        _S168 = int(7);
                                        break;
                                    }
                                    if(_S168 != int(7))
                                    {
                                        _S167 = _S168;
                                        break;
                                    }
                                    _S167 = int(6);
                                    break;
                                }
                                if(_S167 != int(6))
                                {
                                    break;
                                }
                                int _S173;
                                for(;;)
                                {
                                    int _S174;
                                    for(;;)
                                    {
                                        if(7U >= _S8)
                                        {
                                            _S174 = int(5);
                                            break;
                                        }
                                        float pj_63 = (*kernelContext_0->ss_0)[7U * _S18 + j_7];
                                        lo_1[7U] = fma((*kernelContext_0->ss_0)[7U * _S18 + j_7], _S171, lo_1[7U]);
                                        hi_1[7U] = fma(pj_63, _S172, hi_1[7U]);
                                        _S174 = int(7);
                                        break;
                                    }
                                    if(_S174 != int(7))
                                    {
                                        _S173 = _S174;
                                        break;
                                    }
                                    _S173 = int(6);
                                    break;
                                }
                                if(_S173 != int(6))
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
        c0_0 = c0_0 + _S18;
    }
    r_0 = 0U;
    for(;;)
    {
        if(r_0 < _S8)
        {
        }
        else
        {
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(0U == r_0)
        {
            m_0 = lo_1[0U];
            sum_0 = hi_1[0U];
        }
        else
        {
            m_0 = 0.0;
            sum_0 = 0.0;
        }
        float b_0;
        if(1U == r_0)
        {
            w_3 = lo_1[1U];
            b_0 = hi_1[1U];
        }
        else
        {
            w_3 = m_0;
            b_0 = sum_0;
        }
        float a_8;
        float b_1;
        if(2U == r_0)
        {
            a_8 = lo_1[2U];
            b_1 = hi_1[2U];
        }
        else
        {
            a_8 = w_3;
            b_1 = b_0;
        }
        float a_9;
        float b_2;
        if(3U == r_0)
        {
            a_9 = lo_1[3U];
            b_2 = hi_1[3U];
        }
        else
        {
            a_9 = a_8;
            b_2 = b_1;
        }
        float a_10;
        float b_3;
        if(4U == r_0)
        {
            a_10 = lo_1[4U];
            b_3 = hi_1[4U];
        }
        else
        {
            a_10 = a_9;
            b_3 = b_2;
        }
        float a_11;
        float b_4;
        if(5U == r_0)
        {
            a_11 = lo_1[5U];
            b_4 = hi_1[5U];
        }
        else
        {
            a_11 = a_10;
            b_4 = b_3;
        }
        float a_12;
        float b_5;
        if(6U == r_0)
        {
            a_12 = lo_1[6U];
            b_5 = hi_1[6U];
        }
        else
        {
            a_12 = a_11;
            b_5 = b_4;
        }
        float a_13;
        float b_6;
        if(7U == r_0)
        {
            a_13 = lo_1[7U];
            b_6 = hi_1[7U];
        }
        else
        {
            a_13 = a_12;
            b_6 = b_5;
        }
        uint _S175 = 2U * _S56;
        uint _S176 = _S57 * 128U + _S175;
        (*kernelContext_0->ss_0)[_S176] = a_13;
        (*kernelContext_0->ss_0)[_S176 + 1U] = b_6;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(_S57 != 0U)
        {
            _S19 = true;
        }
        else
        {
            _S19 = _S56 >= _S11;
        }
        if(_S19)
        {
            r_0 = r_0 + 1U;
            continue;
        }
        uint _S177 = 128U + _S175;
        float a_14 = (*kernelContext_0->ss_0)[_S175] + (*kernelContext_0->ss_0)[_S177];
        float b_7 = (*kernelContext_0->ss_0)[_S175 + 1U] + (*kernelContext_0->ss_0)[_S177 + 1U];
        uint _S178 = r_0 / kernelContext_0->p_0->queries_0;
        uint h_4 = _S14 + _S178;
        uint i_2 = r_0 % kernelContext_0->p_0->queries_0;
        uint row_0 = _S9 + h_4 * kernelContext_0->p_0->queries_0 + i_2;
        float a_15;
        float b_8;
        if((kernelContext_0->p_0->splits_1) > 1U)
        {
            uint pr_8 = split_0 * _S10 + row_0;
            uint at_0 = attnAccBase_0(kernelContext_0->p_0->splits_1, _S10) + pr_8 * kernelContext_0->p_0->headDim_0 + _S175;
            if(_S56 == 0U)
            {
                uint _S179 = 2U * pr_8;
                float device* _S180 = kernelContext_0->partials_0+_S179;
                bool _S181 = _S16 == 0U;
                if(_S181)
                {
                    a_15 = dg_negative_infinity_0();
                }
                else
                {
                    a_15 = (*kernelContext_0->rowM_0)[r_0];
                }
                *_S180 = a_15;
                float device* _S182 = kernelContext_0->partials_0+(_S179 + 1U);
                if(_S181)
                {
                    b_8 = 0.0;
                }
                else
                {
                    b_8 = (*kernelContext_0->rowL_0)[r_0];
                }
                *_S182 = b_8;
            }
            float device* _S183 = kernelContext_0->partials_0+at_0;
            if(((*kernelContext_0->rowL_0)[r_0]) == 0.0)
            {
                a_15 = 0.0;
            }
            else
            {
                a_15 = a_14;
            }
            *_S183 = a_15;
            float device* _S184 = kernelContext_0->partials_0+(at_0 + 1U);
            if(((*kernelContext_0->rowL_0)[r_0]) == 0.0)
            {
                b_8 = 0.0;
            }
            else
            {
                b_8 = b_7;
            }
            *_S184 = b_8;
            r_0 = r_0 + 1U;
            continue;
        }
        float l_0 = (*kernelContext_0->rowL_0)[r_0];
        bool _S185 = ((*kernelContext_0->rowL_0)[r_0]) == 0.0;
        if(_S185)
        {
            a_15 = 0.0;
        }
        else
        {
            a_15 = a_14 / l_0;
        }
        if(_S185)
        {
            b_8 = 0.0;
        }
        else
        {
            b_8 = b_7 / l_0;
        }
        *(kernelContext_0->o_0+(row_0 * _S11 + _S56)) = attnPack_0(a_15, b_8);
        r_0 = r_0 + 1U;
    }
    return;
}

void decodePartition_1(uint3 group_1, uint3 local_1, KernelContext_0 thread* kernelContext_1)
{
    bool _S186;
    uint t_1 = local_1.x;
    uint kvHead_1 = group_1.y;
    uint split_1 = group_1.z;
    uint seq_1 = group_1.x;
    uint hpk_1 = kernelContext_1->p_0->heads_0 / kernelContext_1->p_0->kvHeads_0;
    uint _S187 = min(hpk_1 * kernelContext_1->p_0->queries_0, ROW_TIER_0);
    uint keys_2;
    if((kernelContext_1->p_0->batch_0) == 0U)
    {
        keys_2 = kernelContext_1->p_0->keys_0;
    }
    else
    {
        keys_2 = *(kernelContext_1->table_0+2U * seq_1);
    }
    uint r_2;
    if((kernelContext_1->p_0->batch_0) == 0U)
    {
        r_2 = 0U;
    }
    else
    {
        r_2 = 2U * kernelContext_1->p_0->batch_0 + *(kernelContext_1->table_0+(2U * seq_1 + 1U));
    }
    uint _S188 = seq_1 * kernelContext_1->p_0->heads_0 * kernelContext_1->p_0->queries_0;
    uint _S189 = max(kernelContext_1->p_0->batch_0, 1U) * kernelContext_1->p_0->heads_0 * kernelContext_1->p_0->queries_0;
    uint _S190 = kernelContext_1->p_0->headDim_0 / 2U;
    uint _S191 = keys_2 - kernelContext_1->p_0->queries_0;
    uint kStart_1 = split_1 * kernelContext_1->p_0->splitKeys_0;
    uint _S192 = min(keys_2, kStart_1 + kernelContext_1->p_0->splitKeys_0);
    uint _S193 = kvHead_1 * hpk_1;
    uint firstHead_2 = seq_1 * kernelContext_1->p_0->heads_0 + _S193;
    uint kEnd_1;
    if(USE_LENGTHS_0 != 0U)
    {
        uint _S194 = attnKeyEnd_0(kernelContext_1->lens_1, kernelContext_1->p_0->lengthGroup_1, firstHead_2, firstHead_2 + hpk_1 - 1U, _S192);
        kEnd_1 = _S194;
    }
    else
    {
        kEnd_1 = _S192;
    }
    uint _S195;
    if(kEnd_1 > kStart_1)
    {
        _S195 = kEnd_1 - kStart_1;
    }
    else
    {
        _S195 = 0U;
    }
    uint _S196 = 1024U / max(_S187, 1U);
    uint _S197 = max(128U, _S196 / 128U * 128U);
    thread array<uint, int(8)> limit_1;
    uint e_2;
    bool visible_0;
    if(USE_LENGTHS_0 != 0U)
    {
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S198 = 0U % kernelContext_1->p_0->queries_0;
            e_2 = _S198 + _S191 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[0U] = e_2;
        if(0U < _S187)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S199 = limit_1[0U];
            uint _S200 = firstHead_2 / kernelContext_1->p_0->lengthGroup_1;
            limit_1[0U] = min(_S199, *(kernelContext_1->lens_1+_S200));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S201 = 1U % kernelContext_1->p_0->queries_0;
            e_2 = _S201 + _S191 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[1U] = e_2;
        if(1U < _S187)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S202 = limit_1[1U];
            uint _S203 = 1U / kernelContext_1->p_0->queries_0;
            uint _S204 = (firstHead_2 + _S203) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[1U] = min(_S202, *(kernelContext_1->lens_1+_S204));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S205 = 2U % kernelContext_1->p_0->queries_0;
            e_2 = _S205 + _S191 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[2U] = e_2;
        if(2U < _S187)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S206 = limit_1[2U];
            uint _S207 = 2U / kernelContext_1->p_0->queries_0;
            uint _S208 = (firstHead_2 + _S207) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[2U] = min(_S206, *(kernelContext_1->lens_1+_S208));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S209 = 3U % kernelContext_1->p_0->queries_0;
            e_2 = _S209 + _S191 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[3U] = e_2;
        if(3U < _S187)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S210 = limit_1[3U];
            uint _S211 = 3U / kernelContext_1->p_0->queries_0;
            uint _S212 = (firstHead_2 + _S211) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[3U] = min(_S210, *(kernelContext_1->lens_1+_S212));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S213 = 4U % kernelContext_1->p_0->queries_0;
            e_2 = _S213 + _S191 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[4U] = e_2;
        if(4U < _S187)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S214 = limit_1[4U];
            uint _S215 = 4U / kernelContext_1->p_0->queries_0;
            uint _S216 = (firstHead_2 + _S215) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[4U] = min(_S214, *(kernelContext_1->lens_1+_S216));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S217 = 5U % kernelContext_1->p_0->queries_0;
            e_2 = _S217 + _S191 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[5U] = e_2;
        if(5U < _S187)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S218 = limit_1[5U];
            uint _S219 = 5U / kernelContext_1->p_0->queries_0;
            uint _S220 = (firstHead_2 + _S219) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[5U] = min(_S218, *(kernelContext_1->lens_1+_S220));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S221 = 6U % kernelContext_1->p_0->queries_0;
            e_2 = _S221 + _S191 + 1U;
        }
        else
        {
            e_2 = keys_2;
        }
        limit_1[6U] = e_2;
        if(6U < _S187)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S222 = limit_1[6U];
            uint _S223 = 6U / kernelContext_1->p_0->queries_0;
            uint _S224 = (firstHead_2 + _S223) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[6U] = min(_S222, *(kernelContext_1->lens_1+_S224));
        }
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S225 = 7U % kernelContext_1->p_0->queries_0;
            keys_2 = _S225 + _S191 + 1U;
        }
        limit_1[7U] = keys_2;
        if(7U < _S187)
        {
            visible_0 = (kernelContext_1->p_0->lengthGroup_1) != 0U;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S226 = limit_1[7U];
            uint _S227 = 7U / kernelContext_1->p_0->queries_0;
            uint _S228 = (firstHead_2 + _S227) / kernelContext_1->p_0->lengthGroup_1;
            limit_1[7U] = min(_S226, *(kernelContext_1->lens_1+_S228));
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
        uint r_3 = e_2 / 64U;
        uint pr_9 = e_2 % 64U;
        if(r_3 < _S187)
        {
            visible_0 = pr_9 < _S190;
        }
        else
        {
            visible_0 = false;
        }
        if(visible_0)
        {
            uint _S229 = r_3 / kernelContext_1->p_0->queries_0;
            uint h_5 = _S193 + _S229;
            uint i_3 = r_3 % kernelContext_1->p_0->queries_0;
            w_4 = *(kernelContext_1->q_0+((_S188 + h_5 * kernelContext_1->p_0->queries_0 + i_3) * _S190 + pr_9));
        }
        else
        {
            w_4 = 0U;
        }
        (*kernelContext_1->qs_0)[e_2] = w_4;
        e_2 = e_2 + 128U;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint _S230 = simd_sum(1U);
    uint lane_1 = simd_prefix_exclusive_sum(1U);
    bool _S231 = lane_1 == 0U;
    if(_S231)
    {
        uint _S232 = atomic_fetch_add_explicit(((atomic_uint threadgroup*)(kernelContext_1->waves_0)), 1U, memory_order_relaxed);
        w_4 = _S232;
    }
    else
    {
        w_4 = 0U;
    }
    uint _S233 = simd_sum(w_4);
    uint _S234 = t_1 % 64U;
    uint _S235 = t_1 / 64U;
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
        int _S236;
        int _S237;
        int _S238;
        int _S239;
        int _S240;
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
        uint kw_8;
        uint kw_9;
        uint kw_10;
        uint kw_11;
        uint kw_12;
        uint kw_13;
        uint p0_1;
        uint _S252 = min(_S197, kEnd_1 - c0_1);
        uint j_8 = t_1;
        for(;;)
        {
            if(j_8 < _S252)
            {
            }
            else
            {
                break;
            }
            uint key_1 = c0_1 + j_8;
            if((kernelContext_1->p_0->pageSize_0) == 0U)
            {
                keys_2 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + key_1) * _S190;
            }
            else
            {
                uint _S253 = key_1 / kernelContext_1->p_0->pageSize_0;
                uint _S254 = (*(kernelContext_1->table_0+(r_2 + _S253)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                uint _S255 = key_1 % kernelContext_1->p_0->pageSize_0;
                keys_2 = (_S254 + _S255) * _S190;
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
                if(p0_1 < _S190)
                {
                    kw_13 = *(kernelContext_1->k_0+(keys_2 + p0_1));
                }
                else
                {
                    kw_13 = 0U;
                }
                float _S256 = attnLo_0(kw_13);
                float _S257 = attnHi_0(kw_13);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[p0_1]), _S257, fma(attnLo_0((*kernelContext_1->qs_0)[p0_1]), _S256, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + p0_1]), _S257, fma(attnLo_0((*kernelContext_1->qs_0)[64U + p0_1]), _S256, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + p0_1]), _S257, fma(attnLo_0((*kernelContext_1->qs_0)[128U + p0_1]), _S256, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + p0_1]), _S257, fma(attnLo_0((*kernelContext_1->qs_0)[192U + p0_1]), _S256, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + p0_1]), _S257, fma(attnLo_0((*kernelContext_1->qs_0)[256U + p0_1]), _S256, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + p0_1]), _S257, fma(attnLo_0((*kernelContext_1->qs_0)[320U + p0_1]), _S256, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + p0_1]), _S257, fma(attnLo_0((*kernelContext_1->qs_0)[384U + p0_1]), _S256, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + p0_1]), _S257, fma(attnLo_0((*kernelContext_1->qs_0)[448U + p0_1]), _S256, s_1[7U]));
                }
                uint pr_10 = p0_1 + 1U;
                if(pr_10 < _S190)
                {
                    kw_12 = *(kernelContext_1->k_0+(keys_2 + pr_10));
                }
                else
                {
                    kw_12 = 0U;
                }
                float _S258 = attnLo_0(kw_12);
                float _S259 = attnHi_0(kw_12);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_10]), _S259, fma(attnLo_0((*kernelContext_1->qs_0)[pr_10]), _S258, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_10]), _S259, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_10]), _S258, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_10]), _S259, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_10]), _S258, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_10]), _S259, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_10]), _S258, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_10]), _S259, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_10]), _S258, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_10]), _S259, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_10]), _S258, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_10]), _S259, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_10]), _S258, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_10]), _S259, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_10]), _S258, s_1[7U]));
                }
                uint pr_11 = p0_1 + 2U;
                if(pr_11 < _S190)
                {
                    kw_11 = *(kernelContext_1->k_0+(keys_2 + pr_11));
                }
                else
                {
                    kw_11 = 0U;
                }
                float _S260 = attnLo_0(kw_11);
                float _S261 = attnHi_0(kw_11);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_11]), _S261, fma(attnLo_0((*kernelContext_1->qs_0)[pr_11]), _S260, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_11]), _S261, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_11]), _S260, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_11]), _S261, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_11]), _S260, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_11]), _S261, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_11]), _S260, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_11]), _S261, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_11]), _S260, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_11]), _S261, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_11]), _S260, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_11]), _S261, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_11]), _S260, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_11]), _S261, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_11]), _S260, s_1[7U]));
                }
                uint pr_12 = p0_1 + 3U;
                if(pr_12 < _S190)
                {
                    kw_10 = *(kernelContext_1->k_0+(keys_2 + pr_12));
                }
                else
                {
                    kw_10 = 0U;
                }
                float _S262 = attnLo_0(kw_10);
                float _S263 = attnHi_0(kw_10);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_12]), _S263, fma(attnLo_0((*kernelContext_1->qs_0)[pr_12]), _S262, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_12]), _S263, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_12]), _S262, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_12]), _S263, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_12]), _S262, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_12]), _S263, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_12]), _S262, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_12]), _S263, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_12]), _S262, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_12]), _S263, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_12]), _S262, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_12]), _S263, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_12]), _S262, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_12]), _S263, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_12]), _S262, s_1[7U]));
                }
                uint pr_13 = p0_1 + 4U;
                if(pr_13 < _S190)
                {
                    kw_9 = *(kernelContext_1->k_0+(keys_2 + pr_13));
                }
                else
                {
                    kw_9 = 0U;
                }
                float _S264 = attnLo_0(kw_9);
                float _S265 = attnHi_0(kw_9);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_13]), _S265, fma(attnLo_0((*kernelContext_1->qs_0)[pr_13]), _S264, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_13]), _S265, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_13]), _S264, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_13]), _S265, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_13]), _S264, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_13]), _S265, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_13]), _S264, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_13]), _S265, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_13]), _S264, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_13]), _S265, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_13]), _S264, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_13]), _S265, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_13]), _S264, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_13]), _S265, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_13]), _S264, s_1[7U]));
                }
                uint pr_14 = p0_1 + 5U;
                if(pr_14 < _S190)
                {
                    kw_8 = *(kernelContext_1->k_0+(keys_2 + pr_14));
                }
                else
                {
                    kw_8 = 0U;
                }
                float _S266 = attnLo_0(kw_8);
                float _S267 = attnHi_0(kw_8);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_14]), _S267, fma(attnLo_0((*kernelContext_1->qs_0)[pr_14]), _S266, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_14]), _S267, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_14]), _S266, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_14]), _S267, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_14]), _S266, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_14]), _S267, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_14]), _S266, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_14]), _S267, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_14]), _S266, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_14]), _S267, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_14]), _S266, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_14]), _S267, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_14]), _S266, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_14]), _S267, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_14]), _S266, s_1[7U]));
                }
                uint pr_15 = p0_1 + 6U;
                uint kw_14;
                if(pr_15 < _S190)
                {
                    kw_14 = *(kernelContext_1->k_0+(keys_2 + pr_15));
                }
                else
                {
                    kw_14 = 0U;
                }
                float _S268 = attnLo_0(kw_14);
                float _S269 = attnHi_0(kw_14);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_15]), _S269, fma(attnLo_0((*kernelContext_1->qs_0)[pr_15]), _S268, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_15]), _S269, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_15]), _S268, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_15]), _S269, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_15]), _S268, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_15]), _S269, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_15]), _S268, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_15]), _S269, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_15]), _S268, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_15]), _S269, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_15]), _S268, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_15]), _S269, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_15]), _S268, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_15]), _S269, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_15]), _S268, s_1[7U]));
                }
                uint pr_16 = p0_1 + 7U;
                uint kw_15;
                if(pr_16 < _S190)
                {
                    kw_15 = *(kernelContext_1->k_0+(keys_2 + pr_16));
                }
                else
                {
                    kw_15 = 0U;
                }
                float _S270 = attnLo_0(kw_15);
                float _S271 = attnHi_0(kw_15);
                if(0U < ROW_TIER_0)
                {
                    s_1[0U] = fma(attnHi_0((*kernelContext_1->qs_0)[pr_16]), _S271, fma(attnLo_0((*kernelContext_1->qs_0)[pr_16]), _S270, s_1[0U]));
                }
                if(1U < ROW_TIER_0)
                {
                    s_1[1U] = fma(attnHi_0((*kernelContext_1->qs_0)[64U + pr_16]), _S271, fma(attnLo_0((*kernelContext_1->qs_0)[64U + pr_16]), _S270, s_1[1U]));
                }
                if(2U < ROW_TIER_0)
                {
                    s_1[2U] = fma(attnHi_0((*kernelContext_1->qs_0)[128U + pr_16]), _S271, fma(attnLo_0((*kernelContext_1->qs_0)[128U + pr_16]), _S270, s_1[2U]));
                }
                if(3U < ROW_TIER_0)
                {
                    s_1[3U] = fma(attnHi_0((*kernelContext_1->qs_0)[192U + pr_16]), _S271, fma(attnLo_0((*kernelContext_1->qs_0)[192U + pr_16]), _S270, s_1[3U]));
                }
                if(4U < ROW_TIER_0)
                {
                    s_1[4U] = fma(attnHi_0((*kernelContext_1->qs_0)[256U + pr_16]), _S271, fma(attnLo_0((*kernelContext_1->qs_0)[256U + pr_16]), _S270, s_1[4U]));
                }
                if(5U < ROW_TIER_0)
                {
                    s_1[5U] = fma(attnHi_0((*kernelContext_1->qs_0)[320U + pr_16]), _S271, fma(attnLo_0((*kernelContext_1->qs_0)[320U + pr_16]), _S270, s_1[5U]));
                }
                if(6U < ROW_TIER_0)
                {
                    s_1[6U] = fma(attnHi_0((*kernelContext_1->qs_0)[384U + pr_16]), _S271, fma(attnLo_0((*kernelContext_1->qs_0)[384U + pr_16]), _S270, s_1[6U]));
                }
                if(7U < ROW_TIER_0)
                {
                    s_1[7U] = fma(attnHi_0((*kernelContext_1->qs_0)[448U + pr_16]), _S271, fma(attnLo_0((*kernelContext_1->qs_0)[448U + pr_16]), _S270, s_1[7U]));
                }
                p0_1 = p0_1 + 8U;
            }
            for(;;)
            {
                for(;;)
                {
                    for(;;)
                    {
                        if(0U >= _S187)
                        {
                            _S251 = int(2);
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
                                uint _S272 = 0U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S272 + _S191);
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
                        _S251 = int(4);
                        break;
                    }
                    if(_S251 != int(4))
                    {
                        _S250 = _S251;
                        break;
                    }
                    _S250 = int(3);
                    break;
                }
                if(_S250 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(1U >= _S187)
                        {
                            _S249 = int(2);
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
                                uint _S273 = 1U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S273 + _S191);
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
                        (*kernelContext_1->ss_0)[_S197 + j_8] = m_2;
                        _S249 = int(4);
                        break;
                    }
                    if(_S249 != int(4))
                    {
                        _S248 = _S249;
                        break;
                    }
                    _S248 = int(3);
                    break;
                }
                if(_S248 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(2U >= _S187)
                        {
                            _S247 = int(2);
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
                                uint _S274 = 2U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S274 + _S191);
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
                        (*kernelContext_1->ss_0)[2U * _S197 + j_8] = m_2;
                        _S247 = int(4);
                        break;
                    }
                    if(_S247 != int(4))
                    {
                        _S246 = _S247;
                        break;
                    }
                    _S246 = int(3);
                    break;
                }
                if(_S246 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(3U >= _S187)
                        {
                            _S245 = int(2);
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
                                uint _S275 = 3U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S275 + _S191);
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
                        (*kernelContext_1->ss_0)[3U * _S197 + j_8] = m_2;
                        _S245 = int(4);
                        break;
                    }
                    if(_S245 != int(4))
                    {
                        _S244 = _S245;
                        break;
                    }
                    _S244 = int(3);
                    break;
                }
                if(_S244 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(4U >= _S187)
                        {
                            _S243 = int(2);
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
                                uint _S276 = 4U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S276 + _S191);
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
                        (*kernelContext_1->ss_0)[4U * _S197 + j_8] = m_2;
                        _S243 = int(4);
                        break;
                    }
                    if(_S243 != int(4))
                    {
                        _S242 = _S243;
                        break;
                    }
                    _S242 = int(3);
                    break;
                }
                if(_S242 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(5U >= _S187)
                        {
                            _S241 = int(2);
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
                                uint _S277 = 5U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S277 + _S191);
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
                        (*kernelContext_1->ss_0)[5U * _S197 + j_8] = m_2;
                        _S241 = int(4);
                        break;
                    }
                    if(_S241 != int(4))
                    {
                        _S240 = _S241;
                        break;
                    }
                    _S240 = int(3);
                    break;
                }
                if(_S240 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(6U >= _S187)
                        {
                            _S239 = int(2);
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
                                uint _S278 = 6U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S278 + _S191);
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
                        (*kernelContext_1->ss_0)[6U * _S197 + j_8] = m_2;
                        _S239 = int(4);
                        break;
                    }
                    if(_S239 != int(4))
                    {
                        _S238 = _S239;
                        break;
                    }
                    _S238 = int(3);
                    break;
                }
                if(_S238 != int(3))
                {
                    break;
                }
                for(;;)
                {
                    for(;;)
                    {
                        if(7U >= _S187)
                        {
                            _S237 = int(2);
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
                                uint _S279 = 7U % kernelContext_1->p_0->queries_0;
                                visible_0 = key_1 <= (_S279 + _S191);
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
                        (*kernelContext_1->ss_0)[7U * _S197 + j_8] = m_2;
                        _S237 = int(4);
                        break;
                    }
                    if(_S237 != int(4))
                    {
                        _S236 = _S237;
                        break;
                    }
                    _S236 = int(3);
                    break;
                }
                if(_S236 != int(3))
                {
                    break;
                }
                break;
            }
            j_8 = j_8 + 128U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p0_1 = _S233;
        for(;;)
        {
            if(p0_1 < _S187)
            {
            }
            else
            {
                break;
            }
            float _S280 = dg_negative_infinity_0();
            kw_13 = lane_1;
            m_2 = _S280;
            for(;;)
            {
                if(kw_13 < _S252)
                {
                }
                else
                {
                    break;
                }
                float _S281 = max(m_2, (*kernelContext_1->ss_0)[p0_1 * _S197 + kw_13]);
                kw_13 = kw_13 + _S230;
                m_2 = _S281;
            }
            float m_3 = simd_max(m_2);
            float mOld_1 = (*kernelContext_1->rowM_0)[p0_1];
            float _S282 = max((*kernelContext_1->rowM_0)[p0_1], m_3);
            kw_12 = lane_1;
            sum_3 = 0.0;
            for(;;)
            {
                if(kw_12 < _S252)
                {
                }
                else
                {
                    break;
                }
                float sv_1 = (*kernelContext_1->ss_0)[p0_1 * _S197 + kw_12];
                if(((*kernelContext_1->ss_0)[p0_1 * _S197 + kw_12]) == _S280)
                {
                    w_5 = 0.0;
                }
                else
                {
                    w_5 = exp(sv_1 - _S282);
                }
                (*kernelContext_1->ss_0)[p0_1 * _S197 + kw_12] = w_5;
                float sum_4 = sum_3 + w_5;
                kw_12 = kw_12 + _S230;
                sum_3 = sum_4;
            }
            float sum_5 = simd_sum(sum_3);
            if(mOld_1 == _S280)
            {
                w_5 = 0.0;
            }
            else
            {
                w_5 = exp(mOld_1 - _S282);
            }
            if(_S231)
            {
                (*kernelContext_1->rowA_0)[p0_1] = w_5;
                (*kernelContext_1->rowL_0)[p0_1] = (*kernelContext_1->rowL_0)[p0_1] * w_5 + sum_5;
                (*kernelContext_1->rowM_0)[p0_1] = _S282;
            }
            p0_1 = p0_1 + *kernelContext_1->waves_0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(0U < _S187)
        {
            float a_16 = (*kernelContext_1->rowA_0)[0U];
            lo_2[0U] = lo_2[0U] * (*kernelContext_1->rowA_0)[0U];
            hi_2[0U] = hi_2[0U] * a_16;
        }
        if(1U < _S187)
        {
            float a_17 = (*kernelContext_1->rowA_0)[1U];
            lo_2[1U] = lo_2[1U] * (*kernelContext_1->rowA_0)[1U];
            hi_2[1U] = hi_2[1U] * a_17;
        }
        if(2U < _S187)
        {
            float a_18 = (*kernelContext_1->rowA_0)[2U];
            lo_2[2U] = lo_2[2U] * (*kernelContext_1->rowA_0)[2U];
            hi_2[2U] = hi_2[2U] * a_18;
        }
        if(3U < _S187)
        {
            float a_19 = (*kernelContext_1->rowA_0)[3U];
            lo_2[3U] = lo_2[3U] * (*kernelContext_1->rowA_0)[3U];
            hi_2[3U] = hi_2[3U] * a_19;
        }
        if(4U < _S187)
        {
            float a_20 = (*kernelContext_1->rowA_0)[4U];
            lo_2[4U] = lo_2[4U] * (*kernelContext_1->rowA_0)[4U];
            hi_2[4U] = hi_2[4U] * a_20;
        }
        if(5U < _S187)
        {
            float a_21 = (*kernelContext_1->rowA_0)[5U];
            lo_2[5U] = lo_2[5U] * (*kernelContext_1->rowA_0)[5U];
            hi_2[5U] = hi_2[5U] * a_21;
        }
        if(6U < _S187)
        {
            float a_22 = (*kernelContext_1->rowA_0)[6U];
            lo_2[6U] = lo_2[6U] * (*kernelContext_1->rowA_0)[6U];
            hi_2[6U] = hi_2[6U] * a_22;
        }
        if(7U < _S187)
        {
            float a_23 = (*kernelContext_1->rowA_0)[7U];
            lo_2[7U] = lo_2[7U] * (*kernelContext_1->rowA_0)[7U];
            hi_2[7U] = hi_2[7U] * a_23;
        }
        if(_S234 < _S190)
        {
            kw_13 = _S235;
            for(;;)
            {
                bool _S283 = kw_13 < _S252;
                if(_S283)
                {
                }
                else
                {
                    break;
                }
                thread array<uint, int(8)> vw_1;
                if(_S283)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        keys_2 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + kw_13)) * _S190 + _S234;
                    }
                    else
                    {
                        uint _S284 = c0_1 + kw_13;
                        uint _S285 = _S284 / kernelContext_1->p_0->pageSize_0;
                        uint _S286 = (*(kernelContext_1->table_0+(r_2 + _S285)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S287 = _S284 % kernelContext_1->p_0->pageSize_0;
                        keys_2 = (_S286 + _S287) * _S190 + _S234;
                    }
                    keys_2 = *(kernelContext_1->v_0+keys_2);
                }
                else
                {
                    keys_2 = 0U;
                }
                vw_1[0U] = keys_2;
                uint j_9 = kw_13 + 2U;
                if(j_9 < _S252)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        e_2 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_9)) * _S190 + _S234;
                    }
                    else
                    {
                        uint _S288 = c0_1 + j_9;
                        uint _S289 = _S288 / kernelContext_1->p_0->pageSize_0;
                        uint _S290 = (*(kernelContext_1->table_0+(r_2 + _S289)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S291 = _S288 % kernelContext_1->p_0->pageSize_0;
                        e_2 = (_S290 + _S291) * _S190 + _S234;
                    }
                    e_2 = *(kernelContext_1->v_0+e_2);
                }
                else
                {
                    e_2 = 0U;
                }
                vw_1[1U] = e_2;
                uint j_10 = kw_13 + 4U;
                if(j_10 < _S252)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        w_4 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_10)) * _S190 + _S234;
                    }
                    else
                    {
                        uint _S292 = c0_1 + j_10;
                        uint _S293 = _S292 / kernelContext_1->p_0->pageSize_0;
                        uint _S294 = (*(kernelContext_1->table_0+(r_2 + _S293)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S295 = _S292 % kernelContext_1->p_0->pageSize_0;
                        w_4 = (_S294 + _S295) * _S190 + _S234;
                    }
                    w_4 = *(kernelContext_1->v_0+w_4);
                }
                else
                {
                    w_4 = 0U;
                }
                vw_1[2U] = w_4;
                uint j_11 = kw_13 + 6U;
                if(j_11 < _S252)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        kw_12 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_11)) * _S190 + _S234;
                    }
                    else
                    {
                        uint _S296 = c0_1 + j_11;
                        uint _S297 = _S296 / kernelContext_1->p_0->pageSize_0;
                        uint _S298 = (*(kernelContext_1->table_0+(r_2 + _S297)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S299 = _S296 % kernelContext_1->p_0->pageSize_0;
                        kw_12 = (_S298 + _S299) * _S190 + _S234;
                    }
                    kw_12 = *(kernelContext_1->v_0+kw_12);
                }
                else
                {
                    kw_12 = 0U;
                }
                vw_1[3U] = kw_12;
                uint j_12 = kw_13 + 8U;
                if(j_12 < _S252)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        kw_11 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_12)) * _S190 + _S234;
                    }
                    else
                    {
                        uint _S300 = c0_1 + j_12;
                        uint _S301 = _S300 / kernelContext_1->p_0->pageSize_0;
                        uint _S302 = (*(kernelContext_1->table_0+(r_2 + _S301)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S303 = _S300 % kernelContext_1->p_0->pageSize_0;
                        kw_11 = (_S302 + _S303) * _S190 + _S234;
                    }
                    kw_11 = *(kernelContext_1->v_0+kw_11);
                }
                else
                {
                    kw_11 = 0U;
                }
                vw_1[4U] = kw_11;
                uint j_13 = kw_13 + 10U;
                if(j_13 < _S252)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        kw_10 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_13)) * _S190 + _S234;
                    }
                    else
                    {
                        uint _S304 = c0_1 + j_13;
                        uint _S305 = _S304 / kernelContext_1->p_0->pageSize_0;
                        uint _S306 = (*(kernelContext_1->table_0+(r_2 + _S305)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S307 = _S304 % kernelContext_1->p_0->pageSize_0;
                        kw_10 = (_S306 + _S307) * _S190 + _S234;
                    }
                    kw_10 = *(kernelContext_1->v_0+kw_10);
                }
                else
                {
                    kw_10 = 0U;
                }
                vw_1[5U] = kw_10;
                uint j_14 = kw_13 + 12U;
                if(j_14 < _S252)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        kw_9 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_14)) * _S190 + _S234;
                    }
                    else
                    {
                        uint _S308 = c0_1 + j_14;
                        uint _S309 = _S308 / kernelContext_1->p_0->pageSize_0;
                        uint _S310 = (*(kernelContext_1->table_0+(r_2 + _S309)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S311 = _S308 % kernelContext_1->p_0->pageSize_0;
                        kw_9 = (_S310 + _S311) * _S190 + _S234;
                    }
                    kw_9 = *(kernelContext_1->v_0+kw_9);
                }
                else
                {
                    kw_9 = 0U;
                }
                vw_1[6U] = kw_9;
                uint j_15 = kw_13 + 14U;
                if(j_15 < _S252)
                {
                    if((kernelContext_1->p_0->pageSize_0) == 0U)
                    {
                        kw_8 = (kvHead_1 * kernelContext_1->p_0->cacheKeys_0 + (c0_1 + j_15)) * _S190 + _S234;
                    }
                    else
                    {
                        uint _S312 = c0_1 + j_15;
                        uint _S313 = _S312 / kernelContext_1->p_0->pageSize_0;
                        uint _S314 = (*(kernelContext_1->table_0+(r_2 + _S313)) * kernelContext_1->p_0->kvHeads_0 + kvHead_1) * kernelContext_1->p_0->pageSize_0;
                        uint _S315 = _S312 % kernelContext_1->p_0->pageSize_0;
                        kw_8 = (_S314 + _S315) * _S190 + _S234;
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
                            if(kw_13 >= _S252)
                            {
                                _S251 = int(2);
                                visible_0 = false;
                                break;
                            }
                            float _S316 = attnLo_0(vw_1[0U]);
                            float _S317 = attnHi_0(vw_1[0U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        bool _S318 = 0U >= _S187;
                                        _S186 = _S318;
                                        if(_S318)
                                        {
                                            _S251 = int(5);
                                            break;
                                        }
                                        float pj_64 = (*kernelContext_1->ss_0)[kw_13];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[kw_13], _S316, lo_2[0U]);
                                        hi_2[0U] = fma(pj_64, _S317, hi_2[0U]);
                                        _S251 = int(7);
                                        break;
                                    }
                                    if(_S251 != int(7))
                                    {
                                        _S250 = _S251;
                                        break;
                                    }
                                    _S250 = int(6);
                                    break;
                                }
                                if(_S250 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S187)
                                        {
                                            _S249 = int(5);
                                            break;
                                        }
                                        float pj_65 = (*kernelContext_1->ss_0)[_S197 + kw_13];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S197 + kw_13], _S316, lo_2[1U]);
                                        hi_2[1U] = fma(pj_65, _S317, hi_2[1U]);
                                        _S249 = int(7);
                                        break;
                                    }
                                    if(_S249 != int(7))
                                    {
                                        _S248 = _S249;
                                        break;
                                    }
                                    _S248 = int(6);
                                    break;
                                }
                                if(_S248 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S187)
                                        {
                                            _S247 = int(5);
                                            break;
                                        }
                                        float pj_66 = (*kernelContext_1->ss_0)[2U * _S197 + kw_13];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S197 + kw_13], _S316, lo_2[2U]);
                                        hi_2[2U] = fma(pj_66, _S317, hi_2[2U]);
                                        _S247 = int(7);
                                        break;
                                    }
                                    if(_S247 != int(7))
                                    {
                                        _S246 = _S247;
                                        break;
                                    }
                                    _S246 = int(6);
                                    break;
                                }
                                if(_S246 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S187)
                                        {
                                            _S245 = int(5);
                                            break;
                                        }
                                        float pj_67 = (*kernelContext_1->ss_0)[3U * _S197 + kw_13];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S197 + kw_13], _S316, lo_2[3U]);
                                        hi_2[3U] = fma(pj_67, _S317, hi_2[3U]);
                                        _S245 = int(7);
                                        break;
                                    }
                                    if(_S245 != int(7))
                                    {
                                        _S244 = _S245;
                                        break;
                                    }
                                    _S244 = int(6);
                                    break;
                                }
                                if(_S244 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S187)
                                        {
                                            _S243 = int(5);
                                            break;
                                        }
                                        float pj_68 = (*kernelContext_1->ss_0)[4U * _S197 + kw_13];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S197 + kw_13], _S316, lo_2[4U]);
                                        hi_2[4U] = fma(pj_68, _S317, hi_2[4U]);
                                        _S243 = int(7);
                                        break;
                                    }
                                    if(_S243 != int(7))
                                    {
                                        _S242 = _S243;
                                        break;
                                    }
                                    _S242 = int(6);
                                    break;
                                }
                                if(_S242 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S187)
                                        {
                                            _S241 = int(5);
                                            break;
                                        }
                                        float pj_69 = (*kernelContext_1->ss_0)[5U * _S197 + kw_13];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S197 + kw_13], _S316, lo_2[5U]);
                                        hi_2[5U] = fma(pj_69, _S317, hi_2[5U]);
                                        _S241 = int(7);
                                        break;
                                    }
                                    if(_S241 != int(7))
                                    {
                                        _S240 = _S241;
                                        break;
                                    }
                                    _S240 = int(6);
                                    break;
                                }
                                if(_S240 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S187)
                                        {
                                            _S239 = int(5);
                                            break;
                                        }
                                        float pj_70 = (*kernelContext_1->ss_0)[6U * _S197 + kw_13];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S197 + kw_13], _S316, lo_2[6U]);
                                        hi_2[6U] = fma(pj_70, _S317, hi_2[6U]);
                                        _S239 = int(7);
                                        break;
                                    }
                                    if(_S239 != int(7))
                                    {
                                        _S238 = _S239;
                                        break;
                                    }
                                    _S238 = int(6);
                                    break;
                                }
                                if(_S238 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S187)
                                        {
                                            _S237 = int(5);
                                            break;
                                        }
                                        float pj_71 = (*kernelContext_1->ss_0)[7U * _S197 + kw_13];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S197 + kw_13], _S316, lo_2[7U]);
                                        hi_2[7U] = fma(pj_71, _S317, hi_2[7U]);
                                        _S237 = int(7);
                                        break;
                                    }
                                    if(_S237 != int(7))
                                    {
                                        _S236 = _S237;
                                        break;
                                    }
                                    _S236 = int(6);
                                    break;
                                }
                                if(_S236 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S251 = int(4);
                            visible_0 = _S186;
                            break;
                        }
                        if(_S251 != int(4))
                        {
                            _S250 = _S251;
                            break;
                        }
                        _S250 = int(3);
                        break;
                    }
                    if(_S250 != int(3))
                    {
                        break;
                    }
                    int _S319;
                    int _S320;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_9 >= _S252)
                            {
                                _S249 = int(2);
                                break;
                            }
                            float _S321 = attnLo_0(vw_1[1U]);
                            float _S322 = attnHi_0(vw_1[1U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S249 = int(5);
                                            break;
                                        }
                                        float pj_72 = (*kernelContext_1->ss_0)[j_9];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_9], _S321, lo_2[0U]);
                                        hi_2[0U] = fma(pj_72, _S322, hi_2[0U]);
                                        _S249 = int(7);
                                        break;
                                    }
                                    if(_S249 != int(7))
                                    {
                                        _S248 = _S249;
                                        break;
                                    }
                                    _S248 = int(6);
                                    break;
                                }
                                if(_S248 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S187)
                                        {
                                            _S247 = int(5);
                                            break;
                                        }
                                        float pj_73 = (*kernelContext_1->ss_0)[_S197 + j_9];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S197 + j_9], _S321, lo_2[1U]);
                                        hi_2[1U] = fma(pj_73, _S322, hi_2[1U]);
                                        _S247 = int(7);
                                        break;
                                    }
                                    if(_S247 != int(7))
                                    {
                                        _S246 = _S247;
                                        break;
                                    }
                                    _S246 = int(6);
                                    break;
                                }
                                if(_S246 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S187)
                                        {
                                            _S245 = int(5);
                                            break;
                                        }
                                        float pj_74 = (*kernelContext_1->ss_0)[2U * _S197 + j_9];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S197 + j_9], _S321, lo_2[2U]);
                                        hi_2[2U] = fma(pj_74, _S322, hi_2[2U]);
                                        _S245 = int(7);
                                        break;
                                    }
                                    if(_S245 != int(7))
                                    {
                                        _S244 = _S245;
                                        break;
                                    }
                                    _S244 = int(6);
                                    break;
                                }
                                if(_S244 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S187)
                                        {
                                            _S243 = int(5);
                                            break;
                                        }
                                        float pj_75 = (*kernelContext_1->ss_0)[3U * _S197 + j_9];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S197 + j_9], _S321, lo_2[3U]);
                                        hi_2[3U] = fma(pj_75, _S322, hi_2[3U]);
                                        _S243 = int(7);
                                        break;
                                    }
                                    if(_S243 != int(7))
                                    {
                                        _S242 = _S243;
                                        break;
                                    }
                                    _S242 = int(6);
                                    break;
                                }
                                if(_S242 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S187)
                                        {
                                            _S241 = int(5);
                                            break;
                                        }
                                        float pj_76 = (*kernelContext_1->ss_0)[4U * _S197 + j_9];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S197 + j_9], _S321, lo_2[4U]);
                                        hi_2[4U] = fma(pj_76, _S322, hi_2[4U]);
                                        _S241 = int(7);
                                        break;
                                    }
                                    if(_S241 != int(7))
                                    {
                                        _S240 = _S241;
                                        break;
                                    }
                                    _S240 = int(6);
                                    break;
                                }
                                if(_S240 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S187)
                                        {
                                            _S239 = int(5);
                                            break;
                                        }
                                        float pj_77 = (*kernelContext_1->ss_0)[5U * _S197 + j_9];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S197 + j_9], _S321, lo_2[5U]);
                                        hi_2[5U] = fma(pj_77, _S322, hi_2[5U]);
                                        _S239 = int(7);
                                        break;
                                    }
                                    if(_S239 != int(7))
                                    {
                                        _S238 = _S239;
                                        break;
                                    }
                                    _S238 = int(6);
                                    break;
                                }
                                if(_S238 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S187)
                                        {
                                            _S237 = int(5);
                                            break;
                                        }
                                        float pj_78 = (*kernelContext_1->ss_0)[6U * _S197 + j_9];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S197 + j_9], _S321, lo_2[6U]);
                                        hi_2[6U] = fma(pj_78, _S322, hi_2[6U]);
                                        _S237 = int(7);
                                        break;
                                    }
                                    if(_S237 != int(7))
                                    {
                                        _S236 = _S237;
                                        break;
                                    }
                                    _S236 = int(6);
                                    break;
                                }
                                if(_S236 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S187)
                                        {
                                            _S320 = int(5);
                                            break;
                                        }
                                        float pj_79 = (*kernelContext_1->ss_0)[7U * _S197 + j_9];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S197 + j_9], _S321, lo_2[7U]);
                                        hi_2[7U] = fma(pj_79, _S322, hi_2[7U]);
                                        _S320 = int(7);
                                        break;
                                    }
                                    if(_S320 != int(7))
                                    {
                                        _S319 = _S320;
                                        break;
                                    }
                                    _S319 = int(6);
                                    break;
                                }
                                if(_S319 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S249 = int(4);
                            break;
                        }
                        if(_S249 != int(4))
                        {
                            _S248 = _S249;
                            break;
                        }
                        _S248 = int(3);
                        break;
                    }
                    if(_S248 != int(3))
                    {
                        break;
                    }
                    int _S323;
                    int _S324;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_10 >= _S252)
                            {
                                _S247 = int(2);
                                break;
                            }
                            float _S325 = attnLo_0(vw_1[2U]);
                            float _S326 = attnHi_0(vw_1[2U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S247 = int(5);
                                            break;
                                        }
                                        float pj_80 = (*kernelContext_1->ss_0)[j_10];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_10], _S325, lo_2[0U]);
                                        hi_2[0U] = fma(pj_80, _S326, hi_2[0U]);
                                        _S247 = int(7);
                                        break;
                                    }
                                    if(_S247 != int(7))
                                    {
                                        _S246 = _S247;
                                        break;
                                    }
                                    _S246 = int(6);
                                    break;
                                }
                                if(_S246 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S187)
                                        {
                                            _S245 = int(5);
                                            break;
                                        }
                                        float pj_81 = (*kernelContext_1->ss_0)[_S197 + j_10];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S197 + j_10], _S325, lo_2[1U]);
                                        hi_2[1U] = fma(pj_81, _S326, hi_2[1U]);
                                        _S245 = int(7);
                                        break;
                                    }
                                    if(_S245 != int(7))
                                    {
                                        _S244 = _S245;
                                        break;
                                    }
                                    _S244 = int(6);
                                    break;
                                }
                                if(_S244 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S187)
                                        {
                                            _S243 = int(5);
                                            break;
                                        }
                                        float pj_82 = (*kernelContext_1->ss_0)[2U * _S197 + j_10];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S197 + j_10], _S325, lo_2[2U]);
                                        hi_2[2U] = fma(pj_82, _S326, hi_2[2U]);
                                        _S243 = int(7);
                                        break;
                                    }
                                    if(_S243 != int(7))
                                    {
                                        _S242 = _S243;
                                        break;
                                    }
                                    _S242 = int(6);
                                    break;
                                }
                                if(_S242 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S187)
                                        {
                                            _S241 = int(5);
                                            break;
                                        }
                                        float pj_83 = (*kernelContext_1->ss_0)[3U * _S197 + j_10];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S197 + j_10], _S325, lo_2[3U]);
                                        hi_2[3U] = fma(pj_83, _S326, hi_2[3U]);
                                        _S241 = int(7);
                                        break;
                                    }
                                    if(_S241 != int(7))
                                    {
                                        _S240 = _S241;
                                        break;
                                    }
                                    _S240 = int(6);
                                    break;
                                }
                                if(_S240 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S187)
                                        {
                                            _S239 = int(5);
                                            break;
                                        }
                                        float pj_84 = (*kernelContext_1->ss_0)[4U * _S197 + j_10];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S197 + j_10], _S325, lo_2[4U]);
                                        hi_2[4U] = fma(pj_84, _S326, hi_2[4U]);
                                        _S239 = int(7);
                                        break;
                                    }
                                    if(_S239 != int(7))
                                    {
                                        _S238 = _S239;
                                        break;
                                    }
                                    _S238 = int(6);
                                    break;
                                }
                                if(_S238 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S187)
                                        {
                                            _S237 = int(5);
                                            break;
                                        }
                                        float pj_85 = (*kernelContext_1->ss_0)[5U * _S197 + j_10];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S197 + j_10], _S325, lo_2[5U]);
                                        hi_2[5U] = fma(pj_85, _S326, hi_2[5U]);
                                        _S237 = int(7);
                                        break;
                                    }
                                    if(_S237 != int(7))
                                    {
                                        _S236 = _S237;
                                        break;
                                    }
                                    _S236 = int(6);
                                    break;
                                }
                                if(_S236 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S187)
                                        {
                                            _S320 = int(5);
                                            break;
                                        }
                                        float pj_86 = (*kernelContext_1->ss_0)[6U * _S197 + j_10];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S197 + j_10], _S325, lo_2[6U]);
                                        hi_2[6U] = fma(pj_86, _S326, hi_2[6U]);
                                        _S320 = int(7);
                                        break;
                                    }
                                    if(_S320 != int(7))
                                    {
                                        _S319 = _S320;
                                        break;
                                    }
                                    _S319 = int(6);
                                    break;
                                }
                                if(_S319 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S187)
                                        {
                                            _S324 = int(5);
                                            break;
                                        }
                                        float pj_87 = (*kernelContext_1->ss_0)[7U * _S197 + j_10];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S197 + j_10], _S325, lo_2[7U]);
                                        hi_2[7U] = fma(pj_87, _S326, hi_2[7U]);
                                        _S324 = int(7);
                                        break;
                                    }
                                    if(_S324 != int(7))
                                    {
                                        _S323 = _S324;
                                        break;
                                    }
                                    _S323 = int(6);
                                    break;
                                }
                                if(_S323 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S247 = int(4);
                            break;
                        }
                        if(_S247 != int(4))
                        {
                            _S246 = _S247;
                            break;
                        }
                        _S246 = int(3);
                        break;
                    }
                    if(_S246 != int(3))
                    {
                        break;
                    }
                    int _S327;
                    int _S328;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_11 >= _S252)
                            {
                                _S245 = int(2);
                                break;
                            }
                            float _S329 = attnLo_0(vw_1[3U]);
                            float _S330 = attnHi_0(vw_1[3U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S245 = int(5);
                                            break;
                                        }
                                        float pj_88 = (*kernelContext_1->ss_0)[j_11];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_11], _S329, lo_2[0U]);
                                        hi_2[0U] = fma(pj_88, _S330, hi_2[0U]);
                                        _S245 = int(7);
                                        break;
                                    }
                                    if(_S245 != int(7))
                                    {
                                        _S244 = _S245;
                                        break;
                                    }
                                    _S244 = int(6);
                                    break;
                                }
                                if(_S244 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S187)
                                        {
                                            _S243 = int(5);
                                            break;
                                        }
                                        float pj_89 = (*kernelContext_1->ss_0)[_S197 + j_11];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S197 + j_11], _S329, lo_2[1U]);
                                        hi_2[1U] = fma(pj_89, _S330, hi_2[1U]);
                                        _S243 = int(7);
                                        break;
                                    }
                                    if(_S243 != int(7))
                                    {
                                        _S242 = _S243;
                                        break;
                                    }
                                    _S242 = int(6);
                                    break;
                                }
                                if(_S242 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S187)
                                        {
                                            _S241 = int(5);
                                            break;
                                        }
                                        float pj_90 = (*kernelContext_1->ss_0)[2U * _S197 + j_11];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S197 + j_11], _S329, lo_2[2U]);
                                        hi_2[2U] = fma(pj_90, _S330, hi_2[2U]);
                                        _S241 = int(7);
                                        break;
                                    }
                                    if(_S241 != int(7))
                                    {
                                        _S240 = _S241;
                                        break;
                                    }
                                    _S240 = int(6);
                                    break;
                                }
                                if(_S240 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S187)
                                        {
                                            _S239 = int(5);
                                            break;
                                        }
                                        float pj_91 = (*kernelContext_1->ss_0)[3U * _S197 + j_11];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S197 + j_11], _S329, lo_2[3U]);
                                        hi_2[3U] = fma(pj_91, _S330, hi_2[3U]);
                                        _S239 = int(7);
                                        break;
                                    }
                                    if(_S239 != int(7))
                                    {
                                        _S238 = _S239;
                                        break;
                                    }
                                    _S238 = int(6);
                                    break;
                                }
                                if(_S238 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S187)
                                        {
                                            _S237 = int(5);
                                            break;
                                        }
                                        float pj_92 = (*kernelContext_1->ss_0)[4U * _S197 + j_11];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S197 + j_11], _S329, lo_2[4U]);
                                        hi_2[4U] = fma(pj_92, _S330, hi_2[4U]);
                                        _S237 = int(7);
                                        break;
                                    }
                                    if(_S237 != int(7))
                                    {
                                        _S236 = _S237;
                                        break;
                                    }
                                    _S236 = int(6);
                                    break;
                                }
                                if(_S236 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S187)
                                        {
                                            _S320 = int(5);
                                            break;
                                        }
                                        float pj_93 = (*kernelContext_1->ss_0)[5U * _S197 + j_11];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S197 + j_11], _S329, lo_2[5U]);
                                        hi_2[5U] = fma(pj_93, _S330, hi_2[5U]);
                                        _S320 = int(7);
                                        break;
                                    }
                                    if(_S320 != int(7))
                                    {
                                        _S319 = _S320;
                                        break;
                                    }
                                    _S319 = int(6);
                                    break;
                                }
                                if(_S319 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S187)
                                        {
                                            _S324 = int(5);
                                            break;
                                        }
                                        float pj_94 = (*kernelContext_1->ss_0)[6U * _S197 + j_11];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S197 + j_11], _S329, lo_2[6U]);
                                        hi_2[6U] = fma(pj_94, _S330, hi_2[6U]);
                                        _S324 = int(7);
                                        break;
                                    }
                                    if(_S324 != int(7))
                                    {
                                        _S323 = _S324;
                                        break;
                                    }
                                    _S323 = int(6);
                                    break;
                                }
                                if(_S323 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S187)
                                        {
                                            _S328 = int(5);
                                            break;
                                        }
                                        float pj_95 = (*kernelContext_1->ss_0)[7U * _S197 + j_11];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S197 + j_11], _S329, lo_2[7U]);
                                        hi_2[7U] = fma(pj_95, _S330, hi_2[7U]);
                                        _S328 = int(7);
                                        break;
                                    }
                                    if(_S328 != int(7))
                                    {
                                        _S327 = _S328;
                                        break;
                                    }
                                    _S327 = int(6);
                                    break;
                                }
                                if(_S327 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S245 = int(4);
                            break;
                        }
                        if(_S245 != int(4))
                        {
                            _S244 = _S245;
                            break;
                        }
                        _S244 = int(3);
                        break;
                    }
                    if(_S244 != int(3))
                    {
                        break;
                    }
                    int _S331;
                    int _S332;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_12 >= _S252)
                            {
                                _S243 = int(2);
                                break;
                            }
                            float _S333 = attnLo_0(vw_1[4U]);
                            float _S334 = attnHi_0(vw_1[4U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S243 = int(5);
                                            break;
                                        }
                                        float pj_96 = (*kernelContext_1->ss_0)[j_12];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_12], _S333, lo_2[0U]);
                                        hi_2[0U] = fma(pj_96, _S334, hi_2[0U]);
                                        _S243 = int(7);
                                        break;
                                    }
                                    if(_S243 != int(7))
                                    {
                                        _S242 = _S243;
                                        break;
                                    }
                                    _S242 = int(6);
                                    break;
                                }
                                if(_S242 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S187)
                                        {
                                            _S241 = int(5);
                                            break;
                                        }
                                        float pj_97 = (*kernelContext_1->ss_0)[_S197 + j_12];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S197 + j_12], _S333, lo_2[1U]);
                                        hi_2[1U] = fma(pj_97, _S334, hi_2[1U]);
                                        _S241 = int(7);
                                        break;
                                    }
                                    if(_S241 != int(7))
                                    {
                                        _S240 = _S241;
                                        break;
                                    }
                                    _S240 = int(6);
                                    break;
                                }
                                if(_S240 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S187)
                                        {
                                            _S239 = int(5);
                                            break;
                                        }
                                        float pj_98 = (*kernelContext_1->ss_0)[2U * _S197 + j_12];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S197 + j_12], _S333, lo_2[2U]);
                                        hi_2[2U] = fma(pj_98, _S334, hi_2[2U]);
                                        _S239 = int(7);
                                        break;
                                    }
                                    if(_S239 != int(7))
                                    {
                                        _S238 = _S239;
                                        break;
                                    }
                                    _S238 = int(6);
                                    break;
                                }
                                if(_S238 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S187)
                                        {
                                            _S237 = int(5);
                                            break;
                                        }
                                        float pj_99 = (*kernelContext_1->ss_0)[3U * _S197 + j_12];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S197 + j_12], _S333, lo_2[3U]);
                                        hi_2[3U] = fma(pj_99, _S334, hi_2[3U]);
                                        _S237 = int(7);
                                        break;
                                    }
                                    if(_S237 != int(7))
                                    {
                                        _S236 = _S237;
                                        break;
                                    }
                                    _S236 = int(6);
                                    break;
                                }
                                if(_S236 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S187)
                                        {
                                            _S320 = int(5);
                                            break;
                                        }
                                        float pj_100 = (*kernelContext_1->ss_0)[4U * _S197 + j_12];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S197 + j_12], _S333, lo_2[4U]);
                                        hi_2[4U] = fma(pj_100, _S334, hi_2[4U]);
                                        _S320 = int(7);
                                        break;
                                    }
                                    if(_S320 != int(7))
                                    {
                                        _S319 = _S320;
                                        break;
                                    }
                                    _S319 = int(6);
                                    break;
                                }
                                if(_S319 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S187)
                                        {
                                            _S324 = int(5);
                                            break;
                                        }
                                        float pj_101 = (*kernelContext_1->ss_0)[5U * _S197 + j_12];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S197 + j_12], _S333, lo_2[5U]);
                                        hi_2[5U] = fma(pj_101, _S334, hi_2[5U]);
                                        _S324 = int(7);
                                        break;
                                    }
                                    if(_S324 != int(7))
                                    {
                                        _S323 = _S324;
                                        break;
                                    }
                                    _S323 = int(6);
                                    break;
                                }
                                if(_S323 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S187)
                                        {
                                            _S328 = int(5);
                                            break;
                                        }
                                        float pj_102 = (*kernelContext_1->ss_0)[6U * _S197 + j_12];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S197 + j_12], _S333, lo_2[6U]);
                                        hi_2[6U] = fma(pj_102, _S334, hi_2[6U]);
                                        _S328 = int(7);
                                        break;
                                    }
                                    if(_S328 != int(7))
                                    {
                                        _S327 = _S328;
                                        break;
                                    }
                                    _S327 = int(6);
                                    break;
                                }
                                if(_S327 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S187)
                                        {
                                            _S332 = int(5);
                                            break;
                                        }
                                        float pj_103 = (*kernelContext_1->ss_0)[7U * _S197 + j_12];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S197 + j_12], _S333, lo_2[7U]);
                                        hi_2[7U] = fma(pj_103, _S334, hi_2[7U]);
                                        _S332 = int(7);
                                        break;
                                    }
                                    if(_S332 != int(7))
                                    {
                                        _S331 = _S332;
                                        break;
                                    }
                                    _S331 = int(6);
                                    break;
                                }
                                if(_S331 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S243 = int(4);
                            break;
                        }
                        if(_S243 != int(4))
                        {
                            _S242 = _S243;
                            break;
                        }
                        _S242 = int(3);
                        break;
                    }
                    if(_S242 != int(3))
                    {
                        break;
                    }
                    int _S335;
                    int _S336;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_13 >= _S252)
                            {
                                _S241 = int(2);
                                break;
                            }
                            float _S337 = attnLo_0(vw_1[5U]);
                            float _S338 = attnHi_0(vw_1[5U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S241 = int(5);
                                            break;
                                        }
                                        float pj_104 = (*kernelContext_1->ss_0)[j_13];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_13], _S337, lo_2[0U]);
                                        hi_2[0U] = fma(pj_104, _S338, hi_2[0U]);
                                        _S241 = int(7);
                                        break;
                                    }
                                    if(_S241 != int(7))
                                    {
                                        _S240 = _S241;
                                        break;
                                    }
                                    _S240 = int(6);
                                    break;
                                }
                                if(_S240 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S187)
                                        {
                                            _S239 = int(5);
                                            break;
                                        }
                                        float pj_105 = (*kernelContext_1->ss_0)[_S197 + j_13];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S197 + j_13], _S337, lo_2[1U]);
                                        hi_2[1U] = fma(pj_105, _S338, hi_2[1U]);
                                        _S239 = int(7);
                                        break;
                                    }
                                    if(_S239 != int(7))
                                    {
                                        _S238 = _S239;
                                        break;
                                    }
                                    _S238 = int(6);
                                    break;
                                }
                                if(_S238 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S187)
                                        {
                                            _S237 = int(5);
                                            break;
                                        }
                                        float pj_106 = (*kernelContext_1->ss_0)[2U * _S197 + j_13];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S197 + j_13], _S337, lo_2[2U]);
                                        hi_2[2U] = fma(pj_106, _S338, hi_2[2U]);
                                        _S237 = int(7);
                                        break;
                                    }
                                    if(_S237 != int(7))
                                    {
                                        _S236 = _S237;
                                        break;
                                    }
                                    _S236 = int(6);
                                    break;
                                }
                                if(_S236 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S187)
                                        {
                                            _S320 = int(5);
                                            break;
                                        }
                                        float pj_107 = (*kernelContext_1->ss_0)[3U * _S197 + j_13];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S197 + j_13], _S337, lo_2[3U]);
                                        hi_2[3U] = fma(pj_107, _S338, hi_2[3U]);
                                        _S320 = int(7);
                                        break;
                                    }
                                    if(_S320 != int(7))
                                    {
                                        _S319 = _S320;
                                        break;
                                    }
                                    _S319 = int(6);
                                    break;
                                }
                                if(_S319 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S187)
                                        {
                                            _S324 = int(5);
                                            break;
                                        }
                                        float pj_108 = (*kernelContext_1->ss_0)[4U * _S197 + j_13];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S197 + j_13], _S337, lo_2[4U]);
                                        hi_2[4U] = fma(pj_108, _S338, hi_2[4U]);
                                        _S324 = int(7);
                                        break;
                                    }
                                    if(_S324 != int(7))
                                    {
                                        _S323 = _S324;
                                        break;
                                    }
                                    _S323 = int(6);
                                    break;
                                }
                                if(_S323 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S187)
                                        {
                                            _S328 = int(5);
                                            break;
                                        }
                                        float pj_109 = (*kernelContext_1->ss_0)[5U * _S197 + j_13];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S197 + j_13], _S337, lo_2[5U]);
                                        hi_2[5U] = fma(pj_109, _S338, hi_2[5U]);
                                        _S328 = int(7);
                                        break;
                                    }
                                    if(_S328 != int(7))
                                    {
                                        _S327 = _S328;
                                        break;
                                    }
                                    _S327 = int(6);
                                    break;
                                }
                                if(_S327 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S187)
                                        {
                                            _S332 = int(5);
                                            break;
                                        }
                                        float pj_110 = (*kernelContext_1->ss_0)[6U * _S197 + j_13];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S197 + j_13], _S337, lo_2[6U]);
                                        hi_2[6U] = fma(pj_110, _S338, hi_2[6U]);
                                        _S332 = int(7);
                                        break;
                                    }
                                    if(_S332 != int(7))
                                    {
                                        _S331 = _S332;
                                        break;
                                    }
                                    _S331 = int(6);
                                    break;
                                }
                                if(_S331 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S187)
                                        {
                                            _S336 = int(5);
                                            break;
                                        }
                                        float pj_111 = (*kernelContext_1->ss_0)[7U * _S197 + j_13];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S197 + j_13], _S337, lo_2[7U]);
                                        hi_2[7U] = fma(pj_111, _S338, hi_2[7U]);
                                        _S336 = int(7);
                                        break;
                                    }
                                    if(_S336 != int(7))
                                    {
                                        _S335 = _S336;
                                        break;
                                    }
                                    _S335 = int(6);
                                    break;
                                }
                                if(_S335 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S241 = int(4);
                            break;
                        }
                        if(_S241 != int(4))
                        {
                            _S240 = _S241;
                            break;
                        }
                        _S240 = int(3);
                        break;
                    }
                    if(_S240 != int(3))
                    {
                        break;
                    }
                    int _S339;
                    int _S340;
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_14 >= _S252)
                            {
                                _S239 = int(2);
                                break;
                            }
                            float _S341 = attnLo_0(vw_1[6U]);
                            float _S342 = attnHi_0(vw_1[6U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S239 = int(5);
                                            break;
                                        }
                                        float pj_112 = (*kernelContext_1->ss_0)[j_14];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_14], _S341, lo_2[0U]);
                                        hi_2[0U] = fma(pj_112, _S342, hi_2[0U]);
                                        _S239 = int(7);
                                        break;
                                    }
                                    if(_S239 != int(7))
                                    {
                                        _S238 = _S239;
                                        break;
                                    }
                                    _S238 = int(6);
                                    break;
                                }
                                if(_S238 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S187)
                                        {
                                            _S237 = int(5);
                                            break;
                                        }
                                        float pj_113 = (*kernelContext_1->ss_0)[_S197 + j_14];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S197 + j_14], _S341, lo_2[1U]);
                                        hi_2[1U] = fma(pj_113, _S342, hi_2[1U]);
                                        _S237 = int(7);
                                        break;
                                    }
                                    if(_S237 != int(7))
                                    {
                                        _S236 = _S237;
                                        break;
                                    }
                                    _S236 = int(6);
                                    break;
                                }
                                if(_S236 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S187)
                                        {
                                            _S320 = int(5);
                                            break;
                                        }
                                        float pj_114 = (*kernelContext_1->ss_0)[2U * _S197 + j_14];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S197 + j_14], _S341, lo_2[2U]);
                                        hi_2[2U] = fma(pj_114, _S342, hi_2[2U]);
                                        _S320 = int(7);
                                        break;
                                    }
                                    if(_S320 != int(7))
                                    {
                                        _S319 = _S320;
                                        break;
                                    }
                                    _S319 = int(6);
                                    break;
                                }
                                if(_S319 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S187)
                                        {
                                            _S324 = int(5);
                                            break;
                                        }
                                        float pj_115 = (*kernelContext_1->ss_0)[3U * _S197 + j_14];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S197 + j_14], _S341, lo_2[3U]);
                                        hi_2[3U] = fma(pj_115, _S342, hi_2[3U]);
                                        _S324 = int(7);
                                        break;
                                    }
                                    if(_S324 != int(7))
                                    {
                                        _S323 = _S324;
                                        break;
                                    }
                                    _S323 = int(6);
                                    break;
                                }
                                if(_S323 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S187)
                                        {
                                            _S328 = int(5);
                                            break;
                                        }
                                        float pj_116 = (*kernelContext_1->ss_0)[4U * _S197 + j_14];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S197 + j_14], _S341, lo_2[4U]);
                                        hi_2[4U] = fma(pj_116, _S342, hi_2[4U]);
                                        _S328 = int(7);
                                        break;
                                    }
                                    if(_S328 != int(7))
                                    {
                                        _S327 = _S328;
                                        break;
                                    }
                                    _S327 = int(6);
                                    break;
                                }
                                if(_S327 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S187)
                                        {
                                            _S332 = int(5);
                                            break;
                                        }
                                        float pj_117 = (*kernelContext_1->ss_0)[5U * _S197 + j_14];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S197 + j_14], _S341, lo_2[5U]);
                                        hi_2[5U] = fma(pj_117, _S342, hi_2[5U]);
                                        _S332 = int(7);
                                        break;
                                    }
                                    if(_S332 != int(7))
                                    {
                                        _S331 = _S332;
                                        break;
                                    }
                                    _S331 = int(6);
                                    break;
                                }
                                if(_S331 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S187)
                                        {
                                            _S336 = int(5);
                                            break;
                                        }
                                        float pj_118 = (*kernelContext_1->ss_0)[6U * _S197 + j_14];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S197 + j_14], _S341, lo_2[6U]);
                                        hi_2[6U] = fma(pj_118, _S342, hi_2[6U]);
                                        _S336 = int(7);
                                        break;
                                    }
                                    if(_S336 != int(7))
                                    {
                                        _S335 = _S336;
                                        break;
                                    }
                                    _S335 = int(6);
                                    break;
                                }
                                if(_S335 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(7U >= _S187)
                                        {
                                            _S340 = int(5);
                                            break;
                                        }
                                        float pj_119 = (*kernelContext_1->ss_0)[7U * _S197 + j_14];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S197 + j_14], _S341, lo_2[7U]);
                                        hi_2[7U] = fma(pj_119, _S342, hi_2[7U]);
                                        _S340 = int(7);
                                        break;
                                    }
                                    if(_S340 != int(7))
                                    {
                                        _S339 = _S340;
                                        break;
                                    }
                                    _S339 = int(6);
                                    break;
                                }
                                if(_S339 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S239 = int(4);
                            break;
                        }
                        if(_S239 != int(4))
                        {
                            _S238 = _S239;
                            break;
                        }
                        _S238 = int(3);
                        break;
                    }
                    if(_S238 != int(3))
                    {
                        break;
                    }
                    for(;;)
                    {
                        for(;;)
                        {
                            if(j_15 >= _S252)
                            {
                                _S237 = int(2);
                                break;
                            }
                            float _S343 = attnLo_0(vw_1[7U]);
                            float _S344 = attnHi_0(vw_1[7U]);
                            for(;;)
                            {
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(visible_0)
                                        {
                                            _S237 = int(5);
                                            break;
                                        }
                                        float pj_120 = (*kernelContext_1->ss_0)[j_15];
                                        lo_2[0U] = fma((*kernelContext_1->ss_0)[j_15], _S343, lo_2[0U]);
                                        hi_2[0U] = fma(pj_120, _S344, hi_2[0U]);
                                        _S237 = int(7);
                                        break;
                                    }
                                    if(_S237 != int(7))
                                    {
                                        _S236 = _S237;
                                        break;
                                    }
                                    _S236 = int(6);
                                    break;
                                }
                                if(_S236 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(1U >= _S187)
                                        {
                                            _S320 = int(5);
                                            break;
                                        }
                                        float pj_121 = (*kernelContext_1->ss_0)[_S197 + j_15];
                                        lo_2[1U] = fma((*kernelContext_1->ss_0)[_S197 + j_15], _S343, lo_2[1U]);
                                        hi_2[1U] = fma(pj_121, _S344, hi_2[1U]);
                                        _S320 = int(7);
                                        break;
                                    }
                                    if(_S320 != int(7))
                                    {
                                        _S319 = _S320;
                                        break;
                                    }
                                    _S319 = int(6);
                                    break;
                                }
                                if(_S319 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(2U >= _S187)
                                        {
                                            _S324 = int(5);
                                            break;
                                        }
                                        float pj_122 = (*kernelContext_1->ss_0)[2U * _S197 + j_15];
                                        lo_2[2U] = fma((*kernelContext_1->ss_0)[2U * _S197 + j_15], _S343, lo_2[2U]);
                                        hi_2[2U] = fma(pj_122, _S344, hi_2[2U]);
                                        _S324 = int(7);
                                        break;
                                    }
                                    if(_S324 != int(7))
                                    {
                                        _S323 = _S324;
                                        break;
                                    }
                                    _S323 = int(6);
                                    break;
                                }
                                if(_S323 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(3U >= _S187)
                                        {
                                            _S328 = int(5);
                                            break;
                                        }
                                        float pj_123 = (*kernelContext_1->ss_0)[3U * _S197 + j_15];
                                        lo_2[3U] = fma((*kernelContext_1->ss_0)[3U * _S197 + j_15], _S343, lo_2[3U]);
                                        hi_2[3U] = fma(pj_123, _S344, hi_2[3U]);
                                        _S328 = int(7);
                                        break;
                                    }
                                    if(_S328 != int(7))
                                    {
                                        _S327 = _S328;
                                        break;
                                    }
                                    _S327 = int(6);
                                    break;
                                }
                                if(_S327 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(4U >= _S187)
                                        {
                                            _S332 = int(5);
                                            break;
                                        }
                                        float pj_124 = (*kernelContext_1->ss_0)[4U * _S197 + j_15];
                                        lo_2[4U] = fma((*kernelContext_1->ss_0)[4U * _S197 + j_15], _S343, lo_2[4U]);
                                        hi_2[4U] = fma(pj_124, _S344, hi_2[4U]);
                                        _S332 = int(7);
                                        break;
                                    }
                                    if(_S332 != int(7))
                                    {
                                        _S331 = _S332;
                                        break;
                                    }
                                    _S331 = int(6);
                                    break;
                                }
                                if(_S331 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(5U >= _S187)
                                        {
                                            _S336 = int(5);
                                            break;
                                        }
                                        float pj_125 = (*kernelContext_1->ss_0)[5U * _S197 + j_15];
                                        lo_2[5U] = fma((*kernelContext_1->ss_0)[5U * _S197 + j_15], _S343, lo_2[5U]);
                                        hi_2[5U] = fma(pj_125, _S344, hi_2[5U]);
                                        _S336 = int(7);
                                        break;
                                    }
                                    if(_S336 != int(7))
                                    {
                                        _S335 = _S336;
                                        break;
                                    }
                                    _S335 = int(6);
                                    break;
                                }
                                if(_S335 != int(6))
                                {
                                    break;
                                }
                                for(;;)
                                {
                                    for(;;)
                                    {
                                        if(6U >= _S187)
                                        {
                                            _S340 = int(5);
                                            break;
                                        }
                                        float pj_126 = (*kernelContext_1->ss_0)[6U * _S197 + j_15];
                                        lo_2[6U] = fma((*kernelContext_1->ss_0)[6U * _S197 + j_15], _S343, lo_2[6U]);
                                        hi_2[6U] = fma(pj_126, _S344, hi_2[6U]);
                                        _S340 = int(7);
                                        break;
                                    }
                                    if(_S340 != int(7))
                                    {
                                        _S339 = _S340;
                                        break;
                                    }
                                    _S339 = int(6);
                                    break;
                                }
                                if(_S339 != int(6))
                                {
                                    break;
                                }
                                int _S345;
                                for(;;)
                                {
                                    int _S346;
                                    for(;;)
                                    {
                                        if(7U >= _S187)
                                        {
                                            _S346 = int(5);
                                            break;
                                        }
                                        float pj_127 = (*kernelContext_1->ss_0)[7U * _S197 + j_15];
                                        lo_2[7U] = fma((*kernelContext_1->ss_0)[7U * _S197 + j_15], _S343, lo_2[7U]);
                                        hi_2[7U] = fma(pj_127, _S344, hi_2[7U]);
                                        _S346 = int(7);
                                        break;
                                    }
                                    if(_S346 != int(7))
                                    {
                                        _S345 = _S346;
                                        break;
                                    }
                                    _S345 = int(6);
                                    break;
                                }
                                if(_S345 != int(6))
                                {
                                    break;
                                }
                                break;
                            }
                            _S237 = int(4);
                            break;
                        }
                        if(_S237 != int(4))
                        {
                            _S236 = _S237;
                            break;
                        }
                        _S236 = int(3);
                        break;
                    }
                    if(_S236 != int(3))
                    {
                        break;
                    }
                    break;
                }
                kw_13 = kw_13 + 16U;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0_1 = c0_1 + _S197;
    }
    r_2 = 0U;
    for(;;)
    {
        if(r_2 < _S187)
        {
        }
        else
        {
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(0U == r_2)
        {
            m_2 = lo_2[0U];
            sum_3 = hi_2[0U];
        }
        else
        {
            m_2 = 0.0;
            sum_3 = 0.0;
        }
        float b_9;
        if(1U == r_2)
        {
            w_5 = lo_2[1U];
            b_9 = hi_2[1U];
        }
        else
        {
            w_5 = m_2;
            b_9 = sum_3;
        }
        float a_24;
        float b_10;
        if(2U == r_2)
        {
            a_24 = lo_2[2U];
            b_10 = hi_2[2U];
        }
        else
        {
            a_24 = w_5;
            b_10 = b_9;
        }
        float a_25;
        float b_11;
        if(3U == r_2)
        {
            a_25 = lo_2[3U];
            b_11 = hi_2[3U];
        }
        else
        {
            a_25 = a_24;
            b_11 = b_10;
        }
        float a_26;
        float b_12;
        if(4U == r_2)
        {
            a_26 = lo_2[4U];
            b_12 = hi_2[4U];
        }
        else
        {
            a_26 = a_25;
            b_12 = b_11;
        }
        float a_27;
        float b_13;
        if(5U == r_2)
        {
            a_27 = lo_2[5U];
            b_13 = hi_2[5U];
        }
        else
        {
            a_27 = a_26;
            b_13 = b_12;
        }
        float a_28;
        float b_14;
        if(6U == r_2)
        {
            a_28 = lo_2[6U];
            b_14 = hi_2[6U];
        }
        else
        {
            a_28 = a_27;
            b_14 = b_13;
        }
        float a_29;
        float b_15;
        if(7U == r_2)
        {
            a_29 = lo_2[7U];
            b_15 = hi_2[7U];
        }
        else
        {
            a_29 = a_28;
            b_15 = b_14;
        }
        uint _S347 = 2U * _S234;
        uint _S348 = _S235 * 128U + _S347;
        (*kernelContext_1->ss_0)[_S348] = a_29;
        (*kernelContext_1->ss_0)[_S348 + 1U] = b_15;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(_S235 != 0U)
        {
            visible_0 = true;
        }
        else
        {
            visible_0 = _S234 >= _S190;
        }
        if(visible_0)
        {
            r_2 = r_2 + 1U;
            continue;
        }
        uint _S349 = 128U + _S347;
        float a_30 = (*kernelContext_1->ss_0)[_S347] + (*kernelContext_1->ss_0)[_S349];
        float b_16 = (*kernelContext_1->ss_0)[_S347 + 1U] + (*kernelContext_1->ss_0)[_S349 + 1U];
        uint _S350 = r_2 / kernelContext_1->p_0->queries_0;
        uint h_6 = _S193 + _S350;
        uint i_4 = r_2 % kernelContext_1->p_0->queries_0;
        uint row_1 = _S188 + h_6 * kernelContext_1->p_0->queries_0 + i_4;
        float a_31;
        float b_17;
        if((kernelContext_1->p_0->splits_1) > 1U)
        {
            uint pr_17 = split_1 * _S189 + row_1;
            uint at_1 = attnAccBase_0(kernelContext_1->p_0->splits_1, _S189) + pr_17 * kernelContext_1->p_0->headDim_0 + _S347;
            if(_S234 == 0U)
            {
                uint _S351 = 2U * pr_17;
                float device* _S352 = kernelContext_1->partials_0+_S351;
                bool _S353 = _S195 == 0U;
                if(_S353)
                {
                    a_31 = dg_negative_infinity_0();
                }
                else
                {
                    a_31 = (*kernelContext_1->rowM_0)[r_2];
                }
                *_S352 = a_31;
                float device* _S354 = kernelContext_1->partials_0+(_S351 + 1U);
                if(_S353)
                {
                    b_17 = 0.0;
                }
                else
                {
                    b_17 = (*kernelContext_1->rowL_0)[r_2];
                }
                *_S354 = b_17;
            }
            float device* _S355 = kernelContext_1->partials_0+at_1;
            if(((*kernelContext_1->rowL_0)[r_2]) == 0.0)
            {
                a_31 = 0.0;
            }
            else
            {
                a_31 = a_30;
            }
            *_S355 = a_31;
            float device* _S356 = kernelContext_1->partials_0+(at_1 + 1U);
            if(((*kernelContext_1->rowL_0)[r_2]) == 0.0)
            {
                b_17 = 0.0;
            }
            else
            {
                b_17 = b_16;
            }
            *_S356 = b_17;
            r_2 = r_2 + 1U;
            continue;
        }
        float l_1 = (*kernelContext_1->rowL_0)[r_2];
        bool _S357 = ((*kernelContext_1->rowL_0)[r_2]) == 0.0;
        if(_S357)
        {
            a_31 = 0.0;
        }
        else
        {
            a_31 = a_30 / l_1;
        }
        if(_S357)
        {
            b_17 = 0.0;
        }
        else
        {
            b_17 = b_16 / l_1;
        }
        *(kernelContext_1->o_0+(row_1 * _S190 + _S234)) = attnPack_0(a_31, b_17);
        r_2 = r_2 + 1U;
    }
    return;
}

[[kernel]] void attn_decode_wave_128_full256(uint3 group_2 [[threadgroup_position_in_grid]], uint3 local_2 [[thread_position_in_threadgroup]], AttnParams_0 constant* p_1 [[buffer(7)]], uint device* table_1 [[buffer(5)]], uint device* lens_2 [[buffer(6)]], uint device* q_1 [[buffer(0)]], uint device* k_1 [[buffer(1)]], uint device* v_1 [[buffer(2)]], float device* partials_1 [[buffer(4)]], uint device* o_1 [[buffer(3)]])
{
    thread KernelContext_0 kernelContext_2;
    (&kernelContext_2)->p_0 = p_1;
    (&kernelContext_2)->table_0 = table_1;
    (&kernelContext_2)->lens_1 = lens_2;
    (&kernelContext_2)->q_0 = q_1;
    (&kernelContext_2)->k_0 = k_1;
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


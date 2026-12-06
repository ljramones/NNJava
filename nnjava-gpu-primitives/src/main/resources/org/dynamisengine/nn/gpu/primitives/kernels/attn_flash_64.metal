#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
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

float logReduced_0(float f_0, int e_0)
{
    float s_0 = f_0 / (2.0 + f_0);
    float z_0 = s_0 * s_0;
    float ef_0 = float(e_0);
    return fma(ef_0, 0.693359375, fma(ef_0, -0.00021219444170129, 2.0 * fma(s_0, z_0 * fma(fma(fma(0.1111111119389534, z_0, 0.1428571492433548), z_0, 0.20000000298023224), z_0, 0.3333333432674408), s_0)));
}

float reproducibleLog_0(float x_2)
{
    bool _S10;
    if(!(x_2 > 0.0))
    {
        _S10 = true;
    }
    else
    {
        _S10 = x_2 == (as_type<float>((2139095040U)));
    }
    float m_0;
    if(_S10)
    {
        if(x_2 == 0.0)
        {
            m_0 = (as_type<float>((4286578688U)));
        }
        else
        {
            if(x_2 == (as_type<float>((2139095040U))))
            {
                m_0 = x_2;
            }
            else
            {
                m_0 = (as_type<float>((2143289344U)));
            }
        }
        return m_0;
    }
    int sub_0;
    if(x_2 < (as_type<float>((8388608U))))
    {
        float _S11 = x_2 * 8.388608e+06;
        sub_0 = int(23);
        m_0 = _S11;
    }
    else
    {
        sub_0 = int(0);
        m_0 = x_2;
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

float attentionLog_0(float x_3)
{
    float _S12;
    if(REPRODUCIBLE_MATH_0 != 0U)
    {
        _S12 = reproducibleLog_0(x_3);
    }
    else
    {
        _S12 = log(x_3);
    }
    return _S12;
}

uint qF32ToF16_0(float f_1)
{
    uint x_4 = (as_type<uint>((f_1)));
    uint sign_0 = (x_4 >> 16U) & 32768U;
    uint e_4 = (x_4 >> 23U) & 255U;
    uint mant_0 = x_4 & 8388607U;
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
    uint lengthGroup_1;
};

struct KernelContext_0
{
    AttnParams_0 constant* p_0;
    uint device* q_0;
    uint device* lens_1;
    uint device* table_0;
    uint device* k_1;
    uint device* v_0;
    float device* partials_0;
    float device* lse_0;
    uint device* o_0;
    array<uint, int(1056)> threadgroup* kvTile_0;
    array<float, int(512)> threadgroup* ss_0;
    array<float, int(512)> threadgroup* ps_0;
};

[[kernel]] void attn_flash_64(uint3 group_0 [[threadgroup_position_in_grid]], uint3 local_0 [[thread_position_in_threadgroup]], AttnParams_0 constant* p_1 [[buffer(8)]], uint device* q_1 [[buffer(0)]], uint device* lens_2 [[buffer(7)]], uint device* table_1 [[buffer(5)]], uint device* k_2 [[buffer(1)]], uint device* v_1 [[buffer(2)]], float device* partials_1 [[buffer(4)]], float device* lse_1 [[buffer(6)]], uint device* o_1 [[buffer(3)]])
{
    uint _S15;
    uint _S16;
    uint _S17;
    uint _S18;
    uint _S19;
    uint _S20;
    uint _S21;
    uint _S22;
    uint _S23;
    uint _S24;
    uint _S25;
    uint _S26;
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->p_0 = p_1;
    (&kernelContext_0)->q_0 = q_1;
    (&kernelContext_0)->lens_1 = lens_2;
    (&kernelContext_0)->table_0 = table_1;
    (&kernelContext_0)->k_1 = k_2;
    (&kernelContext_0)->v_0 = v_1;
    (&kernelContext_0)->partials_0 = partials_1;
    (&kernelContext_0)->lse_0 = lse_1;
    (&kernelContext_0)->o_0 = o_1;
    threadgroup array<uint, int(1056)> kvTile_1;
    (&kernelContext_0)->kvTile_0 = &kvTile_1;
    threadgroup array<float, int(512)> ss_1;
    (&kernelContext_0)->ss_0 = &ss_1;
    threadgroup array<float, int(512)> ps_1;
    (&kernelContext_0)->ps_0 = &ps_1;
    uint t_0 = local_0.x;
    uint lr_0 = t_0 / 8U;
    uint kk_0 = t_0 % 8U;
    uint kvHead_0 = group_0.y;
    uint split_0 = group_0.z;
    uint hpk_0 = p_1->heads_0 / p_1->kvHeads_0;
    uint rowsKv_0 = hpk_0 * (&kernelContext_0)->p_0->queries_0;
    uint r0_0 = group_0.x * 16U;
    uint r_1 = r0_0 + lr_0;
    bool live_0 = r_1 < rowsKv_0;
    uint _S27 = kvHead_0 * hpk_0;
    uint qi_0;
    if(live_0)
    {
        uint _S28 = r_1 / (&kernelContext_0)->p_0->queries_0;
        qi_0 = _S28;
    }
    else
    {
        qi_0 = 0U;
    }
    uint head_0 = _S27 + qi_0;
    if(live_0)
    {
        uint _S29 = r_1 % (&kernelContext_0)->p_0->queries_0;
        qi_0 = _S29;
    }
    else
    {
        qi_0 = 0U;
    }
    bool _S30;
    uint kEnd_0;
    uint _S31 = (&kernelContext_0)->p_0->headDim_0 / 2U;
    uint offset_0 = (&kernelContext_0)->p_0->keys_0 - (&kernelContext_0)->p_0->queries_0;
    thread array<uint, int(32)> query_0;
    uint pr_0 = 0U;
    for(;;)
    {
        if(pr_0 < 32U)
        {
        }
        else
        {
            break;
        }
        if(live_0)
        {
            _S30 = pr_0 < _S31;
        }
        else
        {
            _S30 = false;
        }
        if(_S30)
        {
            kEnd_0 = *((&kernelContext_0)->q_0+((head_0 * (&kernelContext_0)->p_0->queries_0 + qi_0) * _S31 + pr_0));
        }
        else
        {
            kEnd_0 = 0U;
        }
        query_0[pr_0] = kEnd_0;
        pr_0 = pr_0 + 1U;
    }
    uint kStart_0 = split_0 * (&kernelContext_0)->p_0->splitKeys_0;
    uint _S32 = min((&kernelContext_0)->p_0->keys_0, kStart_0 + (&kernelContext_0)->p_0->splitKeys_0);
    uint rLast_0 = min(r0_0 + 16U, rowsKv_0) - 1U;
    uint _S33 = (&kernelContext_0)->p_0->lengthGroup_1;
    uint _S34 = r0_0 / (&kernelContext_0)->p_0->queries_0;
    uint _S35 = _S27 + _S34;
    uint _S36 = rLast_0 / (&kernelContext_0)->p_0->queries_0;
    uint kEnd_1 = attnKeyEnd_0((&kernelContext_0)->lens_1, _S33, _S35, _S27 + _S36, _S32);
    if(((&kernelContext_0)->p_0->causal_0) != 0U)
    {
        uint _S37 = r0_0 / (&kernelContext_0)->p_0->queries_0;
        uint _S38 = rLast_0 / (&kernelContext_0)->p_0->queries_0;
        if(_S37 != _S38)
        {
            kEnd_0 = (&kernelContext_0)->p_0->queries_0 - 1U;
        }
        else
        {
            uint _S39 = rLast_0 % (&kernelContext_0)->p_0->queries_0;
            kEnd_0 = _S39;
        }
        kEnd_0 = min(kEnd_1, kEnd_0 + offset_0 + 1U);
    }
    else
    {
        kEnd_0 = kEnd_1;
    }
    uint limit_0;
    if(((&kernelContext_0)->p_0->causal_0) != 0U)
    {
        limit_0 = qi_0 + offset_0 + 1U;
    }
    else
    {
        limit_0 = (&kernelContext_0)->p_0->keys_0;
    }
    if(((&kernelContext_0)->p_0->lengthGroup_1) != 0U)
    {
        uint _S40 = head_0 / (&kernelContext_0)->p_0->lengthGroup_1;
        limit_0 = min(limit_0, *((&kernelContext_0)->lens_1+_S40));
    }
    float _S41 = dg_negative_infinity_0();
    thread array<float, int(4)> accLo_0;
    thread array<float, int(4)> accHi_0;
    float hi_1;
    float s_1;
    accLo_0[0U] = 0.0;
    accHi_0[0U] = 0.0;
    accLo_0[1U] = 0.0;
    accHi_0[1U] = 0.0;
    accLo_0[2U] = 0.0;
    accHi_0[2U] = 0.0;
    accLo_0[3U] = 0.0;
    accHi_0[3U] = 0.0;
    uint b_2 = kStart_0;
    float m_2 = _S41;
    float l_0 = 0.0;
    for(;;)
    {
        if(b_2 < kEnd_0)
        {
        }
        else
        {
            break;
        }
        bool ok_0;
        uint at_0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint e_5 = t_0;
        for(;;)
        {
            if(e_5 < 1024U)
            {
            }
            else
            {
                break;
            }
            uint j_0 = e_5 / 32U;
            uint pr_1 = e_5 % 32U;
            uint key_0 = b_2 + j_0;
            if(key_0 < kEnd_0)
            {
                ok_0 = pr_1 < _S31;
            }
            else
            {
                ok_0 = false;
            }
            if(ok_0)
            {
                if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                {
                    pr_0 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + key_0) * _S31 + pr_1;
                }
                else
                {
                    uint _S42 = key_0 / (&kernelContext_0)->p_0->pageSize_0;
                    uint _S43 = (*((&kernelContext_0)->table_0+_S42) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                    uint _S44 = key_0 % (&kernelContext_0)->p_0->pageSize_0;
                    pr_0 = (_S43 + _S44) * _S31 + pr_1;
                }
                at_0 = pr_0;
            }
            else
            {
                at_0 = 0U;
            }
            if(ok_0)
            {
                pr_0 = *((&kernelContext_0)->k_1+at_0);
            }
            else
            {
                pr_0 = 0U;
            }
            (*(&kernelContext_0)->kvTile_0)[j_0 * 33U + pr_1] = pr_0;
            e_5 = e_5 + 128U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(;;)
        {
            for(;;)
            {
                for(;;)
                {
                    uint key_1 = b_2 + kk_0;
                    uint p0_0 = 0U;
                    s_1 = 0.0;
                    for(;;)
                    {
                        if(p0_0 < 32U)
                        {
                        }
                        else
                        {
                            break;
                        }
                        uint _S45 = kk_0 * 33U;
                        uint pr_2 = p0_0 + 1U;
                        uint pr_3 = p0_0 + 2U;
                        uint pr_4 = p0_0 + 3U;
                        uint pr_5 = p0_0 + 4U;
                        uint pr_6 = p0_0 + 5U;
                        uint pr_7 = p0_0 + 6U;
                        uint pr_8 = p0_0 + 7U;
                        float s_2 = fma(attnHi_0(query_0[pr_8]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_8]), fma(attnLo_0(query_0[pr_8]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_8]), fma(attnHi_0(query_0[pr_7]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_7]), fma(attnLo_0(query_0[pr_7]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_7]), fma(attnHi_0(query_0[pr_6]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_6]), fma(attnLo_0(query_0[pr_6]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_6]), fma(attnHi_0(query_0[pr_5]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_5]), fma(attnLo_0(query_0[pr_5]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_5]), fma(attnHi_0(query_0[pr_4]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_4]), fma(attnLo_0(query_0[pr_4]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_4]), fma(attnHi_0(query_0[pr_3]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_3]), fma(attnLo_0(query_0[pr_3]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_3]), fma(attnHi_0(query_0[pr_2]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_2]), fma(attnLo_0(query_0[pr_2]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S45 + pr_2]), fma(attnHi_0(query_0[p0_0]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S45 + p0_0]), fma(attnLo_0(query_0[p0_0]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S45 + p0_0]), s_1))))))))))))))));
                        p0_0 = p0_0 + 8U;
                        s_1 = s_2;
                    }
                    if(live_0)
                    {
                        _S30 = key_1 < kEnd_0;
                    }
                    else
                    {
                        _S30 = false;
                    }
                    bool visible_0;
                    if(_S30)
                    {
                        visible_0 = key_1 < limit_0;
                    }
                    else
                    {
                        visible_0 = false;
                    }
                    uint _S46 = lr_0 * 32U;
                    _S15 = _S46;
                    uint _S47 = _S46 + kk_0;
                    _S23 = _S47;
                    _S16 = _S47;
                    if(visible_0)
                    {
                        hi_1 = s_1 * (&kernelContext_0)->p_0->scale_0;
                    }
                    else
                    {
                        hi_1 = _S41;
                    }
                    (*(&kernelContext_0)->ss_0)[_S47] = hi_1;
                    break;
                }
                break;
            }
            for(;;)
            {
                for(;;)
                {
                    uint j_1 = kk_0 + 8U;
                    _S17 = j_1;
                    uint key_2 = b_2 + j_1;
                    uint p0_1 = 0U;
                    float s_3 = 0.0;
                    for(;;)
                    {
                        if(p0_1 < 32U)
                        {
                        }
                        else
                        {
                            break;
                        }
                        uint _S48 = j_1 * 33U;
                        uint pr_9 = p0_1 + 1U;
                        uint pr_10 = p0_1 + 2U;
                        uint pr_11 = p0_1 + 3U;
                        uint pr_12 = p0_1 + 4U;
                        uint pr_13 = p0_1 + 5U;
                        uint pr_14 = p0_1 + 6U;
                        uint pr_15 = p0_1 + 7U;
                        float s_4 = fma(attnHi_0(query_0[pr_15]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_15]), fma(attnLo_0(query_0[pr_15]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_15]), fma(attnHi_0(query_0[pr_14]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_14]), fma(attnLo_0(query_0[pr_14]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_14]), fma(attnHi_0(query_0[pr_13]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_13]), fma(attnLo_0(query_0[pr_13]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_13]), fma(attnHi_0(query_0[pr_12]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_12]), fma(attnLo_0(query_0[pr_12]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_12]), fma(attnHi_0(query_0[pr_11]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_11]), fma(attnLo_0(query_0[pr_11]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_11]), fma(attnHi_0(query_0[pr_10]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_10]), fma(attnLo_0(query_0[pr_10]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_10]), fma(attnHi_0(query_0[pr_9]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_9]), fma(attnLo_0(query_0[pr_9]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S48 + pr_9]), fma(attnHi_0(query_0[p0_1]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S48 + p0_1]), fma(attnLo_0(query_0[p0_1]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S48 + p0_1]), s_3))))))))))))))));
                        p0_1 = p0_1 + 8U;
                        s_3 = s_4;
                    }
                    bool _S49;
                    if(live_0)
                    {
                        _S49 = key_2 < kEnd_0;
                    }
                    else
                    {
                        _S49 = false;
                    }
                    bool visible_1;
                    if(_S49)
                    {
                        visible_1 = key_2 < limit_0;
                    }
                    else
                    {
                        visible_1 = false;
                    }
                    uint _S50 = _S15 + j_1;
                    _S24 = _S50;
                    _S18 = _S50;
                    float _S51;
                    if(visible_1)
                    {
                        _S51 = s_3 * (&kernelContext_0)->p_0->scale_0;
                    }
                    else
                    {
                        _S51 = _S41;
                    }
                    (*(&kernelContext_0)->ss_0)[_S50] = _S51;
                    break;
                }
                break;
            }
            for(;;)
            {
                for(;;)
                {
                    uint j_2 = kk_0 + 16U;
                    _S19 = j_2;
                    uint key_3 = b_2 + j_2;
                    uint p0_2 = 0U;
                    float s_5 = 0.0;
                    for(;;)
                    {
                        if(p0_2 < 32U)
                        {
                        }
                        else
                        {
                            break;
                        }
                        uint _S52 = j_2 * 33U;
                        uint pr_16 = p0_2 + 1U;
                        uint pr_17 = p0_2 + 2U;
                        uint pr_18 = p0_2 + 3U;
                        uint pr_19 = p0_2 + 4U;
                        uint pr_20 = p0_2 + 5U;
                        uint pr_21 = p0_2 + 6U;
                        uint pr_22 = p0_2 + 7U;
                        float s_6 = fma(attnHi_0(query_0[pr_22]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_22]), fma(attnLo_0(query_0[pr_22]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_22]), fma(attnHi_0(query_0[pr_21]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_21]), fma(attnLo_0(query_0[pr_21]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_21]), fma(attnHi_0(query_0[pr_20]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_20]), fma(attnLo_0(query_0[pr_20]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_20]), fma(attnHi_0(query_0[pr_19]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_19]), fma(attnLo_0(query_0[pr_19]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_19]), fma(attnHi_0(query_0[pr_18]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_18]), fma(attnLo_0(query_0[pr_18]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_18]), fma(attnHi_0(query_0[pr_17]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_17]), fma(attnLo_0(query_0[pr_17]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_17]), fma(attnHi_0(query_0[pr_16]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_16]), fma(attnLo_0(query_0[pr_16]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S52 + pr_16]), fma(attnHi_0(query_0[p0_2]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S52 + p0_2]), fma(attnLo_0(query_0[p0_2]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S52 + p0_2]), s_5))))))))))))))));
                        p0_2 = p0_2 + 8U;
                        s_5 = s_6;
                    }
                    bool _S53;
                    if(live_0)
                    {
                        _S53 = key_3 < kEnd_0;
                    }
                    else
                    {
                        _S53 = false;
                    }
                    bool visible_2;
                    if(_S53)
                    {
                        visible_2 = key_3 < limit_0;
                    }
                    else
                    {
                        visible_2 = false;
                    }
                    uint _S54 = _S15 + j_2;
                    _S25 = _S54;
                    _S20 = _S54;
                    float _S55;
                    if(visible_2)
                    {
                        _S55 = s_5 * (&kernelContext_0)->p_0->scale_0;
                    }
                    else
                    {
                        _S55 = _S41;
                    }
                    (*(&kernelContext_0)->ss_0)[_S54] = _S55;
                    break;
                }
                break;
            }
            for(;;)
            {
                for(;;)
                {
                    uint j_3 = kk_0 + 24U;
                    _S21 = j_3;
                    uint key_4 = b_2 + j_3;
                    uint p0_3 = 0U;
                    float s_7 = 0.0;
                    for(;;)
                    {
                        if(p0_3 < 32U)
                        {
                        }
                        else
                        {
                            break;
                        }
                        uint _S56 = j_3 * 33U;
                        uint pr_23 = p0_3 + 1U;
                        uint pr_24 = p0_3 + 2U;
                        uint pr_25 = p0_3 + 3U;
                        uint pr_26 = p0_3 + 4U;
                        uint pr_27 = p0_3 + 5U;
                        uint pr_28 = p0_3 + 6U;
                        uint pr_29 = p0_3 + 7U;
                        float s_8 = fma(attnHi_0(query_0[pr_29]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_29]), fma(attnLo_0(query_0[pr_29]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_29]), fma(attnHi_0(query_0[pr_28]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_28]), fma(attnLo_0(query_0[pr_28]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_28]), fma(attnHi_0(query_0[pr_27]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_27]), fma(attnLo_0(query_0[pr_27]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_27]), fma(attnHi_0(query_0[pr_26]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_26]), fma(attnLo_0(query_0[pr_26]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_26]), fma(attnHi_0(query_0[pr_25]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_25]), fma(attnLo_0(query_0[pr_25]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_25]), fma(attnHi_0(query_0[pr_24]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_24]), fma(attnLo_0(query_0[pr_24]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_24]), fma(attnHi_0(query_0[pr_23]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_23]), fma(attnLo_0(query_0[pr_23]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S56 + pr_23]), fma(attnHi_0(query_0[p0_3]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S56 + p0_3]), fma(attnLo_0(query_0[p0_3]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S56 + p0_3]), s_7))))))))))))))));
                        p0_3 = p0_3 + 8U;
                        s_7 = s_8;
                    }
                    bool _S57;
                    if(live_0)
                    {
                        _S57 = key_4 < kEnd_0;
                    }
                    else
                    {
                        _S57 = false;
                    }
                    bool visible_3;
                    if(_S57)
                    {
                        visible_3 = key_4 < limit_0;
                    }
                    else
                    {
                        visible_3 = false;
                    }
                    uint _S58 = _S15 + j_3;
                    _S26 = _S58;
                    _S22 = _S58;
                    float _S59;
                    if(visible_3)
                    {
                        _S59 = s_7 * (&kernelContext_0)->p_0->scale_0;
                    }
                    else
                    {
                        _S59 = _S41;
                    }
                    (*(&kernelContext_0)->ss_0)[_S58] = _S59;
                    break;
                }
                break;
            }
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint e_6 = t_0;
        for(;;)
        {
            if(e_6 < 1024U)
            {
            }
            else
            {
                break;
            }
            uint j_4 = e_6 / 32U;
            uint pr_30 = e_6 % 32U;
            uint key_5 = b_2 + j_4;
            if(key_5 < kEnd_0)
            {
                ok_0 = pr_30 < _S31;
            }
            else
            {
                ok_0 = false;
            }
            if(ok_0)
            {
                if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                {
                    pr_0 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + key_5) * _S31 + pr_30;
                }
                else
                {
                    uint _S60 = key_5 / (&kernelContext_0)->p_0->pageSize_0;
                    uint _S61 = (*((&kernelContext_0)->table_0+_S60) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                    uint _S62 = key_5 % (&kernelContext_0)->p_0->pageSize_0;
                    pr_0 = (_S61 + _S62) * _S31 + pr_30;
                }
                at_0 = pr_0;
            }
            else
            {
                at_0 = 0U;
            }
            if(ok_0)
            {
                pr_0 = *((&kernelContext_0)->v_0+at_0);
            }
            else
            {
                pr_0 = 0U;
            }
            (*(&kernelContext_0)->kvTile_0)[j_4 * 33U + pr_30] = pr_0;
            e_6 = e_6 + 128U;
        }
        uint _S63 = _S15 + 1U;
        uint _S64 = _S15 + 2U;
        uint _S65 = _S15 + 3U;
        uint _S66 = _S15 + 4U;
        uint _S67 = _S15 + 5U;
        uint _S68 = _S15 + 6U;
        uint _S69 = _S15 + 7U;
        uint _S70 = _S15 + 8U;
        uint _S71 = _S15 + 9U;
        uint _S72 = _S15 + 10U;
        uint _S73 = _S15 + 11U;
        uint _S74 = _S15 + 12U;
        uint _S75 = _S15 + 13U;
        uint _S76 = _S15 + 14U;
        uint _S77 = _S15 + 15U;
        uint _S78 = _S15 + 16U;
        uint _S79 = _S15 + 17U;
        uint _S80 = _S15 + 18U;
        uint _S81 = _S15 + 19U;
        uint _S82 = _S15 + 20U;
        uint _S83 = _S15 + 21U;
        uint _S84 = _S15 + 22U;
        uint _S85 = _S15 + 23U;
        uint _S86 = _S15 + 24U;
        uint _S87 = _S15 + 25U;
        uint _S88 = _S15 + 26U;
        uint _S89 = _S15 + 27U;
        uint _S90 = _S15 + 28U;
        uint _S91 = _S15 + 29U;
        uint _S92 = _S15 + 30U;
        uint _S93 = _S15 + 31U;
        float _S94 = max(m_2, max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(_S41, (*(&kernelContext_0)->ss_0)[_S15]), (*(&kernelContext_0)->ss_0)[_S63]), (*(&kernelContext_0)->ss_0)[_S64]), (*(&kernelContext_0)->ss_0)[_S65]), (*(&kernelContext_0)->ss_0)[_S66]), (*(&kernelContext_0)->ss_0)[_S67]), (*(&kernelContext_0)->ss_0)[_S68]), (*(&kernelContext_0)->ss_0)[_S69]), (*(&kernelContext_0)->ss_0)[_S70]), (*(&kernelContext_0)->ss_0)[_S71]), (*(&kernelContext_0)->ss_0)[_S72]), (*(&kernelContext_0)->ss_0)[_S73]), (*(&kernelContext_0)->ss_0)[_S74]), (*(&kernelContext_0)->ss_0)[_S75]), (*(&kernelContext_0)->ss_0)[_S76]), (*(&kernelContext_0)->ss_0)[_S77]), (*(&kernelContext_0)->ss_0)[_S78]), (*(&kernelContext_0)->ss_0)[_S79]), (*(&kernelContext_0)->ss_0)[_S80]), (*(&kernelContext_0)->ss_0)[_S81]), (*(&kernelContext_0)->ss_0)[_S82]), (*(&kernelContext_0)->ss_0)[_S83]), (*(&kernelContext_0)->ss_0)[_S84]), (*(&kernelContext_0)->ss_0)[_S85]), (*(&kernelContext_0)->ss_0)[_S86]), (*(&kernelContext_0)->ss_0)[_S87]), (*(&kernelContext_0)->ss_0)[_S88]), (*(&kernelContext_0)->ss_0)[_S89]), (*(&kernelContext_0)->ss_0)[_S90]), (*(&kernelContext_0)->ss_0)[_S91]), (*(&kernelContext_0)->ss_0)[_S92]), (*(&kernelContext_0)->ss_0)[_S93]));
        float alpha_0;
        if(m_2 == _S41)
        {
            alpha_0 = 0.0;
        }
        else
        {
            alpha_0 = attentionExp_0(m_2 - _S94);
        }
        float s_9 = (*(&kernelContext_0)->ss_0)[_S23];
        float _S95;
        if(((*(&kernelContext_0)->ss_0)[_S23]) == _S41)
        {
            _S95 = 0.0;
        }
        else
        {
            _S95 = attentionExp_0(s_9 - _S94);
        }
        (*(&kernelContext_0)->ps_0)[_S16] = _S95;
        float s_10 = (*(&kernelContext_0)->ss_0)[_S24];
        float _S96;
        if(((*(&kernelContext_0)->ss_0)[_S24]) == _S41)
        {
            _S96 = 0.0;
        }
        else
        {
            _S96 = attentionExp_0(s_10 - _S94);
        }
        (*(&kernelContext_0)->ps_0)[_S18] = _S96;
        float s_11 = (*(&kernelContext_0)->ss_0)[_S25];
        float _S97;
        if(((*(&kernelContext_0)->ss_0)[_S25]) == _S41)
        {
            _S97 = 0.0;
        }
        else
        {
            _S97 = attentionExp_0(s_11 - _S94);
        }
        (*(&kernelContext_0)->ps_0)[_S20] = _S97;
        float s_12 = (*(&kernelContext_0)->ss_0)[_S26];
        float _S98;
        if(((*(&kernelContext_0)->ss_0)[_S26]) == _S41)
        {
            _S98 = 0.0;
        }
        else
        {
            _S98 = attentionExp_0(s_12 - _S94);
        }
        (*(&kernelContext_0)->ps_0)[_S22] = _S98;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float _S99 = l_0 * alpha_0;
        float _S100 = accLo_0[0U] * alpha_0;
        accLo_0[0U] = _S100;
        float _S101 = accHi_0[0U] * alpha_0;
        accHi_0[0U] = _S101;
        float _S102 = accLo_0[1U] * alpha_0;
        accLo_0[1U] = _S102;
        float _S103 = accHi_0[1U] * alpha_0;
        accHi_0[1U] = _S103;
        float _S104 = accLo_0[2U] * alpha_0;
        accLo_0[2U] = _S104;
        float _S105 = accHi_0[2U] * alpha_0;
        accHi_0[2U] = _S105;
        float _S106 = accLo_0[3U] * alpha_0;
        accLo_0[3U] = _S106;
        float _S107 = accHi_0[3U] * alpha_0;
        accHi_0[3U] = _S107;
        float pj_0 = (*(&kernelContext_0)->ps_0)[_S15];
        float _S108 = _S99 + (*(&kernelContext_0)->ps_0)[_S15];
        uint vw_0 = (*(&kernelContext_0)->kvTile_0)[kk_0];
        float _S109 = fma((*(&kernelContext_0)->ps_0)[_S15], attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0]), _S100);
        accLo_0[0U] = _S109;
        float _S110 = fma(pj_0, attnHi_0(vw_0), _S101);
        accHi_0[0U] = _S110;
        uint vw_1 = (*(&kernelContext_0)->kvTile_0)[_S17];
        float _S111 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S17]), _S102);
        accLo_0[1U] = _S111;
        float _S112 = fma(pj_0, attnHi_0(vw_1), _S103);
        accHi_0[1U] = _S112;
        uint vw_2 = (*(&kernelContext_0)->kvTile_0)[_S19];
        float _S113 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S19]), _S104);
        accLo_0[2U] = _S113;
        float _S114 = fma(pj_0, attnHi_0(vw_2), _S105);
        accHi_0[2U] = _S114;
        uint vw_3 = (*(&kernelContext_0)->kvTile_0)[_S21];
        float _S115 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S21]), _S106);
        accLo_0[3U] = _S115;
        float _S116 = fma(pj_0, attnHi_0(vw_3), _S107);
        accHi_0[3U] = _S116;
        float pj_1 = (*(&kernelContext_0)->ps_0)[_S63];
        float _S117 = _S108 + (*(&kernelContext_0)->ps_0)[_S63];
        uint _S118 = 33U + kk_0;
        uint vw_4 = (*(&kernelContext_0)->kvTile_0)[_S118];
        float _S119 = fma((*(&kernelContext_0)->ps_0)[_S63], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S118]), _S109);
        accLo_0[0U] = _S119;
        float _S120 = fma(pj_1, attnHi_0(vw_4), _S110);
        accHi_0[0U] = _S120;
        uint vw_5 = (*(&kernelContext_0)->kvTile_0)[_S118 + 8U];
        float _S121 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S118 + 8U]), _S111);
        accLo_0[1U] = _S121;
        float _S122 = fma(pj_1, attnHi_0(vw_5), _S112);
        accHi_0[1U] = _S122;
        uint vw_6 = (*(&kernelContext_0)->kvTile_0)[_S118 + 16U];
        float _S123 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S118 + 16U]), _S113);
        accLo_0[2U] = _S123;
        float _S124 = fma(pj_1, attnHi_0(vw_6), _S114);
        accHi_0[2U] = _S124;
        uint vw_7 = (*(&kernelContext_0)->kvTile_0)[_S118 + 24U];
        float _S125 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S118 + 24U]), _S115);
        accLo_0[3U] = _S125;
        float _S126 = fma(pj_1, attnHi_0(vw_7), _S116);
        accHi_0[3U] = _S126;
        float pj_2 = (*(&kernelContext_0)->ps_0)[_S64];
        float _S127 = _S117 + (*(&kernelContext_0)->ps_0)[_S64];
        uint _S128 = 66U + kk_0;
        uint vw_8 = (*(&kernelContext_0)->kvTile_0)[_S128];
        float _S129 = fma((*(&kernelContext_0)->ps_0)[_S64], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S128]), _S119);
        accLo_0[0U] = _S129;
        float _S130 = fma(pj_2, attnHi_0(vw_8), _S120);
        accHi_0[0U] = _S130;
        uint vw_9 = (*(&kernelContext_0)->kvTile_0)[_S128 + 8U];
        float _S131 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S128 + 8U]), _S121);
        accLo_0[1U] = _S131;
        float _S132 = fma(pj_2, attnHi_0(vw_9), _S122);
        accHi_0[1U] = _S132;
        uint vw_10 = (*(&kernelContext_0)->kvTile_0)[_S128 + 16U];
        float _S133 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S128 + 16U]), _S123);
        accLo_0[2U] = _S133;
        float _S134 = fma(pj_2, attnHi_0(vw_10), _S124);
        accHi_0[2U] = _S134;
        uint vw_11 = (*(&kernelContext_0)->kvTile_0)[_S128 + 24U];
        float _S135 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S128 + 24U]), _S125);
        accLo_0[3U] = _S135;
        float _S136 = fma(pj_2, attnHi_0(vw_11), _S126);
        accHi_0[3U] = _S136;
        float pj_3 = (*(&kernelContext_0)->ps_0)[_S65];
        float _S137 = _S127 + (*(&kernelContext_0)->ps_0)[_S65];
        uint _S138 = 99U + kk_0;
        uint vw_12 = (*(&kernelContext_0)->kvTile_0)[_S138];
        float _S139 = fma((*(&kernelContext_0)->ps_0)[_S65], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S138]), _S129);
        accLo_0[0U] = _S139;
        float _S140 = fma(pj_3, attnHi_0(vw_12), _S130);
        accHi_0[0U] = _S140;
        uint vw_13 = (*(&kernelContext_0)->kvTile_0)[_S138 + 8U];
        float _S141 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S138 + 8U]), _S131);
        accLo_0[1U] = _S141;
        float _S142 = fma(pj_3, attnHi_0(vw_13), _S132);
        accHi_0[1U] = _S142;
        uint vw_14 = (*(&kernelContext_0)->kvTile_0)[_S138 + 16U];
        float _S143 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S138 + 16U]), _S133);
        accLo_0[2U] = _S143;
        float _S144 = fma(pj_3, attnHi_0(vw_14), _S134);
        accHi_0[2U] = _S144;
        uint vw_15 = (*(&kernelContext_0)->kvTile_0)[_S138 + 24U];
        float _S145 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S138 + 24U]), _S135);
        accLo_0[3U] = _S145;
        float _S146 = fma(pj_3, attnHi_0(vw_15), _S136);
        accHi_0[3U] = _S146;
        float pj_4 = (*(&kernelContext_0)->ps_0)[_S66];
        float _S147 = _S137 + (*(&kernelContext_0)->ps_0)[_S66];
        uint _S148 = 132U + kk_0;
        uint vw_16 = (*(&kernelContext_0)->kvTile_0)[_S148];
        float _S149 = fma((*(&kernelContext_0)->ps_0)[_S66], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S148]), _S139);
        accLo_0[0U] = _S149;
        float _S150 = fma(pj_4, attnHi_0(vw_16), _S140);
        accHi_0[0U] = _S150;
        uint vw_17 = (*(&kernelContext_0)->kvTile_0)[_S148 + 8U];
        float _S151 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S148 + 8U]), _S141);
        accLo_0[1U] = _S151;
        float _S152 = fma(pj_4, attnHi_0(vw_17), _S142);
        accHi_0[1U] = _S152;
        uint vw_18 = (*(&kernelContext_0)->kvTile_0)[_S148 + 16U];
        float _S153 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S148 + 16U]), _S143);
        accLo_0[2U] = _S153;
        float _S154 = fma(pj_4, attnHi_0(vw_18), _S144);
        accHi_0[2U] = _S154;
        uint vw_19 = (*(&kernelContext_0)->kvTile_0)[_S148 + 24U];
        float _S155 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S148 + 24U]), _S145);
        accLo_0[3U] = _S155;
        float _S156 = fma(pj_4, attnHi_0(vw_19), _S146);
        accHi_0[3U] = _S156;
        float pj_5 = (*(&kernelContext_0)->ps_0)[_S67];
        float _S157 = _S147 + (*(&kernelContext_0)->ps_0)[_S67];
        uint _S158 = 165U + kk_0;
        uint vw_20 = (*(&kernelContext_0)->kvTile_0)[_S158];
        float _S159 = fma((*(&kernelContext_0)->ps_0)[_S67], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S158]), _S149);
        accLo_0[0U] = _S159;
        float _S160 = fma(pj_5, attnHi_0(vw_20), _S150);
        accHi_0[0U] = _S160;
        uint vw_21 = (*(&kernelContext_0)->kvTile_0)[_S158 + 8U];
        float _S161 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S158 + 8U]), _S151);
        accLo_0[1U] = _S161;
        float _S162 = fma(pj_5, attnHi_0(vw_21), _S152);
        accHi_0[1U] = _S162;
        uint vw_22 = (*(&kernelContext_0)->kvTile_0)[_S158 + 16U];
        float _S163 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S158 + 16U]), _S153);
        accLo_0[2U] = _S163;
        float _S164 = fma(pj_5, attnHi_0(vw_22), _S154);
        accHi_0[2U] = _S164;
        uint vw_23 = (*(&kernelContext_0)->kvTile_0)[_S158 + 24U];
        float _S165 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S158 + 24U]), _S155);
        accLo_0[3U] = _S165;
        float _S166 = fma(pj_5, attnHi_0(vw_23), _S156);
        accHi_0[3U] = _S166;
        float pj_6 = (*(&kernelContext_0)->ps_0)[_S68];
        float _S167 = _S157 + (*(&kernelContext_0)->ps_0)[_S68];
        uint _S168 = 198U + kk_0;
        uint vw_24 = (*(&kernelContext_0)->kvTile_0)[_S168];
        float _S169 = fma((*(&kernelContext_0)->ps_0)[_S68], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168]), _S159);
        accLo_0[0U] = _S169;
        float _S170 = fma(pj_6, attnHi_0(vw_24), _S160);
        accHi_0[0U] = _S170;
        uint vw_25 = (*(&kernelContext_0)->kvTile_0)[_S168 + 8U];
        float _S171 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 8U]), _S161);
        accLo_0[1U] = _S171;
        float _S172 = fma(pj_6, attnHi_0(vw_25), _S162);
        accHi_0[1U] = _S172;
        uint vw_26 = (*(&kernelContext_0)->kvTile_0)[_S168 + 16U];
        float _S173 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 16U]), _S163);
        accLo_0[2U] = _S173;
        float _S174 = fma(pj_6, attnHi_0(vw_26), _S164);
        accHi_0[2U] = _S174;
        uint vw_27 = (*(&kernelContext_0)->kvTile_0)[_S168 + 24U];
        float _S175 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 24U]), _S165);
        accLo_0[3U] = _S175;
        float _S176 = fma(pj_6, attnHi_0(vw_27), _S166);
        accHi_0[3U] = _S176;
        float pj_7 = (*(&kernelContext_0)->ps_0)[_S69];
        float _S177 = _S167 + (*(&kernelContext_0)->ps_0)[_S69];
        uint _S178 = 231U + kk_0;
        uint vw_28 = (*(&kernelContext_0)->kvTile_0)[_S178];
        float _S179 = fma((*(&kernelContext_0)->ps_0)[_S69], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S178]), _S169);
        accLo_0[0U] = _S179;
        float _S180 = fma(pj_7, attnHi_0(vw_28), _S170);
        accHi_0[0U] = _S180;
        uint vw_29 = (*(&kernelContext_0)->kvTile_0)[_S178 + 8U];
        float _S181 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S178 + 8U]), _S171);
        accLo_0[1U] = _S181;
        float _S182 = fma(pj_7, attnHi_0(vw_29), _S172);
        accHi_0[1U] = _S182;
        uint vw_30 = (*(&kernelContext_0)->kvTile_0)[_S178 + 16U];
        float _S183 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S178 + 16U]), _S173);
        accLo_0[2U] = _S183;
        float _S184 = fma(pj_7, attnHi_0(vw_30), _S174);
        accHi_0[2U] = _S184;
        uint vw_31 = (*(&kernelContext_0)->kvTile_0)[_S178 + 24U];
        float _S185 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S178 + 24U]), _S175);
        accLo_0[3U] = _S185;
        float _S186 = fma(pj_7, attnHi_0(vw_31), _S176);
        accHi_0[3U] = _S186;
        float pj_8 = (*(&kernelContext_0)->ps_0)[_S70];
        float _S187 = _S177 + (*(&kernelContext_0)->ps_0)[_S70];
        uint _S188 = 264U + kk_0;
        uint vw_32 = (*(&kernelContext_0)->kvTile_0)[_S188];
        float _S189 = fma((*(&kernelContext_0)->ps_0)[_S70], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S188]), _S179);
        accLo_0[0U] = _S189;
        float _S190 = fma(pj_8, attnHi_0(vw_32), _S180);
        accHi_0[0U] = _S190;
        uint vw_33 = (*(&kernelContext_0)->kvTile_0)[_S188 + 8U];
        float _S191 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S188 + 8U]), _S181);
        accLo_0[1U] = _S191;
        float _S192 = fma(pj_8, attnHi_0(vw_33), _S182);
        accHi_0[1U] = _S192;
        uint vw_34 = (*(&kernelContext_0)->kvTile_0)[_S188 + 16U];
        float _S193 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S188 + 16U]), _S183);
        accLo_0[2U] = _S193;
        float _S194 = fma(pj_8, attnHi_0(vw_34), _S184);
        accHi_0[2U] = _S194;
        uint vw_35 = (*(&kernelContext_0)->kvTile_0)[_S188 + 24U];
        float _S195 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S188 + 24U]), _S185);
        accLo_0[3U] = _S195;
        float _S196 = fma(pj_8, attnHi_0(vw_35), _S186);
        accHi_0[3U] = _S196;
        float pj_9 = (*(&kernelContext_0)->ps_0)[_S71];
        float _S197 = _S187 + (*(&kernelContext_0)->ps_0)[_S71];
        uint _S198 = 297U + kk_0;
        uint vw_36 = (*(&kernelContext_0)->kvTile_0)[_S198];
        float _S199 = fma((*(&kernelContext_0)->ps_0)[_S71], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S198]), _S189);
        accLo_0[0U] = _S199;
        float _S200 = fma(pj_9, attnHi_0(vw_36), _S190);
        accHi_0[0U] = _S200;
        uint vw_37 = (*(&kernelContext_0)->kvTile_0)[_S198 + 8U];
        float _S201 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S198 + 8U]), _S191);
        accLo_0[1U] = _S201;
        float _S202 = fma(pj_9, attnHi_0(vw_37), _S192);
        accHi_0[1U] = _S202;
        uint vw_38 = (*(&kernelContext_0)->kvTile_0)[_S198 + 16U];
        float _S203 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S198 + 16U]), _S193);
        accLo_0[2U] = _S203;
        float _S204 = fma(pj_9, attnHi_0(vw_38), _S194);
        accHi_0[2U] = _S204;
        uint vw_39 = (*(&kernelContext_0)->kvTile_0)[_S198 + 24U];
        float _S205 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S198 + 24U]), _S195);
        accLo_0[3U] = _S205;
        float _S206 = fma(pj_9, attnHi_0(vw_39), _S196);
        accHi_0[3U] = _S206;
        float pj_10 = (*(&kernelContext_0)->ps_0)[_S72];
        float _S207 = _S197 + (*(&kernelContext_0)->ps_0)[_S72];
        uint _S208 = 330U + kk_0;
        uint vw_40 = (*(&kernelContext_0)->kvTile_0)[_S208];
        float _S209 = fma((*(&kernelContext_0)->ps_0)[_S72], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S208]), _S199);
        accLo_0[0U] = _S209;
        float _S210 = fma(pj_10, attnHi_0(vw_40), _S200);
        accHi_0[0U] = _S210;
        uint vw_41 = (*(&kernelContext_0)->kvTile_0)[_S208 + 8U];
        float _S211 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S208 + 8U]), _S201);
        accLo_0[1U] = _S211;
        float _S212 = fma(pj_10, attnHi_0(vw_41), _S202);
        accHi_0[1U] = _S212;
        uint vw_42 = (*(&kernelContext_0)->kvTile_0)[_S208 + 16U];
        float _S213 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S208 + 16U]), _S203);
        accLo_0[2U] = _S213;
        float _S214 = fma(pj_10, attnHi_0(vw_42), _S204);
        accHi_0[2U] = _S214;
        uint vw_43 = (*(&kernelContext_0)->kvTile_0)[_S208 + 24U];
        float _S215 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S208 + 24U]), _S205);
        accLo_0[3U] = _S215;
        float _S216 = fma(pj_10, attnHi_0(vw_43), _S206);
        accHi_0[3U] = _S216;
        float pj_11 = (*(&kernelContext_0)->ps_0)[_S73];
        float _S217 = _S207 + (*(&kernelContext_0)->ps_0)[_S73];
        uint _S218 = 363U + kk_0;
        uint vw_44 = (*(&kernelContext_0)->kvTile_0)[_S218];
        float _S219 = fma((*(&kernelContext_0)->ps_0)[_S73], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S218]), _S209);
        accLo_0[0U] = _S219;
        float _S220 = fma(pj_11, attnHi_0(vw_44), _S210);
        accHi_0[0U] = _S220;
        uint vw_45 = (*(&kernelContext_0)->kvTile_0)[_S218 + 8U];
        float _S221 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S218 + 8U]), _S211);
        accLo_0[1U] = _S221;
        float _S222 = fma(pj_11, attnHi_0(vw_45), _S212);
        accHi_0[1U] = _S222;
        uint vw_46 = (*(&kernelContext_0)->kvTile_0)[_S218 + 16U];
        float _S223 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S218 + 16U]), _S213);
        accLo_0[2U] = _S223;
        float _S224 = fma(pj_11, attnHi_0(vw_46), _S214);
        accHi_0[2U] = _S224;
        uint vw_47 = (*(&kernelContext_0)->kvTile_0)[_S218 + 24U];
        float _S225 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S218 + 24U]), _S215);
        accLo_0[3U] = _S225;
        float _S226 = fma(pj_11, attnHi_0(vw_47), _S216);
        accHi_0[3U] = _S226;
        float pj_12 = (*(&kernelContext_0)->ps_0)[_S74];
        float _S227 = _S217 + (*(&kernelContext_0)->ps_0)[_S74];
        uint _S228 = 396U + kk_0;
        uint vw_48 = (*(&kernelContext_0)->kvTile_0)[_S228];
        float _S229 = fma((*(&kernelContext_0)->ps_0)[_S74], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S228]), _S219);
        accLo_0[0U] = _S229;
        float _S230 = fma(pj_12, attnHi_0(vw_48), _S220);
        accHi_0[0U] = _S230;
        uint vw_49 = (*(&kernelContext_0)->kvTile_0)[_S228 + 8U];
        float _S231 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S228 + 8U]), _S221);
        accLo_0[1U] = _S231;
        float _S232 = fma(pj_12, attnHi_0(vw_49), _S222);
        accHi_0[1U] = _S232;
        uint vw_50 = (*(&kernelContext_0)->kvTile_0)[_S228 + 16U];
        float _S233 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S228 + 16U]), _S223);
        accLo_0[2U] = _S233;
        float _S234 = fma(pj_12, attnHi_0(vw_50), _S224);
        accHi_0[2U] = _S234;
        uint vw_51 = (*(&kernelContext_0)->kvTile_0)[_S228 + 24U];
        float _S235 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S228 + 24U]), _S225);
        accLo_0[3U] = _S235;
        float _S236 = fma(pj_12, attnHi_0(vw_51), _S226);
        accHi_0[3U] = _S236;
        float pj_13 = (*(&kernelContext_0)->ps_0)[_S75];
        float _S237 = _S227 + (*(&kernelContext_0)->ps_0)[_S75];
        uint _S238 = 429U + kk_0;
        uint vw_52 = (*(&kernelContext_0)->kvTile_0)[_S238];
        float _S239 = fma((*(&kernelContext_0)->ps_0)[_S75], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S238]), _S229);
        accLo_0[0U] = _S239;
        float _S240 = fma(pj_13, attnHi_0(vw_52), _S230);
        accHi_0[0U] = _S240;
        uint vw_53 = (*(&kernelContext_0)->kvTile_0)[_S238 + 8U];
        float _S241 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S238 + 8U]), _S231);
        accLo_0[1U] = _S241;
        float _S242 = fma(pj_13, attnHi_0(vw_53), _S232);
        accHi_0[1U] = _S242;
        uint vw_54 = (*(&kernelContext_0)->kvTile_0)[_S238 + 16U];
        float _S243 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S238 + 16U]), _S233);
        accLo_0[2U] = _S243;
        float _S244 = fma(pj_13, attnHi_0(vw_54), _S234);
        accHi_0[2U] = _S244;
        uint vw_55 = (*(&kernelContext_0)->kvTile_0)[_S238 + 24U];
        float _S245 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S238 + 24U]), _S235);
        accLo_0[3U] = _S245;
        float _S246 = fma(pj_13, attnHi_0(vw_55), _S236);
        accHi_0[3U] = _S246;
        float pj_14 = (*(&kernelContext_0)->ps_0)[_S76];
        float _S247 = _S237 + (*(&kernelContext_0)->ps_0)[_S76];
        uint _S248 = 462U + kk_0;
        uint vw_56 = (*(&kernelContext_0)->kvTile_0)[_S248];
        float _S249 = fma((*(&kernelContext_0)->ps_0)[_S76], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S248]), _S239);
        accLo_0[0U] = _S249;
        float _S250 = fma(pj_14, attnHi_0(vw_56), _S240);
        accHi_0[0U] = _S250;
        uint vw_57 = (*(&kernelContext_0)->kvTile_0)[_S248 + 8U];
        float _S251 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S248 + 8U]), _S241);
        accLo_0[1U] = _S251;
        float _S252 = fma(pj_14, attnHi_0(vw_57), _S242);
        accHi_0[1U] = _S252;
        uint vw_58 = (*(&kernelContext_0)->kvTile_0)[_S248 + 16U];
        float _S253 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S248 + 16U]), _S243);
        accLo_0[2U] = _S253;
        float _S254 = fma(pj_14, attnHi_0(vw_58), _S244);
        accHi_0[2U] = _S254;
        uint vw_59 = (*(&kernelContext_0)->kvTile_0)[_S248 + 24U];
        float _S255 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S248 + 24U]), _S245);
        accLo_0[3U] = _S255;
        float _S256 = fma(pj_14, attnHi_0(vw_59), _S246);
        accHi_0[3U] = _S256;
        float pj_15 = (*(&kernelContext_0)->ps_0)[_S77];
        float _S257 = _S247 + (*(&kernelContext_0)->ps_0)[_S77];
        uint _S258 = 495U + kk_0;
        uint vw_60 = (*(&kernelContext_0)->kvTile_0)[_S258];
        float _S259 = fma((*(&kernelContext_0)->ps_0)[_S77], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S258]), _S249);
        accLo_0[0U] = _S259;
        float _S260 = fma(pj_15, attnHi_0(vw_60), _S250);
        accHi_0[0U] = _S260;
        uint vw_61 = (*(&kernelContext_0)->kvTile_0)[_S258 + 8U];
        float _S261 = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S258 + 8U]), _S251);
        accLo_0[1U] = _S261;
        float _S262 = fma(pj_15, attnHi_0(vw_61), _S252);
        accHi_0[1U] = _S262;
        uint vw_62 = (*(&kernelContext_0)->kvTile_0)[_S258 + 16U];
        float _S263 = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S258 + 16U]), _S253);
        accLo_0[2U] = _S263;
        float _S264 = fma(pj_15, attnHi_0(vw_62), _S254);
        accHi_0[2U] = _S264;
        uint vw_63 = (*(&kernelContext_0)->kvTile_0)[_S258 + 24U];
        float _S265 = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S258 + 24U]), _S255);
        accLo_0[3U] = _S265;
        float _S266 = fma(pj_15, attnHi_0(vw_63), _S256);
        accHi_0[3U] = _S266;
        float pj_16 = (*(&kernelContext_0)->ps_0)[_S78];
        float _S267 = _S257 + (*(&kernelContext_0)->ps_0)[_S78];
        uint _S268 = 528U + kk_0;
        uint vw_64 = (*(&kernelContext_0)->kvTile_0)[_S268];
        float _S269 = fma((*(&kernelContext_0)->ps_0)[_S78], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S268]), _S259);
        accLo_0[0U] = _S269;
        float _S270 = fma(pj_16, attnHi_0(vw_64), _S260);
        accHi_0[0U] = _S270;
        uint vw_65 = (*(&kernelContext_0)->kvTile_0)[_S268 + 8U];
        float _S271 = fma(pj_16, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S268 + 8U]), _S261);
        accLo_0[1U] = _S271;
        float _S272 = fma(pj_16, attnHi_0(vw_65), _S262);
        accHi_0[1U] = _S272;
        uint vw_66 = (*(&kernelContext_0)->kvTile_0)[_S268 + 16U];
        float _S273 = fma(pj_16, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S268 + 16U]), _S263);
        accLo_0[2U] = _S273;
        float _S274 = fma(pj_16, attnHi_0(vw_66), _S264);
        accHi_0[2U] = _S274;
        uint vw_67 = (*(&kernelContext_0)->kvTile_0)[_S268 + 24U];
        float _S275 = fma(pj_16, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S268 + 24U]), _S265);
        accLo_0[3U] = _S275;
        float _S276 = fma(pj_16, attnHi_0(vw_67), _S266);
        accHi_0[3U] = _S276;
        float pj_17 = (*(&kernelContext_0)->ps_0)[_S79];
        float _S277 = _S267 + (*(&kernelContext_0)->ps_0)[_S79];
        uint _S278 = 561U + kk_0;
        uint vw_68 = (*(&kernelContext_0)->kvTile_0)[_S278];
        float _S279 = fma((*(&kernelContext_0)->ps_0)[_S79], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S278]), _S269);
        accLo_0[0U] = _S279;
        float _S280 = fma(pj_17, attnHi_0(vw_68), _S270);
        accHi_0[0U] = _S280;
        uint vw_69 = (*(&kernelContext_0)->kvTile_0)[_S278 + 8U];
        float _S281 = fma(pj_17, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S278 + 8U]), _S271);
        accLo_0[1U] = _S281;
        float _S282 = fma(pj_17, attnHi_0(vw_69), _S272);
        accHi_0[1U] = _S282;
        uint vw_70 = (*(&kernelContext_0)->kvTile_0)[_S278 + 16U];
        float _S283 = fma(pj_17, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S278 + 16U]), _S273);
        accLo_0[2U] = _S283;
        float _S284 = fma(pj_17, attnHi_0(vw_70), _S274);
        accHi_0[2U] = _S284;
        uint vw_71 = (*(&kernelContext_0)->kvTile_0)[_S278 + 24U];
        float _S285 = fma(pj_17, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S278 + 24U]), _S275);
        accLo_0[3U] = _S285;
        float _S286 = fma(pj_17, attnHi_0(vw_71), _S276);
        accHi_0[3U] = _S286;
        float pj_18 = (*(&kernelContext_0)->ps_0)[_S80];
        float _S287 = _S277 + (*(&kernelContext_0)->ps_0)[_S80];
        uint _S288 = 594U + kk_0;
        uint vw_72 = (*(&kernelContext_0)->kvTile_0)[_S288];
        float _S289 = fma((*(&kernelContext_0)->ps_0)[_S80], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S288]), _S279);
        accLo_0[0U] = _S289;
        float _S290 = fma(pj_18, attnHi_0(vw_72), _S280);
        accHi_0[0U] = _S290;
        uint vw_73 = (*(&kernelContext_0)->kvTile_0)[_S288 + 8U];
        float _S291 = fma(pj_18, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S288 + 8U]), _S281);
        accLo_0[1U] = _S291;
        float _S292 = fma(pj_18, attnHi_0(vw_73), _S282);
        accHi_0[1U] = _S292;
        uint vw_74 = (*(&kernelContext_0)->kvTile_0)[_S288 + 16U];
        float _S293 = fma(pj_18, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S288 + 16U]), _S283);
        accLo_0[2U] = _S293;
        float _S294 = fma(pj_18, attnHi_0(vw_74), _S284);
        accHi_0[2U] = _S294;
        uint vw_75 = (*(&kernelContext_0)->kvTile_0)[_S288 + 24U];
        float _S295 = fma(pj_18, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S288 + 24U]), _S285);
        accLo_0[3U] = _S295;
        float _S296 = fma(pj_18, attnHi_0(vw_75), _S286);
        accHi_0[3U] = _S296;
        float pj_19 = (*(&kernelContext_0)->ps_0)[_S81];
        float _S297 = _S287 + (*(&kernelContext_0)->ps_0)[_S81];
        uint _S298 = 627U + kk_0;
        uint vw_76 = (*(&kernelContext_0)->kvTile_0)[_S298];
        float _S299 = fma((*(&kernelContext_0)->ps_0)[_S81], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S298]), _S289);
        accLo_0[0U] = _S299;
        float _S300 = fma(pj_19, attnHi_0(vw_76), _S290);
        accHi_0[0U] = _S300;
        uint vw_77 = (*(&kernelContext_0)->kvTile_0)[_S298 + 8U];
        float _S301 = fma(pj_19, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S298 + 8U]), _S291);
        accLo_0[1U] = _S301;
        float _S302 = fma(pj_19, attnHi_0(vw_77), _S292);
        accHi_0[1U] = _S302;
        uint vw_78 = (*(&kernelContext_0)->kvTile_0)[_S298 + 16U];
        float _S303 = fma(pj_19, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S298 + 16U]), _S293);
        accLo_0[2U] = _S303;
        float _S304 = fma(pj_19, attnHi_0(vw_78), _S294);
        accHi_0[2U] = _S304;
        uint vw_79 = (*(&kernelContext_0)->kvTile_0)[_S298 + 24U];
        float _S305 = fma(pj_19, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S298 + 24U]), _S295);
        accLo_0[3U] = _S305;
        float _S306 = fma(pj_19, attnHi_0(vw_79), _S296);
        accHi_0[3U] = _S306;
        float pj_20 = (*(&kernelContext_0)->ps_0)[_S82];
        float _S307 = _S297 + (*(&kernelContext_0)->ps_0)[_S82];
        uint _S308 = 660U + kk_0;
        uint vw_80 = (*(&kernelContext_0)->kvTile_0)[_S308];
        float _S309 = fma((*(&kernelContext_0)->ps_0)[_S82], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S308]), _S299);
        accLo_0[0U] = _S309;
        float _S310 = fma(pj_20, attnHi_0(vw_80), _S300);
        accHi_0[0U] = _S310;
        uint vw_81 = (*(&kernelContext_0)->kvTile_0)[_S308 + 8U];
        float _S311 = fma(pj_20, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S308 + 8U]), _S301);
        accLo_0[1U] = _S311;
        float _S312 = fma(pj_20, attnHi_0(vw_81), _S302);
        accHi_0[1U] = _S312;
        uint vw_82 = (*(&kernelContext_0)->kvTile_0)[_S308 + 16U];
        float _S313 = fma(pj_20, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S308 + 16U]), _S303);
        accLo_0[2U] = _S313;
        float _S314 = fma(pj_20, attnHi_0(vw_82), _S304);
        accHi_0[2U] = _S314;
        uint vw_83 = (*(&kernelContext_0)->kvTile_0)[_S308 + 24U];
        float _S315 = fma(pj_20, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S308 + 24U]), _S305);
        accLo_0[3U] = _S315;
        float _S316 = fma(pj_20, attnHi_0(vw_83), _S306);
        accHi_0[3U] = _S316;
        float pj_21 = (*(&kernelContext_0)->ps_0)[_S83];
        float _S317 = _S307 + (*(&kernelContext_0)->ps_0)[_S83];
        uint _S318 = 693U + kk_0;
        uint vw_84 = (*(&kernelContext_0)->kvTile_0)[_S318];
        float _S319 = fma((*(&kernelContext_0)->ps_0)[_S83], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S318]), _S309);
        accLo_0[0U] = _S319;
        float _S320 = fma(pj_21, attnHi_0(vw_84), _S310);
        accHi_0[0U] = _S320;
        uint vw_85 = (*(&kernelContext_0)->kvTile_0)[_S318 + 8U];
        float _S321 = fma(pj_21, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S318 + 8U]), _S311);
        accLo_0[1U] = _S321;
        float _S322 = fma(pj_21, attnHi_0(vw_85), _S312);
        accHi_0[1U] = _S322;
        uint vw_86 = (*(&kernelContext_0)->kvTile_0)[_S318 + 16U];
        float _S323 = fma(pj_21, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S318 + 16U]), _S313);
        accLo_0[2U] = _S323;
        float _S324 = fma(pj_21, attnHi_0(vw_86), _S314);
        accHi_0[2U] = _S324;
        uint vw_87 = (*(&kernelContext_0)->kvTile_0)[_S318 + 24U];
        float _S325 = fma(pj_21, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S318 + 24U]), _S315);
        accLo_0[3U] = _S325;
        float _S326 = fma(pj_21, attnHi_0(vw_87), _S316);
        accHi_0[3U] = _S326;
        float pj_22 = (*(&kernelContext_0)->ps_0)[_S84];
        float _S327 = _S317 + (*(&kernelContext_0)->ps_0)[_S84];
        uint _S328 = 726U + kk_0;
        uint vw_88 = (*(&kernelContext_0)->kvTile_0)[_S328];
        float _S329 = fma((*(&kernelContext_0)->ps_0)[_S84], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S328]), _S319);
        accLo_0[0U] = _S329;
        float _S330 = fma(pj_22, attnHi_0(vw_88), _S320);
        accHi_0[0U] = _S330;
        uint vw_89 = (*(&kernelContext_0)->kvTile_0)[_S328 + 8U];
        float _S331 = fma(pj_22, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S328 + 8U]), _S321);
        accLo_0[1U] = _S331;
        float _S332 = fma(pj_22, attnHi_0(vw_89), _S322);
        accHi_0[1U] = _S332;
        uint vw_90 = (*(&kernelContext_0)->kvTile_0)[_S328 + 16U];
        float _S333 = fma(pj_22, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S328 + 16U]), _S323);
        accLo_0[2U] = _S333;
        float _S334 = fma(pj_22, attnHi_0(vw_90), _S324);
        accHi_0[2U] = _S334;
        uint vw_91 = (*(&kernelContext_0)->kvTile_0)[_S328 + 24U];
        float _S335 = fma(pj_22, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S328 + 24U]), _S325);
        accLo_0[3U] = _S335;
        float _S336 = fma(pj_22, attnHi_0(vw_91), _S326);
        accHi_0[3U] = _S336;
        float pj_23 = (*(&kernelContext_0)->ps_0)[_S85];
        float _S337 = _S327 + (*(&kernelContext_0)->ps_0)[_S85];
        uint _S338 = 759U + kk_0;
        uint vw_92 = (*(&kernelContext_0)->kvTile_0)[_S338];
        float _S339 = fma((*(&kernelContext_0)->ps_0)[_S85], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338]), _S329);
        accLo_0[0U] = _S339;
        float _S340 = fma(pj_23, attnHi_0(vw_92), _S330);
        accHi_0[0U] = _S340;
        uint vw_93 = (*(&kernelContext_0)->kvTile_0)[_S338 + 8U];
        float _S341 = fma(pj_23, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 8U]), _S331);
        accLo_0[1U] = _S341;
        float _S342 = fma(pj_23, attnHi_0(vw_93), _S332);
        accHi_0[1U] = _S342;
        uint vw_94 = (*(&kernelContext_0)->kvTile_0)[_S338 + 16U];
        float _S343 = fma(pj_23, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 16U]), _S333);
        accLo_0[2U] = _S343;
        float _S344 = fma(pj_23, attnHi_0(vw_94), _S334);
        accHi_0[2U] = _S344;
        uint vw_95 = (*(&kernelContext_0)->kvTile_0)[_S338 + 24U];
        float _S345 = fma(pj_23, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 24U]), _S335);
        accLo_0[3U] = _S345;
        float _S346 = fma(pj_23, attnHi_0(vw_95), _S336);
        accHi_0[3U] = _S346;
        float pj_24 = (*(&kernelContext_0)->ps_0)[_S86];
        float _S347 = _S337 + (*(&kernelContext_0)->ps_0)[_S86];
        uint _S348 = 792U + kk_0;
        uint vw_96 = (*(&kernelContext_0)->kvTile_0)[_S348];
        float _S349 = fma((*(&kernelContext_0)->ps_0)[_S86], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S348]), _S339);
        accLo_0[0U] = _S349;
        float _S350 = fma(pj_24, attnHi_0(vw_96), _S340);
        accHi_0[0U] = _S350;
        uint vw_97 = (*(&kernelContext_0)->kvTile_0)[_S348 + 8U];
        float _S351 = fma(pj_24, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S348 + 8U]), _S341);
        accLo_0[1U] = _S351;
        float _S352 = fma(pj_24, attnHi_0(vw_97), _S342);
        accHi_0[1U] = _S352;
        uint vw_98 = (*(&kernelContext_0)->kvTile_0)[_S348 + 16U];
        float _S353 = fma(pj_24, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S348 + 16U]), _S343);
        accLo_0[2U] = _S353;
        float _S354 = fma(pj_24, attnHi_0(vw_98), _S344);
        accHi_0[2U] = _S354;
        uint vw_99 = (*(&kernelContext_0)->kvTile_0)[_S348 + 24U];
        float _S355 = fma(pj_24, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S348 + 24U]), _S345);
        accLo_0[3U] = _S355;
        float _S356 = fma(pj_24, attnHi_0(vw_99), _S346);
        accHi_0[3U] = _S356;
        float pj_25 = (*(&kernelContext_0)->ps_0)[_S87];
        float _S357 = _S347 + (*(&kernelContext_0)->ps_0)[_S87];
        uint _S358 = 825U + kk_0;
        uint vw_100 = (*(&kernelContext_0)->kvTile_0)[_S358];
        float _S359 = fma((*(&kernelContext_0)->ps_0)[_S87], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S358]), _S349);
        accLo_0[0U] = _S359;
        float _S360 = fma(pj_25, attnHi_0(vw_100), _S350);
        accHi_0[0U] = _S360;
        uint vw_101 = (*(&kernelContext_0)->kvTile_0)[_S358 + 8U];
        float _S361 = fma(pj_25, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S358 + 8U]), _S351);
        accLo_0[1U] = _S361;
        float _S362 = fma(pj_25, attnHi_0(vw_101), _S352);
        accHi_0[1U] = _S362;
        uint vw_102 = (*(&kernelContext_0)->kvTile_0)[_S358 + 16U];
        float _S363 = fma(pj_25, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S358 + 16U]), _S353);
        accLo_0[2U] = _S363;
        float _S364 = fma(pj_25, attnHi_0(vw_102), _S354);
        accHi_0[2U] = _S364;
        uint vw_103 = (*(&kernelContext_0)->kvTile_0)[_S358 + 24U];
        float _S365 = fma(pj_25, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S358 + 24U]), _S355);
        accLo_0[3U] = _S365;
        float _S366 = fma(pj_25, attnHi_0(vw_103), _S356);
        accHi_0[3U] = _S366;
        float pj_26 = (*(&kernelContext_0)->ps_0)[_S88];
        float _S367 = _S357 + (*(&kernelContext_0)->ps_0)[_S88];
        uint _S368 = 858U + kk_0;
        uint vw_104 = (*(&kernelContext_0)->kvTile_0)[_S368];
        float _S369 = fma((*(&kernelContext_0)->ps_0)[_S88], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S368]), _S359);
        accLo_0[0U] = _S369;
        float _S370 = fma(pj_26, attnHi_0(vw_104), _S360);
        accHi_0[0U] = _S370;
        uint vw_105 = (*(&kernelContext_0)->kvTile_0)[_S368 + 8U];
        float _S371 = fma(pj_26, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S368 + 8U]), _S361);
        accLo_0[1U] = _S371;
        float _S372 = fma(pj_26, attnHi_0(vw_105), _S362);
        accHi_0[1U] = _S372;
        uint vw_106 = (*(&kernelContext_0)->kvTile_0)[_S368 + 16U];
        float _S373 = fma(pj_26, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S368 + 16U]), _S363);
        accLo_0[2U] = _S373;
        float _S374 = fma(pj_26, attnHi_0(vw_106), _S364);
        accHi_0[2U] = _S374;
        uint vw_107 = (*(&kernelContext_0)->kvTile_0)[_S368 + 24U];
        float _S375 = fma(pj_26, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S368 + 24U]), _S365);
        accLo_0[3U] = _S375;
        float _S376 = fma(pj_26, attnHi_0(vw_107), _S366);
        accHi_0[3U] = _S376;
        float pj_27 = (*(&kernelContext_0)->ps_0)[_S89];
        float _S377 = _S367 + (*(&kernelContext_0)->ps_0)[_S89];
        uint _S378 = 891U + kk_0;
        uint vw_108 = (*(&kernelContext_0)->kvTile_0)[_S378];
        float _S379 = fma((*(&kernelContext_0)->ps_0)[_S89], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S378]), _S369);
        accLo_0[0U] = _S379;
        float _S380 = fma(pj_27, attnHi_0(vw_108), _S370);
        accHi_0[0U] = _S380;
        uint vw_109 = (*(&kernelContext_0)->kvTile_0)[_S378 + 8U];
        float _S381 = fma(pj_27, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S378 + 8U]), _S371);
        accLo_0[1U] = _S381;
        float _S382 = fma(pj_27, attnHi_0(vw_109), _S372);
        accHi_0[1U] = _S382;
        uint vw_110 = (*(&kernelContext_0)->kvTile_0)[_S378 + 16U];
        float _S383 = fma(pj_27, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S378 + 16U]), _S373);
        accLo_0[2U] = _S383;
        float _S384 = fma(pj_27, attnHi_0(vw_110), _S374);
        accHi_0[2U] = _S384;
        uint vw_111 = (*(&kernelContext_0)->kvTile_0)[_S378 + 24U];
        float _S385 = fma(pj_27, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S378 + 24U]), _S375);
        accLo_0[3U] = _S385;
        float _S386 = fma(pj_27, attnHi_0(vw_111), _S376);
        accHi_0[3U] = _S386;
        float pj_28 = (*(&kernelContext_0)->ps_0)[_S90];
        float _S387 = _S377 + (*(&kernelContext_0)->ps_0)[_S90];
        uint _S388 = 924U + kk_0;
        uint vw_112 = (*(&kernelContext_0)->kvTile_0)[_S388];
        float _S389 = fma((*(&kernelContext_0)->ps_0)[_S90], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S388]), _S379);
        accLo_0[0U] = _S389;
        float _S390 = fma(pj_28, attnHi_0(vw_112), _S380);
        accHi_0[0U] = _S390;
        uint vw_113 = (*(&kernelContext_0)->kvTile_0)[_S388 + 8U];
        float _S391 = fma(pj_28, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S388 + 8U]), _S381);
        accLo_0[1U] = _S391;
        float _S392 = fma(pj_28, attnHi_0(vw_113), _S382);
        accHi_0[1U] = _S392;
        uint vw_114 = (*(&kernelContext_0)->kvTile_0)[_S388 + 16U];
        float _S393 = fma(pj_28, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S388 + 16U]), _S383);
        accLo_0[2U] = _S393;
        float _S394 = fma(pj_28, attnHi_0(vw_114), _S384);
        accHi_0[2U] = _S394;
        uint vw_115 = (*(&kernelContext_0)->kvTile_0)[_S388 + 24U];
        float _S395 = fma(pj_28, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S388 + 24U]), _S385);
        accLo_0[3U] = _S395;
        float _S396 = fma(pj_28, attnHi_0(vw_115), _S386);
        accHi_0[3U] = _S396;
        float pj_29 = (*(&kernelContext_0)->ps_0)[_S91];
        float _S397 = _S387 + (*(&kernelContext_0)->ps_0)[_S91];
        uint _S398 = 957U + kk_0;
        uint vw_116 = (*(&kernelContext_0)->kvTile_0)[_S398];
        float _S399 = fma((*(&kernelContext_0)->ps_0)[_S91], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S398]), _S389);
        accLo_0[0U] = _S399;
        float _S400 = fma(pj_29, attnHi_0(vw_116), _S390);
        accHi_0[0U] = _S400;
        uint vw_117 = (*(&kernelContext_0)->kvTile_0)[_S398 + 8U];
        float _S401 = fma(pj_29, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S398 + 8U]), _S391);
        accLo_0[1U] = _S401;
        float _S402 = fma(pj_29, attnHi_0(vw_117), _S392);
        accHi_0[1U] = _S402;
        uint vw_118 = (*(&kernelContext_0)->kvTile_0)[_S398 + 16U];
        float _S403 = fma(pj_29, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S398 + 16U]), _S393);
        accLo_0[2U] = _S403;
        float _S404 = fma(pj_29, attnHi_0(vw_118), _S394);
        accHi_0[2U] = _S404;
        uint vw_119 = (*(&kernelContext_0)->kvTile_0)[_S398 + 24U];
        float _S405 = fma(pj_29, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S398 + 24U]), _S395);
        accLo_0[3U] = _S405;
        float _S406 = fma(pj_29, attnHi_0(vw_119), _S396);
        accHi_0[3U] = _S406;
        float pj_30 = (*(&kernelContext_0)->ps_0)[_S92];
        float _S407 = _S397 + (*(&kernelContext_0)->ps_0)[_S92];
        uint _S408 = 990U + kk_0;
        uint vw_120 = (*(&kernelContext_0)->kvTile_0)[_S408];
        float _S409 = fma((*(&kernelContext_0)->ps_0)[_S92], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S408]), _S399);
        accLo_0[0U] = _S409;
        float _S410 = fma(pj_30, attnHi_0(vw_120), _S400);
        accHi_0[0U] = _S410;
        uint vw_121 = (*(&kernelContext_0)->kvTile_0)[_S408 + 8U];
        float _S411 = fma(pj_30, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S408 + 8U]), _S401);
        accLo_0[1U] = _S411;
        float _S412 = fma(pj_30, attnHi_0(vw_121), _S402);
        accHi_0[1U] = _S412;
        uint vw_122 = (*(&kernelContext_0)->kvTile_0)[_S408 + 16U];
        float _S413 = fma(pj_30, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S408 + 16U]), _S403);
        accLo_0[2U] = _S413;
        float _S414 = fma(pj_30, attnHi_0(vw_122), _S404);
        accHi_0[2U] = _S414;
        uint vw_123 = (*(&kernelContext_0)->kvTile_0)[_S408 + 24U];
        float _S415 = fma(pj_30, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S408 + 24U]), _S405);
        accLo_0[3U] = _S415;
        float _S416 = fma(pj_30, attnHi_0(vw_123), _S406);
        accHi_0[3U] = _S416;
        float pj_31 = (*(&kernelContext_0)->ps_0)[_S93];
        float l_1 = _S407 + (*(&kernelContext_0)->ps_0)[_S93];
        uint _S417 = 1023U + kk_0;
        uint vw_124 = (*(&kernelContext_0)->kvTile_0)[_S417];
        accLo_0[0U] = fma((*(&kernelContext_0)->ps_0)[_S93], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S417]), _S409);
        accHi_0[0U] = fma(pj_31, attnHi_0(vw_124), _S410);
        uint vw_125 = (*(&kernelContext_0)->kvTile_0)[_S417 + 8U];
        accLo_0[1U] = fma(pj_31, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S417 + 8U]), _S411);
        accHi_0[1U] = fma(pj_31, attnHi_0(vw_125), _S412);
        uint vw_126 = (*(&kernelContext_0)->kvTile_0)[_S417 + 16U];
        accLo_0[2U] = fma(pj_31, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S417 + 16U]), _S413);
        accHi_0[2U] = fma(pj_31, attnHi_0(vw_126), _S414);
        uint vw_127 = (*(&kernelContext_0)->kvTile_0)[_S417 + 24U];
        accLo_0[3U] = fma(pj_31, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S417 + 24U]), _S415);
        accHi_0[3U] = fma(pj_31, attnHi_0(vw_127), _S416);
        b_2 = b_2 + 32U;
        m_2 = _S94;
        l_0 = l_1;
    }
    if(!live_0)
    {
        return;
    }
    uint row_0 = head_0 * (&kernelContext_0)->p_0->queries_0 + qi_0;
    if(((&kernelContext_0)->p_0->splits_1) > 1U)
    {
        uint rows_1 = p_1->heads_0 * (&kernelContext_0)->p_0->queries_0;
        uint pr_31 = split_0 * rows_1 + row_0;
        uint _S418 = attnAccBase_0((&kernelContext_0)->p_0->splits_1, rows_1) + pr_31 * (&kernelContext_0)->p_0->headDim_0;
        if(kk_0 == 0U)
        {
            uint _S419 = 2U * pr_31;
            *((&kernelContext_0)->partials_0+_S419) = m_2;
            *((&kernelContext_0)->partials_0+(_S419 + 1U)) = l_0;
        }
        if(kk_0 < _S31)
        {
            uint _S420 = _S418 + 2U * kk_0;
            float device* _S421 = (&kernelContext_0)->partials_0+_S420;
            bool _S422 = l_0 == 0.0;
            if(_S422)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[0U];
            }
            *_S421 = m_2;
            float device* _S423 = (&kernelContext_0)->partials_0+(_S420 + 1U);
            if(_S422)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[0U];
            }
            *_S423 = m_2;
        }
        uint pair_0 = kk_0 + 8U;
        if(pair_0 < _S31)
        {
            uint _S424 = _S418 + 2U * pair_0;
            float device* _S425 = (&kernelContext_0)->partials_0+_S424;
            bool _S426 = l_0 == 0.0;
            if(_S426)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[1U];
            }
            *_S425 = m_2;
            float device* _S427 = (&kernelContext_0)->partials_0+(_S424 + 1U);
            if(_S426)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[1U];
            }
            *_S427 = m_2;
        }
        uint pair_1 = kk_0 + 16U;
        if(pair_1 < _S31)
        {
            uint _S428 = _S418 + 2U * pair_1;
            float device* _S429 = (&kernelContext_0)->partials_0+_S428;
            bool _S430 = l_0 == 0.0;
            if(_S430)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[2U];
            }
            *_S429 = m_2;
            float device* _S431 = (&kernelContext_0)->partials_0+(_S428 + 1U);
            if(_S430)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[2U];
            }
            *_S431 = m_2;
        }
        uint pair_2 = kk_0 + 24U;
        if(pair_2 < _S31)
        {
            uint _S432 = _S418 + 2U * pair_2;
            float device* _S433 = (&kernelContext_0)->partials_0+_S432;
            bool _S434 = l_0 == 0.0;
            if(_S434)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[3U];
            }
            *_S433 = m_2;
            float device* _S435 = (&kernelContext_0)->partials_0+(_S432 + 1U);
            if(_S434)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[3U];
            }
            *_S435 = m_2;
        }
        return;
    }
    if(((&kernelContext_0)->p_0->writeLse_0) != 0U)
    {
        _S30 = kk_0 == 0U;
    }
    else
    {
        _S30 = false;
    }
    if(_S30)
    {
        float device* _S436 = (&kernelContext_0)->lse_0+row_0;
        if(l_0 == 0.0)
        {
            m_2 = _S41;
        }
        else
        {
            m_2 = m_2 + attentionLog_0(l_0);
        }
        *_S436 = m_2;
    }
    for(;;)
    {
        for(;;)
        {
            for(;;)
            {
                if(kk_0 >= _S31)
                {
                    break;
                }
                bool _S437 = l_0 == 0.0;
                if(_S437)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[0U] / l_0;
                }
                if(_S437)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[0U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S31 + kk_0)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_3 = kk_0 + 8U;
                if(pair_3 >= _S31)
                {
                    break;
                }
                bool _S438 = l_0 == 0.0;
                if(_S438)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[1U] / l_0;
                }
                if(_S438)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[1U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S31 + pair_3)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_4 = kk_0 + 16U;
                if(pair_4 >= _S31)
                {
                    break;
                }
                bool _S439 = l_0 == 0.0;
                if(_S439)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[2U] / l_0;
                }
                if(_S439)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[2U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S31 + pair_4)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_5 = kk_0 + 24U;
                if(pair_5 >= _S31)
                {
                    break;
                }
                bool _S440 = l_0 == 0.0;
                if(_S440)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[3U] / l_0;
                }
                if(_S440)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[3U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S31 + pair_5)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        break;
    }
    return;
}


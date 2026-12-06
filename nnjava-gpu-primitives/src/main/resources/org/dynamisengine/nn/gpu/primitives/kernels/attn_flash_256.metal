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
    array<uint, int(2064)> threadgroup* kvTile_0;
    array<float, int(256)> threadgroup* ss_0;
    array<float, int(256)> threadgroup* ps_0;
};

[[kernel]] void attn_flash_256(uint3 group_0 [[threadgroup_position_in_grid]], uint3 local_0 [[thread_position_in_threadgroup]], AttnParams_0 constant* p_1 [[buffer(8)]], uint device* q_1 [[buffer(0)]], uint device* lens_2 [[buffer(7)]], uint device* table_1 [[buffer(5)]], uint device* k_2 [[buffer(1)]], uint device* v_1 [[buffer(2)]], float device* partials_1 [[buffer(4)]], float device* lse_1 [[buffer(6)]], uint device* o_1 [[buffer(3)]])
{
    uint _S15;
    uint _S16;
    uint _S17;
    uint _S18;
    uint _S19;
    uint _S20;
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
    threadgroup array<uint, int(2064)> kvTile_1;
    (&kernelContext_0)->kvTile_0 = &kvTile_1;
    threadgroup array<float, int(256)> ss_1;
    (&kernelContext_0)->ss_0 = &ss_1;
    threadgroup array<float, int(256)> ps_1;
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
    uint _S21 = kvHead_0 * hpk_0;
    uint qi_0;
    if(live_0)
    {
        uint _S22 = r_1 / (&kernelContext_0)->p_0->queries_0;
        qi_0 = _S22;
    }
    else
    {
        qi_0 = 0U;
    }
    uint head_0 = _S21 + qi_0;
    if(live_0)
    {
        uint _S23 = r_1 % (&kernelContext_0)->p_0->queries_0;
        qi_0 = _S23;
    }
    else
    {
        qi_0 = 0U;
    }
    bool _S24;
    uint kEnd_0;
    uint _S25 = (&kernelContext_0)->p_0->headDim_0 / 2U;
    uint offset_0 = (&kernelContext_0)->p_0->keys_0 - (&kernelContext_0)->p_0->queries_0;
    thread array<uint, int(128)> query_0;
    uint pr_0 = 0U;
    for(;;)
    {
        if(pr_0 < 128U)
        {
        }
        else
        {
            break;
        }
        if(live_0)
        {
            _S24 = pr_0 < _S25;
        }
        else
        {
            _S24 = false;
        }
        if(_S24)
        {
            kEnd_0 = *((&kernelContext_0)->q_0+((head_0 * (&kernelContext_0)->p_0->queries_0 + qi_0) * _S25 + pr_0));
        }
        else
        {
            kEnd_0 = 0U;
        }
        query_0[pr_0] = kEnd_0;
        pr_0 = pr_0 + 1U;
    }
    uint kStart_0 = split_0 * (&kernelContext_0)->p_0->splitKeys_0;
    uint _S26 = min((&kernelContext_0)->p_0->keys_0, kStart_0 + (&kernelContext_0)->p_0->splitKeys_0);
    uint rLast_0 = min(r0_0 + 16U, rowsKv_0) - 1U;
    uint _S27 = (&kernelContext_0)->p_0->lengthGroup_1;
    uint _S28 = r0_0 / (&kernelContext_0)->p_0->queries_0;
    uint _S29 = _S21 + _S28;
    uint _S30 = rLast_0 / (&kernelContext_0)->p_0->queries_0;
    uint kEnd_1 = attnKeyEnd_0((&kernelContext_0)->lens_1, _S27, _S29, _S21 + _S30, _S26);
    if(((&kernelContext_0)->p_0->causal_0) != 0U)
    {
        uint _S31 = r0_0 / (&kernelContext_0)->p_0->queries_0;
        uint _S32 = rLast_0 / (&kernelContext_0)->p_0->queries_0;
        if(_S31 != _S32)
        {
            kEnd_0 = (&kernelContext_0)->p_0->queries_0 - 1U;
        }
        else
        {
            uint _S33 = rLast_0 % (&kernelContext_0)->p_0->queries_0;
            kEnd_0 = _S33;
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
        uint _S34 = head_0 / (&kernelContext_0)->p_0->lengthGroup_1;
        limit_0 = min(limit_0, *((&kernelContext_0)->lens_1+_S34));
    }
    float _S35 = dg_negative_infinity_0();
    thread array<float, int(16)> accLo_0;
    thread array<float, int(16)> accHi_0;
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
    accLo_0[4U] = 0.0;
    accHi_0[4U] = 0.0;
    accLo_0[5U] = 0.0;
    accHi_0[5U] = 0.0;
    accLo_0[6U] = 0.0;
    accHi_0[6U] = 0.0;
    accLo_0[7U] = 0.0;
    accHi_0[7U] = 0.0;
    accLo_0[8U] = 0.0;
    accHi_0[8U] = 0.0;
    accLo_0[9U] = 0.0;
    accHi_0[9U] = 0.0;
    accLo_0[10U] = 0.0;
    accHi_0[10U] = 0.0;
    accLo_0[11U] = 0.0;
    accHi_0[11U] = 0.0;
    accLo_0[12U] = 0.0;
    accHi_0[12U] = 0.0;
    accLo_0[13U] = 0.0;
    accHi_0[13U] = 0.0;
    accLo_0[14U] = 0.0;
    accHi_0[14U] = 0.0;
    accLo_0[15U] = 0.0;
    accHi_0[15U] = 0.0;
    uint b_2 = kStart_0;
    float m_2 = _S35;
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
            if(e_5 < 2048U)
            {
            }
            else
            {
                break;
            }
            uint j_0 = e_5 / 128U;
            uint pr_1 = e_5 % 128U;
            uint key_0 = b_2 + j_0;
            if(key_0 < kEnd_0)
            {
                ok_0 = pr_1 < _S25;
            }
            else
            {
                ok_0 = false;
            }
            if(ok_0)
            {
                if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                {
                    pr_0 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + key_0) * _S25 + pr_1;
                }
                else
                {
                    uint _S36 = key_0 / (&kernelContext_0)->p_0->pageSize_0;
                    uint _S37 = (*((&kernelContext_0)->table_0+_S36) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                    uint _S38 = key_0 % (&kernelContext_0)->p_0->pageSize_0;
                    pr_0 = (_S37 + _S38) * _S25 + pr_1;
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
            (*(&kernelContext_0)->kvTile_0)[j_0 * 129U + pr_1] = pr_0;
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
                        if(p0_0 < 128U)
                        {
                        }
                        else
                        {
                            break;
                        }
                        uint _S39 = kk_0 * 129U;
                        uint pr_2 = p0_0 + 1U;
                        uint pr_3 = p0_0 + 2U;
                        uint pr_4 = p0_0 + 3U;
                        uint pr_5 = p0_0 + 4U;
                        uint pr_6 = p0_0 + 5U;
                        uint pr_7 = p0_0 + 6U;
                        uint pr_8 = p0_0 + 7U;
                        float s_2 = fma(attnHi_0(query_0[pr_8]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_8]), fma(attnLo_0(query_0[pr_8]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_8]), fma(attnHi_0(query_0[pr_7]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_7]), fma(attnLo_0(query_0[pr_7]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_7]), fma(attnHi_0(query_0[pr_6]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_6]), fma(attnLo_0(query_0[pr_6]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_6]), fma(attnHi_0(query_0[pr_5]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_5]), fma(attnLo_0(query_0[pr_5]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_5]), fma(attnHi_0(query_0[pr_4]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_4]), fma(attnLo_0(query_0[pr_4]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_4]), fma(attnHi_0(query_0[pr_3]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_3]), fma(attnLo_0(query_0[pr_3]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_3]), fma(attnHi_0(query_0[pr_2]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_2]), fma(attnLo_0(query_0[pr_2]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S39 + pr_2]), fma(attnHi_0(query_0[p0_0]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S39 + p0_0]), fma(attnLo_0(query_0[p0_0]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S39 + p0_0]), s_1))))))))))))))));
                        p0_0 = p0_0 + 8U;
                        s_1 = s_2;
                    }
                    if(live_0)
                    {
                        _S24 = key_1 < kEnd_0;
                    }
                    else
                    {
                        _S24 = false;
                    }
                    bool visible_0;
                    if(_S24)
                    {
                        visible_0 = key_1 < limit_0;
                    }
                    else
                    {
                        visible_0 = false;
                    }
                    uint _S40 = lr_0 * 16U;
                    _S15 = _S40;
                    uint _S41 = _S40 + kk_0;
                    _S19 = _S41;
                    _S16 = _S41;
                    if(visible_0)
                    {
                        hi_1 = s_1 * (&kernelContext_0)->p_0->scale_0;
                    }
                    else
                    {
                        hi_1 = _S35;
                    }
                    (*(&kernelContext_0)->ss_0)[_S41] = hi_1;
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
                        if(p0_1 < 128U)
                        {
                        }
                        else
                        {
                            break;
                        }
                        uint _S42 = j_1 * 129U;
                        uint pr_9 = p0_1 + 1U;
                        uint pr_10 = p0_1 + 2U;
                        uint pr_11 = p0_1 + 3U;
                        uint pr_12 = p0_1 + 4U;
                        uint pr_13 = p0_1 + 5U;
                        uint pr_14 = p0_1 + 6U;
                        uint pr_15 = p0_1 + 7U;
                        float s_4 = fma(attnHi_0(query_0[pr_15]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_15]), fma(attnLo_0(query_0[pr_15]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_15]), fma(attnHi_0(query_0[pr_14]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_14]), fma(attnLo_0(query_0[pr_14]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_14]), fma(attnHi_0(query_0[pr_13]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_13]), fma(attnLo_0(query_0[pr_13]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_13]), fma(attnHi_0(query_0[pr_12]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_12]), fma(attnLo_0(query_0[pr_12]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_12]), fma(attnHi_0(query_0[pr_11]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_11]), fma(attnLo_0(query_0[pr_11]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_11]), fma(attnHi_0(query_0[pr_10]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_10]), fma(attnLo_0(query_0[pr_10]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_10]), fma(attnHi_0(query_0[pr_9]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_9]), fma(attnLo_0(query_0[pr_9]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S42 + pr_9]), fma(attnHi_0(query_0[p0_1]), attnHi_0((*(&kernelContext_0)->kvTile_0)[_S42 + p0_1]), fma(attnLo_0(query_0[p0_1]), attnLo_0((*(&kernelContext_0)->kvTile_0)[_S42 + p0_1]), s_3))))))))))))))));
                        p0_1 = p0_1 + 8U;
                        s_3 = s_4;
                    }
                    bool _S43;
                    if(live_0)
                    {
                        _S43 = key_2 < kEnd_0;
                    }
                    else
                    {
                        _S43 = false;
                    }
                    bool visible_1;
                    if(_S43)
                    {
                        visible_1 = key_2 < limit_0;
                    }
                    else
                    {
                        visible_1 = false;
                    }
                    uint _S44 = _S15 + j_1;
                    _S20 = _S44;
                    _S18 = _S44;
                    float _S45;
                    if(visible_1)
                    {
                        _S45 = s_3 * (&kernelContext_0)->p_0->scale_0;
                    }
                    else
                    {
                        _S45 = _S35;
                    }
                    (*(&kernelContext_0)->ss_0)[_S44] = _S45;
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
            if(e_6 < 2048U)
            {
            }
            else
            {
                break;
            }
            uint j_2 = e_6 / 128U;
            uint pr_16 = e_6 % 128U;
            uint key_3 = b_2 + j_2;
            if(key_3 < kEnd_0)
            {
                ok_0 = pr_16 < _S25;
            }
            else
            {
                ok_0 = false;
            }
            if(ok_0)
            {
                if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                {
                    pr_0 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + key_3) * _S25 + pr_16;
                }
                else
                {
                    uint _S46 = key_3 / (&kernelContext_0)->p_0->pageSize_0;
                    uint _S47 = (*((&kernelContext_0)->table_0+_S46) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                    uint _S48 = key_3 % (&kernelContext_0)->p_0->pageSize_0;
                    pr_0 = (_S47 + _S48) * _S25 + pr_16;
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
            (*(&kernelContext_0)->kvTile_0)[j_2 * 129U + pr_16] = pr_0;
            e_6 = e_6 + 128U;
        }
        uint _S49 = _S15 + 1U;
        uint _S50 = _S15 + 2U;
        uint _S51 = _S15 + 3U;
        uint _S52 = _S15 + 4U;
        uint _S53 = _S15 + 5U;
        uint _S54 = _S15 + 6U;
        uint _S55 = _S15 + 7U;
        uint _S56 = _S15 + 8U;
        uint _S57 = _S15 + 9U;
        uint _S58 = _S15 + 10U;
        uint _S59 = _S15 + 11U;
        uint _S60 = _S15 + 12U;
        uint _S61 = _S15 + 13U;
        uint _S62 = _S15 + 14U;
        uint _S63 = _S15 + 15U;
        float _S64 = max(m_2, max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(_S35, (*(&kernelContext_0)->ss_0)[_S15]), (*(&kernelContext_0)->ss_0)[_S49]), (*(&kernelContext_0)->ss_0)[_S50]), (*(&kernelContext_0)->ss_0)[_S51]), (*(&kernelContext_0)->ss_0)[_S52]), (*(&kernelContext_0)->ss_0)[_S53]), (*(&kernelContext_0)->ss_0)[_S54]), (*(&kernelContext_0)->ss_0)[_S55]), (*(&kernelContext_0)->ss_0)[_S56]), (*(&kernelContext_0)->ss_0)[_S57]), (*(&kernelContext_0)->ss_0)[_S58]), (*(&kernelContext_0)->ss_0)[_S59]), (*(&kernelContext_0)->ss_0)[_S60]), (*(&kernelContext_0)->ss_0)[_S61]), (*(&kernelContext_0)->ss_0)[_S62]), (*(&kernelContext_0)->ss_0)[_S63]));
        float alpha_0;
        if(m_2 == _S35)
        {
            alpha_0 = 0.0;
        }
        else
        {
            alpha_0 = attentionExp_0(m_2 - _S64);
        }
        float s_5 = (*(&kernelContext_0)->ss_0)[_S19];
        float _S65;
        if(((*(&kernelContext_0)->ss_0)[_S19]) == _S35)
        {
            _S65 = 0.0;
        }
        else
        {
            _S65 = attentionExp_0(s_5 - _S64);
        }
        (*(&kernelContext_0)->ps_0)[_S16] = _S65;
        float s_6 = (*(&kernelContext_0)->ss_0)[_S20];
        float _S66;
        if(((*(&kernelContext_0)->ss_0)[_S20]) == _S35)
        {
            _S66 = 0.0;
        }
        else
        {
            _S66 = attentionExp_0(s_6 - _S64);
        }
        (*(&kernelContext_0)->ps_0)[_S18] = _S66;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float _S67 = l_0 * alpha_0;
        float _S68 = accLo_0[0U] * alpha_0;
        accLo_0[0U] = _S68;
        float _S69 = accHi_0[0U] * alpha_0;
        accHi_0[0U] = _S69;
        float _S70 = accLo_0[1U] * alpha_0;
        accLo_0[1U] = _S70;
        float _S71 = accHi_0[1U] * alpha_0;
        accHi_0[1U] = _S71;
        float _S72 = accLo_0[2U] * alpha_0;
        accLo_0[2U] = _S72;
        float _S73 = accHi_0[2U] * alpha_0;
        accHi_0[2U] = _S73;
        float _S74 = accLo_0[3U] * alpha_0;
        accLo_0[3U] = _S74;
        float _S75 = accHi_0[3U] * alpha_0;
        accHi_0[3U] = _S75;
        float _S76 = accLo_0[4U] * alpha_0;
        accLo_0[4U] = _S76;
        float _S77 = accHi_0[4U] * alpha_0;
        accHi_0[4U] = _S77;
        float _S78 = accLo_0[5U] * alpha_0;
        accLo_0[5U] = _S78;
        float _S79 = accHi_0[5U] * alpha_0;
        accHi_0[5U] = _S79;
        float _S80 = accLo_0[6U] * alpha_0;
        accLo_0[6U] = _S80;
        float _S81 = accHi_0[6U] * alpha_0;
        accHi_0[6U] = _S81;
        float _S82 = accLo_0[7U] * alpha_0;
        accLo_0[7U] = _S82;
        float _S83 = accHi_0[7U] * alpha_0;
        accHi_0[7U] = _S83;
        float _S84 = accLo_0[8U] * alpha_0;
        accLo_0[8U] = _S84;
        float _S85 = accHi_0[8U] * alpha_0;
        accHi_0[8U] = _S85;
        float _S86 = accLo_0[9U] * alpha_0;
        accLo_0[9U] = _S86;
        float _S87 = accHi_0[9U] * alpha_0;
        accHi_0[9U] = _S87;
        float _S88 = accLo_0[10U] * alpha_0;
        accLo_0[10U] = _S88;
        float _S89 = accHi_0[10U] * alpha_0;
        accHi_0[10U] = _S89;
        float _S90 = accLo_0[11U] * alpha_0;
        accLo_0[11U] = _S90;
        float _S91 = accHi_0[11U] * alpha_0;
        accHi_0[11U] = _S91;
        float _S92 = accLo_0[12U] * alpha_0;
        accLo_0[12U] = _S92;
        float _S93 = accHi_0[12U] * alpha_0;
        accHi_0[12U] = _S93;
        float _S94 = accLo_0[13U] * alpha_0;
        accLo_0[13U] = _S94;
        float _S95 = accHi_0[13U] * alpha_0;
        accHi_0[13U] = _S95;
        float _S96 = accLo_0[14U] * alpha_0;
        accLo_0[14U] = _S96;
        float _S97 = accHi_0[14U] * alpha_0;
        accHi_0[14U] = _S97;
        float _S98 = accLo_0[15U] * alpha_0;
        accLo_0[15U] = _S98;
        float _S99 = accHi_0[15U] * alpha_0;
        accHi_0[15U] = _S99;
        float pj_0 = (*(&kernelContext_0)->ps_0)[_S15];
        float _S100 = _S67 + (*(&kernelContext_0)->ps_0)[_S15];
        uint vw_0 = (*(&kernelContext_0)->kvTile_0)[kk_0];
        float _S101 = fma((*(&kernelContext_0)->ps_0)[_S15], attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0]), _S68);
        accLo_0[0U] = _S101;
        float _S102 = fma(pj_0, attnHi_0(vw_0), _S69);
        accHi_0[0U] = _S102;
        uint vw_1 = (*(&kernelContext_0)->kvTile_0)[_S17];
        float _S103 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S17]), _S70);
        accLo_0[1U] = _S103;
        float _S104 = fma(pj_0, attnHi_0(vw_1), _S71);
        accHi_0[1U] = _S104;
        uint vw_2 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 16U];
        float _S105 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 16U]), _S72);
        accLo_0[2U] = _S105;
        float _S106 = fma(pj_0, attnHi_0(vw_2), _S73);
        accHi_0[2U] = _S106;
        uint vw_3 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 24U];
        float _S107 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 24U]), _S74);
        accLo_0[3U] = _S107;
        float _S108 = fma(pj_0, attnHi_0(vw_3), _S75);
        accHi_0[3U] = _S108;
        uint vw_4 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 32U];
        float _S109 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 32U]), _S76);
        accLo_0[4U] = _S109;
        float _S110 = fma(pj_0, attnHi_0(vw_4), _S77);
        accHi_0[4U] = _S110;
        uint vw_5 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 40U];
        float _S111 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 40U]), _S78);
        accLo_0[5U] = _S111;
        float _S112 = fma(pj_0, attnHi_0(vw_5), _S79);
        accHi_0[5U] = _S112;
        uint vw_6 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 48U];
        float _S113 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 48U]), _S80);
        accLo_0[6U] = _S113;
        float _S114 = fma(pj_0, attnHi_0(vw_6), _S81);
        accHi_0[6U] = _S114;
        uint vw_7 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 56U];
        float _S115 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 56U]), _S82);
        accLo_0[7U] = _S115;
        float _S116 = fma(pj_0, attnHi_0(vw_7), _S83);
        accHi_0[7U] = _S116;
        uint vw_8 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 64U];
        float _S117 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 64U]), _S84);
        accLo_0[8U] = _S117;
        float _S118 = fma(pj_0, attnHi_0(vw_8), _S85);
        accHi_0[8U] = _S118;
        uint vw_9 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 72U];
        float _S119 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 72U]), _S86);
        accLo_0[9U] = _S119;
        float _S120 = fma(pj_0, attnHi_0(vw_9), _S87);
        accHi_0[9U] = _S120;
        uint vw_10 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 80U];
        float _S121 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 80U]), _S88);
        accLo_0[10U] = _S121;
        float _S122 = fma(pj_0, attnHi_0(vw_10), _S89);
        accHi_0[10U] = _S122;
        uint vw_11 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 88U];
        float _S123 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 88U]), _S90);
        accLo_0[11U] = _S123;
        float _S124 = fma(pj_0, attnHi_0(vw_11), _S91);
        accHi_0[11U] = _S124;
        uint vw_12 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 96U];
        float _S125 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 96U]), _S92);
        accLo_0[12U] = _S125;
        float _S126 = fma(pj_0, attnHi_0(vw_12), _S93);
        accHi_0[12U] = _S126;
        uint vw_13 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 104U];
        float _S127 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 104U]), _S94);
        accLo_0[13U] = _S127;
        float _S128 = fma(pj_0, attnHi_0(vw_13), _S95);
        accHi_0[13U] = _S128;
        uint vw_14 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 112U];
        float _S129 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 112U]), _S96);
        accLo_0[14U] = _S129;
        float _S130 = fma(pj_0, attnHi_0(vw_14), _S97);
        accHi_0[14U] = _S130;
        uint vw_15 = (*(&kernelContext_0)->kvTile_0)[kk_0 + 120U];
        float _S131 = fma(pj_0, attnLo_0((*(&kernelContext_0)->kvTile_0)[kk_0 + 120U]), _S98);
        accLo_0[15U] = _S131;
        float _S132 = fma(pj_0, attnHi_0(vw_15), _S99);
        accHi_0[15U] = _S132;
        float pj_1 = (*(&kernelContext_0)->ps_0)[_S49];
        float _S133 = _S100 + (*(&kernelContext_0)->ps_0)[_S49];
        uint _S134 = 129U + kk_0;
        uint vw_16 = (*(&kernelContext_0)->kvTile_0)[_S134];
        float _S135 = fma((*(&kernelContext_0)->ps_0)[_S49], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134]), _S101);
        accLo_0[0U] = _S135;
        float _S136 = fma(pj_1, attnHi_0(vw_16), _S102);
        accHi_0[0U] = _S136;
        uint vw_17 = (*(&kernelContext_0)->kvTile_0)[_S134 + 8U];
        float _S137 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 8U]), _S103);
        accLo_0[1U] = _S137;
        float _S138 = fma(pj_1, attnHi_0(vw_17), _S104);
        accHi_0[1U] = _S138;
        uint vw_18 = (*(&kernelContext_0)->kvTile_0)[_S134 + 16U];
        float _S139 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 16U]), _S105);
        accLo_0[2U] = _S139;
        float _S140 = fma(pj_1, attnHi_0(vw_18), _S106);
        accHi_0[2U] = _S140;
        uint vw_19 = (*(&kernelContext_0)->kvTile_0)[_S134 + 24U];
        float _S141 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 24U]), _S107);
        accLo_0[3U] = _S141;
        float _S142 = fma(pj_1, attnHi_0(vw_19), _S108);
        accHi_0[3U] = _S142;
        uint vw_20 = (*(&kernelContext_0)->kvTile_0)[_S134 + 32U];
        float _S143 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 32U]), _S109);
        accLo_0[4U] = _S143;
        float _S144 = fma(pj_1, attnHi_0(vw_20), _S110);
        accHi_0[4U] = _S144;
        uint vw_21 = (*(&kernelContext_0)->kvTile_0)[_S134 + 40U];
        float _S145 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 40U]), _S111);
        accLo_0[5U] = _S145;
        float _S146 = fma(pj_1, attnHi_0(vw_21), _S112);
        accHi_0[5U] = _S146;
        uint vw_22 = (*(&kernelContext_0)->kvTile_0)[_S134 + 48U];
        float _S147 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 48U]), _S113);
        accLo_0[6U] = _S147;
        float _S148 = fma(pj_1, attnHi_0(vw_22), _S114);
        accHi_0[6U] = _S148;
        uint vw_23 = (*(&kernelContext_0)->kvTile_0)[_S134 + 56U];
        float _S149 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 56U]), _S115);
        accLo_0[7U] = _S149;
        float _S150 = fma(pj_1, attnHi_0(vw_23), _S116);
        accHi_0[7U] = _S150;
        uint vw_24 = (*(&kernelContext_0)->kvTile_0)[_S134 + 64U];
        float _S151 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 64U]), _S117);
        accLo_0[8U] = _S151;
        float _S152 = fma(pj_1, attnHi_0(vw_24), _S118);
        accHi_0[8U] = _S152;
        uint vw_25 = (*(&kernelContext_0)->kvTile_0)[_S134 + 72U];
        float _S153 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 72U]), _S119);
        accLo_0[9U] = _S153;
        float _S154 = fma(pj_1, attnHi_0(vw_25), _S120);
        accHi_0[9U] = _S154;
        uint vw_26 = (*(&kernelContext_0)->kvTile_0)[_S134 + 80U];
        float _S155 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 80U]), _S121);
        accLo_0[10U] = _S155;
        float _S156 = fma(pj_1, attnHi_0(vw_26), _S122);
        accHi_0[10U] = _S156;
        uint vw_27 = (*(&kernelContext_0)->kvTile_0)[_S134 + 88U];
        float _S157 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 88U]), _S123);
        accLo_0[11U] = _S157;
        float _S158 = fma(pj_1, attnHi_0(vw_27), _S124);
        accHi_0[11U] = _S158;
        uint vw_28 = (*(&kernelContext_0)->kvTile_0)[_S134 + 96U];
        float _S159 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 96U]), _S125);
        accLo_0[12U] = _S159;
        float _S160 = fma(pj_1, attnHi_0(vw_28), _S126);
        accHi_0[12U] = _S160;
        uint vw_29 = (*(&kernelContext_0)->kvTile_0)[_S134 + 104U];
        float _S161 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 104U]), _S127);
        accLo_0[13U] = _S161;
        float _S162 = fma(pj_1, attnHi_0(vw_29), _S128);
        accHi_0[13U] = _S162;
        uint vw_30 = (*(&kernelContext_0)->kvTile_0)[_S134 + 112U];
        float _S163 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 112U]), _S129);
        accLo_0[14U] = _S163;
        float _S164 = fma(pj_1, attnHi_0(vw_30), _S130);
        accHi_0[14U] = _S164;
        uint vw_31 = (*(&kernelContext_0)->kvTile_0)[_S134 + 120U];
        float _S165 = fma(pj_1, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S134 + 120U]), _S131);
        accLo_0[15U] = _S165;
        float _S166 = fma(pj_1, attnHi_0(vw_31), _S132);
        accHi_0[15U] = _S166;
        float pj_2 = (*(&kernelContext_0)->ps_0)[_S50];
        float _S167 = _S133 + (*(&kernelContext_0)->ps_0)[_S50];
        uint _S168 = 258U + kk_0;
        uint vw_32 = (*(&kernelContext_0)->kvTile_0)[_S168];
        float _S169 = fma((*(&kernelContext_0)->ps_0)[_S50], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168]), _S135);
        accLo_0[0U] = _S169;
        float _S170 = fma(pj_2, attnHi_0(vw_32), _S136);
        accHi_0[0U] = _S170;
        uint vw_33 = (*(&kernelContext_0)->kvTile_0)[_S168 + 8U];
        float _S171 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 8U]), _S137);
        accLo_0[1U] = _S171;
        float _S172 = fma(pj_2, attnHi_0(vw_33), _S138);
        accHi_0[1U] = _S172;
        uint vw_34 = (*(&kernelContext_0)->kvTile_0)[_S168 + 16U];
        float _S173 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 16U]), _S139);
        accLo_0[2U] = _S173;
        float _S174 = fma(pj_2, attnHi_0(vw_34), _S140);
        accHi_0[2U] = _S174;
        uint vw_35 = (*(&kernelContext_0)->kvTile_0)[_S168 + 24U];
        float _S175 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 24U]), _S141);
        accLo_0[3U] = _S175;
        float _S176 = fma(pj_2, attnHi_0(vw_35), _S142);
        accHi_0[3U] = _S176;
        uint vw_36 = (*(&kernelContext_0)->kvTile_0)[_S168 + 32U];
        float _S177 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 32U]), _S143);
        accLo_0[4U] = _S177;
        float _S178 = fma(pj_2, attnHi_0(vw_36), _S144);
        accHi_0[4U] = _S178;
        uint vw_37 = (*(&kernelContext_0)->kvTile_0)[_S168 + 40U];
        float _S179 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 40U]), _S145);
        accLo_0[5U] = _S179;
        float _S180 = fma(pj_2, attnHi_0(vw_37), _S146);
        accHi_0[5U] = _S180;
        uint vw_38 = (*(&kernelContext_0)->kvTile_0)[_S168 + 48U];
        float _S181 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 48U]), _S147);
        accLo_0[6U] = _S181;
        float _S182 = fma(pj_2, attnHi_0(vw_38), _S148);
        accHi_0[6U] = _S182;
        uint vw_39 = (*(&kernelContext_0)->kvTile_0)[_S168 + 56U];
        float _S183 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 56U]), _S149);
        accLo_0[7U] = _S183;
        float _S184 = fma(pj_2, attnHi_0(vw_39), _S150);
        accHi_0[7U] = _S184;
        uint vw_40 = (*(&kernelContext_0)->kvTile_0)[_S168 + 64U];
        float _S185 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 64U]), _S151);
        accLo_0[8U] = _S185;
        float _S186 = fma(pj_2, attnHi_0(vw_40), _S152);
        accHi_0[8U] = _S186;
        uint vw_41 = (*(&kernelContext_0)->kvTile_0)[_S168 + 72U];
        float _S187 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 72U]), _S153);
        accLo_0[9U] = _S187;
        float _S188 = fma(pj_2, attnHi_0(vw_41), _S154);
        accHi_0[9U] = _S188;
        uint vw_42 = (*(&kernelContext_0)->kvTile_0)[_S168 + 80U];
        float _S189 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 80U]), _S155);
        accLo_0[10U] = _S189;
        float _S190 = fma(pj_2, attnHi_0(vw_42), _S156);
        accHi_0[10U] = _S190;
        uint vw_43 = (*(&kernelContext_0)->kvTile_0)[_S168 + 88U];
        float _S191 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 88U]), _S157);
        accLo_0[11U] = _S191;
        float _S192 = fma(pj_2, attnHi_0(vw_43), _S158);
        accHi_0[11U] = _S192;
        uint vw_44 = (*(&kernelContext_0)->kvTile_0)[_S168 + 96U];
        float _S193 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 96U]), _S159);
        accLo_0[12U] = _S193;
        float _S194 = fma(pj_2, attnHi_0(vw_44), _S160);
        accHi_0[12U] = _S194;
        uint vw_45 = (*(&kernelContext_0)->kvTile_0)[_S168 + 104U];
        float _S195 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 104U]), _S161);
        accLo_0[13U] = _S195;
        float _S196 = fma(pj_2, attnHi_0(vw_45), _S162);
        accHi_0[13U] = _S196;
        uint vw_46 = (*(&kernelContext_0)->kvTile_0)[_S168 + 112U];
        float _S197 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 112U]), _S163);
        accLo_0[14U] = _S197;
        float _S198 = fma(pj_2, attnHi_0(vw_46), _S164);
        accHi_0[14U] = _S198;
        uint vw_47 = (*(&kernelContext_0)->kvTile_0)[_S168 + 120U];
        float _S199 = fma(pj_2, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S168 + 120U]), _S165);
        accLo_0[15U] = _S199;
        float _S200 = fma(pj_2, attnHi_0(vw_47), _S166);
        accHi_0[15U] = _S200;
        float pj_3 = (*(&kernelContext_0)->ps_0)[_S51];
        float _S201 = _S167 + (*(&kernelContext_0)->ps_0)[_S51];
        uint _S202 = 387U + kk_0;
        uint vw_48 = (*(&kernelContext_0)->kvTile_0)[_S202];
        float _S203 = fma((*(&kernelContext_0)->ps_0)[_S51], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202]), _S169);
        accLo_0[0U] = _S203;
        float _S204 = fma(pj_3, attnHi_0(vw_48), _S170);
        accHi_0[0U] = _S204;
        uint vw_49 = (*(&kernelContext_0)->kvTile_0)[_S202 + 8U];
        float _S205 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 8U]), _S171);
        accLo_0[1U] = _S205;
        float _S206 = fma(pj_3, attnHi_0(vw_49), _S172);
        accHi_0[1U] = _S206;
        uint vw_50 = (*(&kernelContext_0)->kvTile_0)[_S202 + 16U];
        float _S207 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 16U]), _S173);
        accLo_0[2U] = _S207;
        float _S208 = fma(pj_3, attnHi_0(vw_50), _S174);
        accHi_0[2U] = _S208;
        uint vw_51 = (*(&kernelContext_0)->kvTile_0)[_S202 + 24U];
        float _S209 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 24U]), _S175);
        accLo_0[3U] = _S209;
        float _S210 = fma(pj_3, attnHi_0(vw_51), _S176);
        accHi_0[3U] = _S210;
        uint vw_52 = (*(&kernelContext_0)->kvTile_0)[_S202 + 32U];
        float _S211 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 32U]), _S177);
        accLo_0[4U] = _S211;
        float _S212 = fma(pj_3, attnHi_0(vw_52), _S178);
        accHi_0[4U] = _S212;
        uint vw_53 = (*(&kernelContext_0)->kvTile_0)[_S202 + 40U];
        float _S213 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 40U]), _S179);
        accLo_0[5U] = _S213;
        float _S214 = fma(pj_3, attnHi_0(vw_53), _S180);
        accHi_0[5U] = _S214;
        uint vw_54 = (*(&kernelContext_0)->kvTile_0)[_S202 + 48U];
        float _S215 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 48U]), _S181);
        accLo_0[6U] = _S215;
        float _S216 = fma(pj_3, attnHi_0(vw_54), _S182);
        accHi_0[6U] = _S216;
        uint vw_55 = (*(&kernelContext_0)->kvTile_0)[_S202 + 56U];
        float _S217 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 56U]), _S183);
        accLo_0[7U] = _S217;
        float _S218 = fma(pj_3, attnHi_0(vw_55), _S184);
        accHi_0[7U] = _S218;
        uint vw_56 = (*(&kernelContext_0)->kvTile_0)[_S202 + 64U];
        float _S219 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 64U]), _S185);
        accLo_0[8U] = _S219;
        float _S220 = fma(pj_3, attnHi_0(vw_56), _S186);
        accHi_0[8U] = _S220;
        uint vw_57 = (*(&kernelContext_0)->kvTile_0)[_S202 + 72U];
        float _S221 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 72U]), _S187);
        accLo_0[9U] = _S221;
        float _S222 = fma(pj_3, attnHi_0(vw_57), _S188);
        accHi_0[9U] = _S222;
        uint vw_58 = (*(&kernelContext_0)->kvTile_0)[_S202 + 80U];
        float _S223 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 80U]), _S189);
        accLo_0[10U] = _S223;
        float _S224 = fma(pj_3, attnHi_0(vw_58), _S190);
        accHi_0[10U] = _S224;
        uint vw_59 = (*(&kernelContext_0)->kvTile_0)[_S202 + 88U];
        float _S225 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 88U]), _S191);
        accLo_0[11U] = _S225;
        float _S226 = fma(pj_3, attnHi_0(vw_59), _S192);
        accHi_0[11U] = _S226;
        uint vw_60 = (*(&kernelContext_0)->kvTile_0)[_S202 + 96U];
        float _S227 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 96U]), _S193);
        accLo_0[12U] = _S227;
        float _S228 = fma(pj_3, attnHi_0(vw_60), _S194);
        accHi_0[12U] = _S228;
        uint vw_61 = (*(&kernelContext_0)->kvTile_0)[_S202 + 104U];
        float _S229 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 104U]), _S195);
        accLo_0[13U] = _S229;
        float _S230 = fma(pj_3, attnHi_0(vw_61), _S196);
        accHi_0[13U] = _S230;
        uint vw_62 = (*(&kernelContext_0)->kvTile_0)[_S202 + 112U];
        float _S231 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 112U]), _S197);
        accLo_0[14U] = _S231;
        float _S232 = fma(pj_3, attnHi_0(vw_62), _S198);
        accHi_0[14U] = _S232;
        uint vw_63 = (*(&kernelContext_0)->kvTile_0)[_S202 + 120U];
        float _S233 = fma(pj_3, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S202 + 120U]), _S199);
        accLo_0[15U] = _S233;
        float _S234 = fma(pj_3, attnHi_0(vw_63), _S200);
        accHi_0[15U] = _S234;
        float pj_4 = (*(&kernelContext_0)->ps_0)[_S52];
        float _S235 = _S201 + (*(&kernelContext_0)->ps_0)[_S52];
        uint _S236 = 516U + kk_0;
        uint vw_64 = (*(&kernelContext_0)->kvTile_0)[_S236];
        float _S237 = fma((*(&kernelContext_0)->ps_0)[_S52], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236]), _S203);
        accLo_0[0U] = _S237;
        float _S238 = fma(pj_4, attnHi_0(vw_64), _S204);
        accHi_0[0U] = _S238;
        uint vw_65 = (*(&kernelContext_0)->kvTile_0)[_S236 + 8U];
        float _S239 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 8U]), _S205);
        accLo_0[1U] = _S239;
        float _S240 = fma(pj_4, attnHi_0(vw_65), _S206);
        accHi_0[1U] = _S240;
        uint vw_66 = (*(&kernelContext_0)->kvTile_0)[_S236 + 16U];
        float _S241 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 16U]), _S207);
        accLo_0[2U] = _S241;
        float _S242 = fma(pj_4, attnHi_0(vw_66), _S208);
        accHi_0[2U] = _S242;
        uint vw_67 = (*(&kernelContext_0)->kvTile_0)[_S236 + 24U];
        float _S243 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 24U]), _S209);
        accLo_0[3U] = _S243;
        float _S244 = fma(pj_4, attnHi_0(vw_67), _S210);
        accHi_0[3U] = _S244;
        uint vw_68 = (*(&kernelContext_0)->kvTile_0)[_S236 + 32U];
        float _S245 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 32U]), _S211);
        accLo_0[4U] = _S245;
        float _S246 = fma(pj_4, attnHi_0(vw_68), _S212);
        accHi_0[4U] = _S246;
        uint vw_69 = (*(&kernelContext_0)->kvTile_0)[_S236 + 40U];
        float _S247 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 40U]), _S213);
        accLo_0[5U] = _S247;
        float _S248 = fma(pj_4, attnHi_0(vw_69), _S214);
        accHi_0[5U] = _S248;
        uint vw_70 = (*(&kernelContext_0)->kvTile_0)[_S236 + 48U];
        float _S249 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 48U]), _S215);
        accLo_0[6U] = _S249;
        float _S250 = fma(pj_4, attnHi_0(vw_70), _S216);
        accHi_0[6U] = _S250;
        uint vw_71 = (*(&kernelContext_0)->kvTile_0)[_S236 + 56U];
        float _S251 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 56U]), _S217);
        accLo_0[7U] = _S251;
        float _S252 = fma(pj_4, attnHi_0(vw_71), _S218);
        accHi_0[7U] = _S252;
        uint vw_72 = (*(&kernelContext_0)->kvTile_0)[_S236 + 64U];
        float _S253 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 64U]), _S219);
        accLo_0[8U] = _S253;
        float _S254 = fma(pj_4, attnHi_0(vw_72), _S220);
        accHi_0[8U] = _S254;
        uint vw_73 = (*(&kernelContext_0)->kvTile_0)[_S236 + 72U];
        float _S255 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 72U]), _S221);
        accLo_0[9U] = _S255;
        float _S256 = fma(pj_4, attnHi_0(vw_73), _S222);
        accHi_0[9U] = _S256;
        uint vw_74 = (*(&kernelContext_0)->kvTile_0)[_S236 + 80U];
        float _S257 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 80U]), _S223);
        accLo_0[10U] = _S257;
        float _S258 = fma(pj_4, attnHi_0(vw_74), _S224);
        accHi_0[10U] = _S258;
        uint vw_75 = (*(&kernelContext_0)->kvTile_0)[_S236 + 88U];
        float _S259 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 88U]), _S225);
        accLo_0[11U] = _S259;
        float _S260 = fma(pj_4, attnHi_0(vw_75), _S226);
        accHi_0[11U] = _S260;
        uint vw_76 = (*(&kernelContext_0)->kvTile_0)[_S236 + 96U];
        float _S261 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 96U]), _S227);
        accLo_0[12U] = _S261;
        float _S262 = fma(pj_4, attnHi_0(vw_76), _S228);
        accHi_0[12U] = _S262;
        uint vw_77 = (*(&kernelContext_0)->kvTile_0)[_S236 + 104U];
        float _S263 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 104U]), _S229);
        accLo_0[13U] = _S263;
        float _S264 = fma(pj_4, attnHi_0(vw_77), _S230);
        accHi_0[13U] = _S264;
        uint vw_78 = (*(&kernelContext_0)->kvTile_0)[_S236 + 112U];
        float _S265 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 112U]), _S231);
        accLo_0[14U] = _S265;
        float _S266 = fma(pj_4, attnHi_0(vw_78), _S232);
        accHi_0[14U] = _S266;
        uint vw_79 = (*(&kernelContext_0)->kvTile_0)[_S236 + 120U];
        float _S267 = fma(pj_4, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S236 + 120U]), _S233);
        accLo_0[15U] = _S267;
        float _S268 = fma(pj_4, attnHi_0(vw_79), _S234);
        accHi_0[15U] = _S268;
        float pj_5 = (*(&kernelContext_0)->ps_0)[_S53];
        float _S269 = _S235 + (*(&kernelContext_0)->ps_0)[_S53];
        uint _S270 = 645U + kk_0;
        uint vw_80 = (*(&kernelContext_0)->kvTile_0)[_S270];
        float _S271 = fma((*(&kernelContext_0)->ps_0)[_S53], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270]), _S237);
        accLo_0[0U] = _S271;
        float _S272 = fma(pj_5, attnHi_0(vw_80), _S238);
        accHi_0[0U] = _S272;
        uint vw_81 = (*(&kernelContext_0)->kvTile_0)[_S270 + 8U];
        float _S273 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 8U]), _S239);
        accLo_0[1U] = _S273;
        float _S274 = fma(pj_5, attnHi_0(vw_81), _S240);
        accHi_0[1U] = _S274;
        uint vw_82 = (*(&kernelContext_0)->kvTile_0)[_S270 + 16U];
        float _S275 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 16U]), _S241);
        accLo_0[2U] = _S275;
        float _S276 = fma(pj_5, attnHi_0(vw_82), _S242);
        accHi_0[2U] = _S276;
        uint vw_83 = (*(&kernelContext_0)->kvTile_0)[_S270 + 24U];
        float _S277 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 24U]), _S243);
        accLo_0[3U] = _S277;
        float _S278 = fma(pj_5, attnHi_0(vw_83), _S244);
        accHi_0[3U] = _S278;
        uint vw_84 = (*(&kernelContext_0)->kvTile_0)[_S270 + 32U];
        float _S279 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 32U]), _S245);
        accLo_0[4U] = _S279;
        float _S280 = fma(pj_5, attnHi_0(vw_84), _S246);
        accHi_0[4U] = _S280;
        uint vw_85 = (*(&kernelContext_0)->kvTile_0)[_S270 + 40U];
        float _S281 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 40U]), _S247);
        accLo_0[5U] = _S281;
        float _S282 = fma(pj_5, attnHi_0(vw_85), _S248);
        accHi_0[5U] = _S282;
        uint vw_86 = (*(&kernelContext_0)->kvTile_0)[_S270 + 48U];
        float _S283 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 48U]), _S249);
        accLo_0[6U] = _S283;
        float _S284 = fma(pj_5, attnHi_0(vw_86), _S250);
        accHi_0[6U] = _S284;
        uint vw_87 = (*(&kernelContext_0)->kvTile_0)[_S270 + 56U];
        float _S285 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 56U]), _S251);
        accLo_0[7U] = _S285;
        float _S286 = fma(pj_5, attnHi_0(vw_87), _S252);
        accHi_0[7U] = _S286;
        uint vw_88 = (*(&kernelContext_0)->kvTile_0)[_S270 + 64U];
        float _S287 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 64U]), _S253);
        accLo_0[8U] = _S287;
        float _S288 = fma(pj_5, attnHi_0(vw_88), _S254);
        accHi_0[8U] = _S288;
        uint vw_89 = (*(&kernelContext_0)->kvTile_0)[_S270 + 72U];
        float _S289 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 72U]), _S255);
        accLo_0[9U] = _S289;
        float _S290 = fma(pj_5, attnHi_0(vw_89), _S256);
        accHi_0[9U] = _S290;
        uint vw_90 = (*(&kernelContext_0)->kvTile_0)[_S270 + 80U];
        float _S291 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 80U]), _S257);
        accLo_0[10U] = _S291;
        float _S292 = fma(pj_5, attnHi_0(vw_90), _S258);
        accHi_0[10U] = _S292;
        uint vw_91 = (*(&kernelContext_0)->kvTile_0)[_S270 + 88U];
        float _S293 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 88U]), _S259);
        accLo_0[11U] = _S293;
        float _S294 = fma(pj_5, attnHi_0(vw_91), _S260);
        accHi_0[11U] = _S294;
        uint vw_92 = (*(&kernelContext_0)->kvTile_0)[_S270 + 96U];
        float _S295 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 96U]), _S261);
        accLo_0[12U] = _S295;
        float _S296 = fma(pj_5, attnHi_0(vw_92), _S262);
        accHi_0[12U] = _S296;
        uint vw_93 = (*(&kernelContext_0)->kvTile_0)[_S270 + 104U];
        float _S297 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 104U]), _S263);
        accLo_0[13U] = _S297;
        float _S298 = fma(pj_5, attnHi_0(vw_93), _S264);
        accHi_0[13U] = _S298;
        uint vw_94 = (*(&kernelContext_0)->kvTile_0)[_S270 + 112U];
        float _S299 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 112U]), _S265);
        accLo_0[14U] = _S299;
        float _S300 = fma(pj_5, attnHi_0(vw_94), _S266);
        accHi_0[14U] = _S300;
        uint vw_95 = (*(&kernelContext_0)->kvTile_0)[_S270 + 120U];
        float _S301 = fma(pj_5, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S270 + 120U]), _S267);
        accLo_0[15U] = _S301;
        float _S302 = fma(pj_5, attnHi_0(vw_95), _S268);
        accHi_0[15U] = _S302;
        float pj_6 = (*(&kernelContext_0)->ps_0)[_S54];
        float _S303 = _S269 + (*(&kernelContext_0)->ps_0)[_S54];
        uint _S304 = 774U + kk_0;
        uint vw_96 = (*(&kernelContext_0)->kvTile_0)[_S304];
        float _S305 = fma((*(&kernelContext_0)->ps_0)[_S54], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304]), _S271);
        accLo_0[0U] = _S305;
        float _S306 = fma(pj_6, attnHi_0(vw_96), _S272);
        accHi_0[0U] = _S306;
        uint vw_97 = (*(&kernelContext_0)->kvTile_0)[_S304 + 8U];
        float _S307 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 8U]), _S273);
        accLo_0[1U] = _S307;
        float _S308 = fma(pj_6, attnHi_0(vw_97), _S274);
        accHi_0[1U] = _S308;
        uint vw_98 = (*(&kernelContext_0)->kvTile_0)[_S304 + 16U];
        float _S309 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 16U]), _S275);
        accLo_0[2U] = _S309;
        float _S310 = fma(pj_6, attnHi_0(vw_98), _S276);
        accHi_0[2U] = _S310;
        uint vw_99 = (*(&kernelContext_0)->kvTile_0)[_S304 + 24U];
        float _S311 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 24U]), _S277);
        accLo_0[3U] = _S311;
        float _S312 = fma(pj_6, attnHi_0(vw_99), _S278);
        accHi_0[3U] = _S312;
        uint vw_100 = (*(&kernelContext_0)->kvTile_0)[_S304 + 32U];
        float _S313 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 32U]), _S279);
        accLo_0[4U] = _S313;
        float _S314 = fma(pj_6, attnHi_0(vw_100), _S280);
        accHi_0[4U] = _S314;
        uint vw_101 = (*(&kernelContext_0)->kvTile_0)[_S304 + 40U];
        float _S315 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 40U]), _S281);
        accLo_0[5U] = _S315;
        float _S316 = fma(pj_6, attnHi_0(vw_101), _S282);
        accHi_0[5U] = _S316;
        uint vw_102 = (*(&kernelContext_0)->kvTile_0)[_S304 + 48U];
        float _S317 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 48U]), _S283);
        accLo_0[6U] = _S317;
        float _S318 = fma(pj_6, attnHi_0(vw_102), _S284);
        accHi_0[6U] = _S318;
        uint vw_103 = (*(&kernelContext_0)->kvTile_0)[_S304 + 56U];
        float _S319 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 56U]), _S285);
        accLo_0[7U] = _S319;
        float _S320 = fma(pj_6, attnHi_0(vw_103), _S286);
        accHi_0[7U] = _S320;
        uint vw_104 = (*(&kernelContext_0)->kvTile_0)[_S304 + 64U];
        float _S321 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 64U]), _S287);
        accLo_0[8U] = _S321;
        float _S322 = fma(pj_6, attnHi_0(vw_104), _S288);
        accHi_0[8U] = _S322;
        uint vw_105 = (*(&kernelContext_0)->kvTile_0)[_S304 + 72U];
        float _S323 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 72U]), _S289);
        accLo_0[9U] = _S323;
        float _S324 = fma(pj_6, attnHi_0(vw_105), _S290);
        accHi_0[9U] = _S324;
        uint vw_106 = (*(&kernelContext_0)->kvTile_0)[_S304 + 80U];
        float _S325 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 80U]), _S291);
        accLo_0[10U] = _S325;
        float _S326 = fma(pj_6, attnHi_0(vw_106), _S292);
        accHi_0[10U] = _S326;
        uint vw_107 = (*(&kernelContext_0)->kvTile_0)[_S304 + 88U];
        float _S327 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 88U]), _S293);
        accLo_0[11U] = _S327;
        float _S328 = fma(pj_6, attnHi_0(vw_107), _S294);
        accHi_0[11U] = _S328;
        uint vw_108 = (*(&kernelContext_0)->kvTile_0)[_S304 + 96U];
        float _S329 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 96U]), _S295);
        accLo_0[12U] = _S329;
        float _S330 = fma(pj_6, attnHi_0(vw_108), _S296);
        accHi_0[12U] = _S330;
        uint vw_109 = (*(&kernelContext_0)->kvTile_0)[_S304 + 104U];
        float _S331 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 104U]), _S297);
        accLo_0[13U] = _S331;
        float _S332 = fma(pj_6, attnHi_0(vw_109), _S298);
        accHi_0[13U] = _S332;
        uint vw_110 = (*(&kernelContext_0)->kvTile_0)[_S304 + 112U];
        float _S333 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 112U]), _S299);
        accLo_0[14U] = _S333;
        float _S334 = fma(pj_6, attnHi_0(vw_110), _S300);
        accHi_0[14U] = _S334;
        uint vw_111 = (*(&kernelContext_0)->kvTile_0)[_S304 + 120U];
        float _S335 = fma(pj_6, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S304 + 120U]), _S301);
        accLo_0[15U] = _S335;
        float _S336 = fma(pj_6, attnHi_0(vw_111), _S302);
        accHi_0[15U] = _S336;
        float pj_7 = (*(&kernelContext_0)->ps_0)[_S55];
        float _S337 = _S303 + (*(&kernelContext_0)->ps_0)[_S55];
        uint _S338 = 903U + kk_0;
        uint vw_112 = (*(&kernelContext_0)->kvTile_0)[_S338];
        float _S339 = fma((*(&kernelContext_0)->ps_0)[_S55], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338]), _S305);
        accLo_0[0U] = _S339;
        float _S340 = fma(pj_7, attnHi_0(vw_112), _S306);
        accHi_0[0U] = _S340;
        uint vw_113 = (*(&kernelContext_0)->kvTile_0)[_S338 + 8U];
        float _S341 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 8U]), _S307);
        accLo_0[1U] = _S341;
        float _S342 = fma(pj_7, attnHi_0(vw_113), _S308);
        accHi_0[1U] = _S342;
        uint vw_114 = (*(&kernelContext_0)->kvTile_0)[_S338 + 16U];
        float _S343 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 16U]), _S309);
        accLo_0[2U] = _S343;
        float _S344 = fma(pj_7, attnHi_0(vw_114), _S310);
        accHi_0[2U] = _S344;
        uint vw_115 = (*(&kernelContext_0)->kvTile_0)[_S338 + 24U];
        float _S345 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 24U]), _S311);
        accLo_0[3U] = _S345;
        float _S346 = fma(pj_7, attnHi_0(vw_115), _S312);
        accHi_0[3U] = _S346;
        uint vw_116 = (*(&kernelContext_0)->kvTile_0)[_S338 + 32U];
        float _S347 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 32U]), _S313);
        accLo_0[4U] = _S347;
        float _S348 = fma(pj_7, attnHi_0(vw_116), _S314);
        accHi_0[4U] = _S348;
        uint vw_117 = (*(&kernelContext_0)->kvTile_0)[_S338 + 40U];
        float _S349 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 40U]), _S315);
        accLo_0[5U] = _S349;
        float _S350 = fma(pj_7, attnHi_0(vw_117), _S316);
        accHi_0[5U] = _S350;
        uint vw_118 = (*(&kernelContext_0)->kvTile_0)[_S338 + 48U];
        float _S351 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 48U]), _S317);
        accLo_0[6U] = _S351;
        float _S352 = fma(pj_7, attnHi_0(vw_118), _S318);
        accHi_0[6U] = _S352;
        uint vw_119 = (*(&kernelContext_0)->kvTile_0)[_S338 + 56U];
        float _S353 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 56U]), _S319);
        accLo_0[7U] = _S353;
        float _S354 = fma(pj_7, attnHi_0(vw_119), _S320);
        accHi_0[7U] = _S354;
        uint vw_120 = (*(&kernelContext_0)->kvTile_0)[_S338 + 64U];
        float _S355 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 64U]), _S321);
        accLo_0[8U] = _S355;
        float _S356 = fma(pj_7, attnHi_0(vw_120), _S322);
        accHi_0[8U] = _S356;
        uint vw_121 = (*(&kernelContext_0)->kvTile_0)[_S338 + 72U];
        float _S357 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 72U]), _S323);
        accLo_0[9U] = _S357;
        float _S358 = fma(pj_7, attnHi_0(vw_121), _S324);
        accHi_0[9U] = _S358;
        uint vw_122 = (*(&kernelContext_0)->kvTile_0)[_S338 + 80U];
        float _S359 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 80U]), _S325);
        accLo_0[10U] = _S359;
        float _S360 = fma(pj_7, attnHi_0(vw_122), _S326);
        accHi_0[10U] = _S360;
        uint vw_123 = (*(&kernelContext_0)->kvTile_0)[_S338 + 88U];
        float _S361 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 88U]), _S327);
        accLo_0[11U] = _S361;
        float _S362 = fma(pj_7, attnHi_0(vw_123), _S328);
        accHi_0[11U] = _S362;
        uint vw_124 = (*(&kernelContext_0)->kvTile_0)[_S338 + 96U];
        float _S363 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 96U]), _S329);
        accLo_0[12U] = _S363;
        float _S364 = fma(pj_7, attnHi_0(vw_124), _S330);
        accHi_0[12U] = _S364;
        uint vw_125 = (*(&kernelContext_0)->kvTile_0)[_S338 + 104U];
        float _S365 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 104U]), _S331);
        accLo_0[13U] = _S365;
        float _S366 = fma(pj_7, attnHi_0(vw_125), _S332);
        accHi_0[13U] = _S366;
        uint vw_126 = (*(&kernelContext_0)->kvTile_0)[_S338 + 112U];
        float _S367 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 112U]), _S333);
        accLo_0[14U] = _S367;
        float _S368 = fma(pj_7, attnHi_0(vw_126), _S334);
        accHi_0[14U] = _S368;
        uint vw_127 = (*(&kernelContext_0)->kvTile_0)[_S338 + 120U];
        float _S369 = fma(pj_7, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S338 + 120U]), _S335);
        accLo_0[15U] = _S369;
        float _S370 = fma(pj_7, attnHi_0(vw_127), _S336);
        accHi_0[15U] = _S370;
        float pj_8 = (*(&kernelContext_0)->ps_0)[_S56];
        float _S371 = _S337 + (*(&kernelContext_0)->ps_0)[_S56];
        uint _S372 = 1032U + kk_0;
        uint vw_128 = (*(&kernelContext_0)->kvTile_0)[_S372];
        float _S373 = fma((*(&kernelContext_0)->ps_0)[_S56], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372]), _S339);
        accLo_0[0U] = _S373;
        float _S374 = fma(pj_8, attnHi_0(vw_128), _S340);
        accHi_0[0U] = _S374;
        uint vw_129 = (*(&kernelContext_0)->kvTile_0)[_S372 + 8U];
        float _S375 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 8U]), _S341);
        accLo_0[1U] = _S375;
        float _S376 = fma(pj_8, attnHi_0(vw_129), _S342);
        accHi_0[1U] = _S376;
        uint vw_130 = (*(&kernelContext_0)->kvTile_0)[_S372 + 16U];
        float _S377 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 16U]), _S343);
        accLo_0[2U] = _S377;
        float _S378 = fma(pj_8, attnHi_0(vw_130), _S344);
        accHi_0[2U] = _S378;
        uint vw_131 = (*(&kernelContext_0)->kvTile_0)[_S372 + 24U];
        float _S379 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 24U]), _S345);
        accLo_0[3U] = _S379;
        float _S380 = fma(pj_8, attnHi_0(vw_131), _S346);
        accHi_0[3U] = _S380;
        uint vw_132 = (*(&kernelContext_0)->kvTile_0)[_S372 + 32U];
        float _S381 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 32U]), _S347);
        accLo_0[4U] = _S381;
        float _S382 = fma(pj_8, attnHi_0(vw_132), _S348);
        accHi_0[4U] = _S382;
        uint vw_133 = (*(&kernelContext_0)->kvTile_0)[_S372 + 40U];
        float _S383 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 40U]), _S349);
        accLo_0[5U] = _S383;
        float _S384 = fma(pj_8, attnHi_0(vw_133), _S350);
        accHi_0[5U] = _S384;
        uint vw_134 = (*(&kernelContext_0)->kvTile_0)[_S372 + 48U];
        float _S385 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 48U]), _S351);
        accLo_0[6U] = _S385;
        float _S386 = fma(pj_8, attnHi_0(vw_134), _S352);
        accHi_0[6U] = _S386;
        uint vw_135 = (*(&kernelContext_0)->kvTile_0)[_S372 + 56U];
        float _S387 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 56U]), _S353);
        accLo_0[7U] = _S387;
        float _S388 = fma(pj_8, attnHi_0(vw_135), _S354);
        accHi_0[7U] = _S388;
        uint vw_136 = (*(&kernelContext_0)->kvTile_0)[_S372 + 64U];
        float _S389 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 64U]), _S355);
        accLo_0[8U] = _S389;
        float _S390 = fma(pj_8, attnHi_0(vw_136), _S356);
        accHi_0[8U] = _S390;
        uint vw_137 = (*(&kernelContext_0)->kvTile_0)[_S372 + 72U];
        float _S391 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 72U]), _S357);
        accLo_0[9U] = _S391;
        float _S392 = fma(pj_8, attnHi_0(vw_137), _S358);
        accHi_0[9U] = _S392;
        uint vw_138 = (*(&kernelContext_0)->kvTile_0)[_S372 + 80U];
        float _S393 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 80U]), _S359);
        accLo_0[10U] = _S393;
        float _S394 = fma(pj_8, attnHi_0(vw_138), _S360);
        accHi_0[10U] = _S394;
        uint vw_139 = (*(&kernelContext_0)->kvTile_0)[_S372 + 88U];
        float _S395 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 88U]), _S361);
        accLo_0[11U] = _S395;
        float _S396 = fma(pj_8, attnHi_0(vw_139), _S362);
        accHi_0[11U] = _S396;
        uint vw_140 = (*(&kernelContext_0)->kvTile_0)[_S372 + 96U];
        float _S397 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 96U]), _S363);
        accLo_0[12U] = _S397;
        float _S398 = fma(pj_8, attnHi_0(vw_140), _S364);
        accHi_0[12U] = _S398;
        uint vw_141 = (*(&kernelContext_0)->kvTile_0)[_S372 + 104U];
        float _S399 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 104U]), _S365);
        accLo_0[13U] = _S399;
        float _S400 = fma(pj_8, attnHi_0(vw_141), _S366);
        accHi_0[13U] = _S400;
        uint vw_142 = (*(&kernelContext_0)->kvTile_0)[_S372 + 112U];
        float _S401 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 112U]), _S367);
        accLo_0[14U] = _S401;
        float _S402 = fma(pj_8, attnHi_0(vw_142), _S368);
        accHi_0[14U] = _S402;
        uint vw_143 = (*(&kernelContext_0)->kvTile_0)[_S372 + 120U];
        float _S403 = fma(pj_8, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S372 + 120U]), _S369);
        accLo_0[15U] = _S403;
        float _S404 = fma(pj_8, attnHi_0(vw_143), _S370);
        accHi_0[15U] = _S404;
        float pj_9 = (*(&kernelContext_0)->ps_0)[_S57];
        float _S405 = _S371 + (*(&kernelContext_0)->ps_0)[_S57];
        uint _S406 = 1161U + kk_0;
        uint vw_144 = (*(&kernelContext_0)->kvTile_0)[_S406];
        float _S407 = fma((*(&kernelContext_0)->ps_0)[_S57], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406]), _S373);
        accLo_0[0U] = _S407;
        float _S408 = fma(pj_9, attnHi_0(vw_144), _S374);
        accHi_0[0U] = _S408;
        uint vw_145 = (*(&kernelContext_0)->kvTile_0)[_S406 + 8U];
        float _S409 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 8U]), _S375);
        accLo_0[1U] = _S409;
        float _S410 = fma(pj_9, attnHi_0(vw_145), _S376);
        accHi_0[1U] = _S410;
        uint vw_146 = (*(&kernelContext_0)->kvTile_0)[_S406 + 16U];
        float _S411 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 16U]), _S377);
        accLo_0[2U] = _S411;
        float _S412 = fma(pj_9, attnHi_0(vw_146), _S378);
        accHi_0[2U] = _S412;
        uint vw_147 = (*(&kernelContext_0)->kvTile_0)[_S406 + 24U];
        float _S413 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 24U]), _S379);
        accLo_0[3U] = _S413;
        float _S414 = fma(pj_9, attnHi_0(vw_147), _S380);
        accHi_0[3U] = _S414;
        uint vw_148 = (*(&kernelContext_0)->kvTile_0)[_S406 + 32U];
        float _S415 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 32U]), _S381);
        accLo_0[4U] = _S415;
        float _S416 = fma(pj_9, attnHi_0(vw_148), _S382);
        accHi_0[4U] = _S416;
        uint vw_149 = (*(&kernelContext_0)->kvTile_0)[_S406 + 40U];
        float _S417 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 40U]), _S383);
        accLo_0[5U] = _S417;
        float _S418 = fma(pj_9, attnHi_0(vw_149), _S384);
        accHi_0[5U] = _S418;
        uint vw_150 = (*(&kernelContext_0)->kvTile_0)[_S406 + 48U];
        float _S419 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 48U]), _S385);
        accLo_0[6U] = _S419;
        float _S420 = fma(pj_9, attnHi_0(vw_150), _S386);
        accHi_0[6U] = _S420;
        uint vw_151 = (*(&kernelContext_0)->kvTile_0)[_S406 + 56U];
        float _S421 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 56U]), _S387);
        accLo_0[7U] = _S421;
        float _S422 = fma(pj_9, attnHi_0(vw_151), _S388);
        accHi_0[7U] = _S422;
        uint vw_152 = (*(&kernelContext_0)->kvTile_0)[_S406 + 64U];
        float _S423 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 64U]), _S389);
        accLo_0[8U] = _S423;
        float _S424 = fma(pj_9, attnHi_0(vw_152), _S390);
        accHi_0[8U] = _S424;
        uint vw_153 = (*(&kernelContext_0)->kvTile_0)[_S406 + 72U];
        float _S425 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 72U]), _S391);
        accLo_0[9U] = _S425;
        float _S426 = fma(pj_9, attnHi_0(vw_153), _S392);
        accHi_0[9U] = _S426;
        uint vw_154 = (*(&kernelContext_0)->kvTile_0)[_S406 + 80U];
        float _S427 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 80U]), _S393);
        accLo_0[10U] = _S427;
        float _S428 = fma(pj_9, attnHi_0(vw_154), _S394);
        accHi_0[10U] = _S428;
        uint vw_155 = (*(&kernelContext_0)->kvTile_0)[_S406 + 88U];
        float _S429 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 88U]), _S395);
        accLo_0[11U] = _S429;
        float _S430 = fma(pj_9, attnHi_0(vw_155), _S396);
        accHi_0[11U] = _S430;
        uint vw_156 = (*(&kernelContext_0)->kvTile_0)[_S406 + 96U];
        float _S431 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 96U]), _S397);
        accLo_0[12U] = _S431;
        float _S432 = fma(pj_9, attnHi_0(vw_156), _S398);
        accHi_0[12U] = _S432;
        uint vw_157 = (*(&kernelContext_0)->kvTile_0)[_S406 + 104U];
        float _S433 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 104U]), _S399);
        accLo_0[13U] = _S433;
        float _S434 = fma(pj_9, attnHi_0(vw_157), _S400);
        accHi_0[13U] = _S434;
        uint vw_158 = (*(&kernelContext_0)->kvTile_0)[_S406 + 112U];
        float _S435 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 112U]), _S401);
        accLo_0[14U] = _S435;
        float _S436 = fma(pj_9, attnHi_0(vw_158), _S402);
        accHi_0[14U] = _S436;
        uint vw_159 = (*(&kernelContext_0)->kvTile_0)[_S406 + 120U];
        float _S437 = fma(pj_9, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S406 + 120U]), _S403);
        accLo_0[15U] = _S437;
        float _S438 = fma(pj_9, attnHi_0(vw_159), _S404);
        accHi_0[15U] = _S438;
        float pj_10 = (*(&kernelContext_0)->ps_0)[_S58];
        float _S439 = _S405 + (*(&kernelContext_0)->ps_0)[_S58];
        uint _S440 = 1290U + kk_0;
        uint vw_160 = (*(&kernelContext_0)->kvTile_0)[_S440];
        float _S441 = fma((*(&kernelContext_0)->ps_0)[_S58], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440]), _S407);
        accLo_0[0U] = _S441;
        float _S442 = fma(pj_10, attnHi_0(vw_160), _S408);
        accHi_0[0U] = _S442;
        uint vw_161 = (*(&kernelContext_0)->kvTile_0)[_S440 + 8U];
        float _S443 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 8U]), _S409);
        accLo_0[1U] = _S443;
        float _S444 = fma(pj_10, attnHi_0(vw_161), _S410);
        accHi_0[1U] = _S444;
        uint vw_162 = (*(&kernelContext_0)->kvTile_0)[_S440 + 16U];
        float _S445 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 16U]), _S411);
        accLo_0[2U] = _S445;
        float _S446 = fma(pj_10, attnHi_0(vw_162), _S412);
        accHi_0[2U] = _S446;
        uint vw_163 = (*(&kernelContext_0)->kvTile_0)[_S440 + 24U];
        float _S447 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 24U]), _S413);
        accLo_0[3U] = _S447;
        float _S448 = fma(pj_10, attnHi_0(vw_163), _S414);
        accHi_0[3U] = _S448;
        uint vw_164 = (*(&kernelContext_0)->kvTile_0)[_S440 + 32U];
        float _S449 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 32U]), _S415);
        accLo_0[4U] = _S449;
        float _S450 = fma(pj_10, attnHi_0(vw_164), _S416);
        accHi_0[4U] = _S450;
        uint vw_165 = (*(&kernelContext_0)->kvTile_0)[_S440 + 40U];
        float _S451 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 40U]), _S417);
        accLo_0[5U] = _S451;
        float _S452 = fma(pj_10, attnHi_0(vw_165), _S418);
        accHi_0[5U] = _S452;
        uint vw_166 = (*(&kernelContext_0)->kvTile_0)[_S440 + 48U];
        float _S453 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 48U]), _S419);
        accLo_0[6U] = _S453;
        float _S454 = fma(pj_10, attnHi_0(vw_166), _S420);
        accHi_0[6U] = _S454;
        uint vw_167 = (*(&kernelContext_0)->kvTile_0)[_S440 + 56U];
        float _S455 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 56U]), _S421);
        accLo_0[7U] = _S455;
        float _S456 = fma(pj_10, attnHi_0(vw_167), _S422);
        accHi_0[7U] = _S456;
        uint vw_168 = (*(&kernelContext_0)->kvTile_0)[_S440 + 64U];
        float _S457 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 64U]), _S423);
        accLo_0[8U] = _S457;
        float _S458 = fma(pj_10, attnHi_0(vw_168), _S424);
        accHi_0[8U] = _S458;
        uint vw_169 = (*(&kernelContext_0)->kvTile_0)[_S440 + 72U];
        float _S459 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 72U]), _S425);
        accLo_0[9U] = _S459;
        float _S460 = fma(pj_10, attnHi_0(vw_169), _S426);
        accHi_0[9U] = _S460;
        uint vw_170 = (*(&kernelContext_0)->kvTile_0)[_S440 + 80U];
        float _S461 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 80U]), _S427);
        accLo_0[10U] = _S461;
        float _S462 = fma(pj_10, attnHi_0(vw_170), _S428);
        accHi_0[10U] = _S462;
        uint vw_171 = (*(&kernelContext_0)->kvTile_0)[_S440 + 88U];
        float _S463 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 88U]), _S429);
        accLo_0[11U] = _S463;
        float _S464 = fma(pj_10, attnHi_0(vw_171), _S430);
        accHi_0[11U] = _S464;
        uint vw_172 = (*(&kernelContext_0)->kvTile_0)[_S440 + 96U];
        float _S465 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 96U]), _S431);
        accLo_0[12U] = _S465;
        float _S466 = fma(pj_10, attnHi_0(vw_172), _S432);
        accHi_0[12U] = _S466;
        uint vw_173 = (*(&kernelContext_0)->kvTile_0)[_S440 + 104U];
        float _S467 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 104U]), _S433);
        accLo_0[13U] = _S467;
        float _S468 = fma(pj_10, attnHi_0(vw_173), _S434);
        accHi_0[13U] = _S468;
        uint vw_174 = (*(&kernelContext_0)->kvTile_0)[_S440 + 112U];
        float _S469 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 112U]), _S435);
        accLo_0[14U] = _S469;
        float _S470 = fma(pj_10, attnHi_0(vw_174), _S436);
        accHi_0[14U] = _S470;
        uint vw_175 = (*(&kernelContext_0)->kvTile_0)[_S440 + 120U];
        float _S471 = fma(pj_10, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S440 + 120U]), _S437);
        accLo_0[15U] = _S471;
        float _S472 = fma(pj_10, attnHi_0(vw_175), _S438);
        accHi_0[15U] = _S472;
        float pj_11 = (*(&kernelContext_0)->ps_0)[_S59];
        float _S473 = _S439 + (*(&kernelContext_0)->ps_0)[_S59];
        uint _S474 = 1419U + kk_0;
        uint vw_176 = (*(&kernelContext_0)->kvTile_0)[_S474];
        float _S475 = fma((*(&kernelContext_0)->ps_0)[_S59], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474]), _S441);
        accLo_0[0U] = _S475;
        float _S476 = fma(pj_11, attnHi_0(vw_176), _S442);
        accHi_0[0U] = _S476;
        uint vw_177 = (*(&kernelContext_0)->kvTile_0)[_S474 + 8U];
        float _S477 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 8U]), _S443);
        accLo_0[1U] = _S477;
        float _S478 = fma(pj_11, attnHi_0(vw_177), _S444);
        accHi_0[1U] = _S478;
        uint vw_178 = (*(&kernelContext_0)->kvTile_0)[_S474 + 16U];
        float _S479 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 16U]), _S445);
        accLo_0[2U] = _S479;
        float _S480 = fma(pj_11, attnHi_0(vw_178), _S446);
        accHi_0[2U] = _S480;
        uint vw_179 = (*(&kernelContext_0)->kvTile_0)[_S474 + 24U];
        float _S481 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 24U]), _S447);
        accLo_0[3U] = _S481;
        float _S482 = fma(pj_11, attnHi_0(vw_179), _S448);
        accHi_0[3U] = _S482;
        uint vw_180 = (*(&kernelContext_0)->kvTile_0)[_S474 + 32U];
        float _S483 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 32U]), _S449);
        accLo_0[4U] = _S483;
        float _S484 = fma(pj_11, attnHi_0(vw_180), _S450);
        accHi_0[4U] = _S484;
        uint vw_181 = (*(&kernelContext_0)->kvTile_0)[_S474 + 40U];
        float _S485 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 40U]), _S451);
        accLo_0[5U] = _S485;
        float _S486 = fma(pj_11, attnHi_0(vw_181), _S452);
        accHi_0[5U] = _S486;
        uint vw_182 = (*(&kernelContext_0)->kvTile_0)[_S474 + 48U];
        float _S487 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 48U]), _S453);
        accLo_0[6U] = _S487;
        float _S488 = fma(pj_11, attnHi_0(vw_182), _S454);
        accHi_0[6U] = _S488;
        uint vw_183 = (*(&kernelContext_0)->kvTile_0)[_S474 + 56U];
        float _S489 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 56U]), _S455);
        accLo_0[7U] = _S489;
        float _S490 = fma(pj_11, attnHi_0(vw_183), _S456);
        accHi_0[7U] = _S490;
        uint vw_184 = (*(&kernelContext_0)->kvTile_0)[_S474 + 64U];
        float _S491 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 64U]), _S457);
        accLo_0[8U] = _S491;
        float _S492 = fma(pj_11, attnHi_0(vw_184), _S458);
        accHi_0[8U] = _S492;
        uint vw_185 = (*(&kernelContext_0)->kvTile_0)[_S474 + 72U];
        float _S493 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 72U]), _S459);
        accLo_0[9U] = _S493;
        float _S494 = fma(pj_11, attnHi_0(vw_185), _S460);
        accHi_0[9U] = _S494;
        uint vw_186 = (*(&kernelContext_0)->kvTile_0)[_S474 + 80U];
        float _S495 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 80U]), _S461);
        accLo_0[10U] = _S495;
        float _S496 = fma(pj_11, attnHi_0(vw_186), _S462);
        accHi_0[10U] = _S496;
        uint vw_187 = (*(&kernelContext_0)->kvTile_0)[_S474 + 88U];
        float _S497 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 88U]), _S463);
        accLo_0[11U] = _S497;
        float _S498 = fma(pj_11, attnHi_0(vw_187), _S464);
        accHi_0[11U] = _S498;
        uint vw_188 = (*(&kernelContext_0)->kvTile_0)[_S474 + 96U];
        float _S499 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 96U]), _S465);
        accLo_0[12U] = _S499;
        float _S500 = fma(pj_11, attnHi_0(vw_188), _S466);
        accHi_0[12U] = _S500;
        uint vw_189 = (*(&kernelContext_0)->kvTile_0)[_S474 + 104U];
        float _S501 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 104U]), _S467);
        accLo_0[13U] = _S501;
        float _S502 = fma(pj_11, attnHi_0(vw_189), _S468);
        accHi_0[13U] = _S502;
        uint vw_190 = (*(&kernelContext_0)->kvTile_0)[_S474 + 112U];
        float _S503 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 112U]), _S469);
        accLo_0[14U] = _S503;
        float _S504 = fma(pj_11, attnHi_0(vw_190), _S470);
        accHi_0[14U] = _S504;
        uint vw_191 = (*(&kernelContext_0)->kvTile_0)[_S474 + 120U];
        float _S505 = fma(pj_11, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S474 + 120U]), _S471);
        accLo_0[15U] = _S505;
        float _S506 = fma(pj_11, attnHi_0(vw_191), _S472);
        accHi_0[15U] = _S506;
        float pj_12 = (*(&kernelContext_0)->ps_0)[_S60];
        float _S507 = _S473 + (*(&kernelContext_0)->ps_0)[_S60];
        uint _S508 = 1548U + kk_0;
        uint vw_192 = (*(&kernelContext_0)->kvTile_0)[_S508];
        float _S509 = fma((*(&kernelContext_0)->ps_0)[_S60], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508]), _S475);
        accLo_0[0U] = _S509;
        float _S510 = fma(pj_12, attnHi_0(vw_192), _S476);
        accHi_0[0U] = _S510;
        uint vw_193 = (*(&kernelContext_0)->kvTile_0)[_S508 + 8U];
        float _S511 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 8U]), _S477);
        accLo_0[1U] = _S511;
        float _S512 = fma(pj_12, attnHi_0(vw_193), _S478);
        accHi_0[1U] = _S512;
        uint vw_194 = (*(&kernelContext_0)->kvTile_0)[_S508 + 16U];
        float _S513 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 16U]), _S479);
        accLo_0[2U] = _S513;
        float _S514 = fma(pj_12, attnHi_0(vw_194), _S480);
        accHi_0[2U] = _S514;
        uint vw_195 = (*(&kernelContext_0)->kvTile_0)[_S508 + 24U];
        float _S515 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 24U]), _S481);
        accLo_0[3U] = _S515;
        float _S516 = fma(pj_12, attnHi_0(vw_195), _S482);
        accHi_0[3U] = _S516;
        uint vw_196 = (*(&kernelContext_0)->kvTile_0)[_S508 + 32U];
        float _S517 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 32U]), _S483);
        accLo_0[4U] = _S517;
        float _S518 = fma(pj_12, attnHi_0(vw_196), _S484);
        accHi_0[4U] = _S518;
        uint vw_197 = (*(&kernelContext_0)->kvTile_0)[_S508 + 40U];
        float _S519 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 40U]), _S485);
        accLo_0[5U] = _S519;
        float _S520 = fma(pj_12, attnHi_0(vw_197), _S486);
        accHi_0[5U] = _S520;
        uint vw_198 = (*(&kernelContext_0)->kvTile_0)[_S508 + 48U];
        float _S521 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 48U]), _S487);
        accLo_0[6U] = _S521;
        float _S522 = fma(pj_12, attnHi_0(vw_198), _S488);
        accHi_0[6U] = _S522;
        uint vw_199 = (*(&kernelContext_0)->kvTile_0)[_S508 + 56U];
        float _S523 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 56U]), _S489);
        accLo_0[7U] = _S523;
        float _S524 = fma(pj_12, attnHi_0(vw_199), _S490);
        accHi_0[7U] = _S524;
        uint vw_200 = (*(&kernelContext_0)->kvTile_0)[_S508 + 64U];
        float _S525 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 64U]), _S491);
        accLo_0[8U] = _S525;
        float _S526 = fma(pj_12, attnHi_0(vw_200), _S492);
        accHi_0[8U] = _S526;
        uint vw_201 = (*(&kernelContext_0)->kvTile_0)[_S508 + 72U];
        float _S527 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 72U]), _S493);
        accLo_0[9U] = _S527;
        float _S528 = fma(pj_12, attnHi_0(vw_201), _S494);
        accHi_0[9U] = _S528;
        uint vw_202 = (*(&kernelContext_0)->kvTile_0)[_S508 + 80U];
        float _S529 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 80U]), _S495);
        accLo_0[10U] = _S529;
        float _S530 = fma(pj_12, attnHi_0(vw_202), _S496);
        accHi_0[10U] = _S530;
        uint vw_203 = (*(&kernelContext_0)->kvTile_0)[_S508 + 88U];
        float _S531 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 88U]), _S497);
        accLo_0[11U] = _S531;
        float _S532 = fma(pj_12, attnHi_0(vw_203), _S498);
        accHi_0[11U] = _S532;
        uint vw_204 = (*(&kernelContext_0)->kvTile_0)[_S508 + 96U];
        float _S533 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 96U]), _S499);
        accLo_0[12U] = _S533;
        float _S534 = fma(pj_12, attnHi_0(vw_204), _S500);
        accHi_0[12U] = _S534;
        uint vw_205 = (*(&kernelContext_0)->kvTile_0)[_S508 + 104U];
        float _S535 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 104U]), _S501);
        accLo_0[13U] = _S535;
        float _S536 = fma(pj_12, attnHi_0(vw_205), _S502);
        accHi_0[13U] = _S536;
        uint vw_206 = (*(&kernelContext_0)->kvTile_0)[_S508 + 112U];
        float _S537 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 112U]), _S503);
        accLo_0[14U] = _S537;
        float _S538 = fma(pj_12, attnHi_0(vw_206), _S504);
        accHi_0[14U] = _S538;
        uint vw_207 = (*(&kernelContext_0)->kvTile_0)[_S508 + 120U];
        float _S539 = fma(pj_12, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S508 + 120U]), _S505);
        accLo_0[15U] = _S539;
        float _S540 = fma(pj_12, attnHi_0(vw_207), _S506);
        accHi_0[15U] = _S540;
        float pj_13 = (*(&kernelContext_0)->ps_0)[_S61];
        float _S541 = _S507 + (*(&kernelContext_0)->ps_0)[_S61];
        uint _S542 = 1677U + kk_0;
        uint vw_208 = (*(&kernelContext_0)->kvTile_0)[_S542];
        float _S543 = fma((*(&kernelContext_0)->ps_0)[_S61], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542]), _S509);
        accLo_0[0U] = _S543;
        float _S544 = fma(pj_13, attnHi_0(vw_208), _S510);
        accHi_0[0U] = _S544;
        uint vw_209 = (*(&kernelContext_0)->kvTile_0)[_S542 + 8U];
        float _S545 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 8U]), _S511);
        accLo_0[1U] = _S545;
        float _S546 = fma(pj_13, attnHi_0(vw_209), _S512);
        accHi_0[1U] = _S546;
        uint vw_210 = (*(&kernelContext_0)->kvTile_0)[_S542 + 16U];
        float _S547 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 16U]), _S513);
        accLo_0[2U] = _S547;
        float _S548 = fma(pj_13, attnHi_0(vw_210), _S514);
        accHi_0[2U] = _S548;
        uint vw_211 = (*(&kernelContext_0)->kvTile_0)[_S542 + 24U];
        float _S549 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 24U]), _S515);
        accLo_0[3U] = _S549;
        float _S550 = fma(pj_13, attnHi_0(vw_211), _S516);
        accHi_0[3U] = _S550;
        uint vw_212 = (*(&kernelContext_0)->kvTile_0)[_S542 + 32U];
        float _S551 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 32U]), _S517);
        accLo_0[4U] = _S551;
        float _S552 = fma(pj_13, attnHi_0(vw_212), _S518);
        accHi_0[4U] = _S552;
        uint vw_213 = (*(&kernelContext_0)->kvTile_0)[_S542 + 40U];
        float _S553 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 40U]), _S519);
        accLo_0[5U] = _S553;
        float _S554 = fma(pj_13, attnHi_0(vw_213), _S520);
        accHi_0[5U] = _S554;
        uint vw_214 = (*(&kernelContext_0)->kvTile_0)[_S542 + 48U];
        float _S555 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 48U]), _S521);
        accLo_0[6U] = _S555;
        float _S556 = fma(pj_13, attnHi_0(vw_214), _S522);
        accHi_0[6U] = _S556;
        uint vw_215 = (*(&kernelContext_0)->kvTile_0)[_S542 + 56U];
        float _S557 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 56U]), _S523);
        accLo_0[7U] = _S557;
        float _S558 = fma(pj_13, attnHi_0(vw_215), _S524);
        accHi_0[7U] = _S558;
        uint vw_216 = (*(&kernelContext_0)->kvTile_0)[_S542 + 64U];
        float _S559 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 64U]), _S525);
        accLo_0[8U] = _S559;
        float _S560 = fma(pj_13, attnHi_0(vw_216), _S526);
        accHi_0[8U] = _S560;
        uint vw_217 = (*(&kernelContext_0)->kvTile_0)[_S542 + 72U];
        float _S561 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 72U]), _S527);
        accLo_0[9U] = _S561;
        float _S562 = fma(pj_13, attnHi_0(vw_217), _S528);
        accHi_0[9U] = _S562;
        uint vw_218 = (*(&kernelContext_0)->kvTile_0)[_S542 + 80U];
        float _S563 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 80U]), _S529);
        accLo_0[10U] = _S563;
        float _S564 = fma(pj_13, attnHi_0(vw_218), _S530);
        accHi_0[10U] = _S564;
        uint vw_219 = (*(&kernelContext_0)->kvTile_0)[_S542 + 88U];
        float _S565 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 88U]), _S531);
        accLo_0[11U] = _S565;
        float _S566 = fma(pj_13, attnHi_0(vw_219), _S532);
        accHi_0[11U] = _S566;
        uint vw_220 = (*(&kernelContext_0)->kvTile_0)[_S542 + 96U];
        float _S567 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 96U]), _S533);
        accLo_0[12U] = _S567;
        float _S568 = fma(pj_13, attnHi_0(vw_220), _S534);
        accHi_0[12U] = _S568;
        uint vw_221 = (*(&kernelContext_0)->kvTile_0)[_S542 + 104U];
        float _S569 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 104U]), _S535);
        accLo_0[13U] = _S569;
        float _S570 = fma(pj_13, attnHi_0(vw_221), _S536);
        accHi_0[13U] = _S570;
        uint vw_222 = (*(&kernelContext_0)->kvTile_0)[_S542 + 112U];
        float _S571 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 112U]), _S537);
        accLo_0[14U] = _S571;
        float _S572 = fma(pj_13, attnHi_0(vw_222), _S538);
        accHi_0[14U] = _S572;
        uint vw_223 = (*(&kernelContext_0)->kvTile_0)[_S542 + 120U];
        float _S573 = fma(pj_13, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S542 + 120U]), _S539);
        accLo_0[15U] = _S573;
        float _S574 = fma(pj_13, attnHi_0(vw_223), _S540);
        accHi_0[15U] = _S574;
        float pj_14 = (*(&kernelContext_0)->ps_0)[_S62];
        float _S575 = _S541 + (*(&kernelContext_0)->ps_0)[_S62];
        uint _S576 = 1806U + kk_0;
        uint vw_224 = (*(&kernelContext_0)->kvTile_0)[_S576];
        float _S577 = fma((*(&kernelContext_0)->ps_0)[_S62], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576]), _S543);
        accLo_0[0U] = _S577;
        float _S578 = fma(pj_14, attnHi_0(vw_224), _S544);
        accHi_0[0U] = _S578;
        uint vw_225 = (*(&kernelContext_0)->kvTile_0)[_S576 + 8U];
        float _S579 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 8U]), _S545);
        accLo_0[1U] = _S579;
        float _S580 = fma(pj_14, attnHi_0(vw_225), _S546);
        accHi_0[1U] = _S580;
        uint vw_226 = (*(&kernelContext_0)->kvTile_0)[_S576 + 16U];
        float _S581 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 16U]), _S547);
        accLo_0[2U] = _S581;
        float _S582 = fma(pj_14, attnHi_0(vw_226), _S548);
        accHi_0[2U] = _S582;
        uint vw_227 = (*(&kernelContext_0)->kvTile_0)[_S576 + 24U];
        float _S583 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 24U]), _S549);
        accLo_0[3U] = _S583;
        float _S584 = fma(pj_14, attnHi_0(vw_227), _S550);
        accHi_0[3U] = _S584;
        uint vw_228 = (*(&kernelContext_0)->kvTile_0)[_S576 + 32U];
        float _S585 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 32U]), _S551);
        accLo_0[4U] = _S585;
        float _S586 = fma(pj_14, attnHi_0(vw_228), _S552);
        accHi_0[4U] = _S586;
        uint vw_229 = (*(&kernelContext_0)->kvTile_0)[_S576 + 40U];
        float _S587 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 40U]), _S553);
        accLo_0[5U] = _S587;
        float _S588 = fma(pj_14, attnHi_0(vw_229), _S554);
        accHi_0[5U] = _S588;
        uint vw_230 = (*(&kernelContext_0)->kvTile_0)[_S576 + 48U];
        float _S589 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 48U]), _S555);
        accLo_0[6U] = _S589;
        float _S590 = fma(pj_14, attnHi_0(vw_230), _S556);
        accHi_0[6U] = _S590;
        uint vw_231 = (*(&kernelContext_0)->kvTile_0)[_S576 + 56U];
        float _S591 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 56U]), _S557);
        accLo_0[7U] = _S591;
        float _S592 = fma(pj_14, attnHi_0(vw_231), _S558);
        accHi_0[7U] = _S592;
        uint vw_232 = (*(&kernelContext_0)->kvTile_0)[_S576 + 64U];
        float _S593 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 64U]), _S559);
        accLo_0[8U] = _S593;
        float _S594 = fma(pj_14, attnHi_0(vw_232), _S560);
        accHi_0[8U] = _S594;
        uint vw_233 = (*(&kernelContext_0)->kvTile_0)[_S576 + 72U];
        float _S595 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 72U]), _S561);
        accLo_0[9U] = _S595;
        float _S596 = fma(pj_14, attnHi_0(vw_233), _S562);
        accHi_0[9U] = _S596;
        uint vw_234 = (*(&kernelContext_0)->kvTile_0)[_S576 + 80U];
        float _S597 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 80U]), _S563);
        accLo_0[10U] = _S597;
        float _S598 = fma(pj_14, attnHi_0(vw_234), _S564);
        accHi_0[10U] = _S598;
        uint vw_235 = (*(&kernelContext_0)->kvTile_0)[_S576 + 88U];
        float _S599 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 88U]), _S565);
        accLo_0[11U] = _S599;
        float _S600 = fma(pj_14, attnHi_0(vw_235), _S566);
        accHi_0[11U] = _S600;
        uint vw_236 = (*(&kernelContext_0)->kvTile_0)[_S576 + 96U];
        float _S601 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 96U]), _S567);
        accLo_0[12U] = _S601;
        float _S602 = fma(pj_14, attnHi_0(vw_236), _S568);
        accHi_0[12U] = _S602;
        uint vw_237 = (*(&kernelContext_0)->kvTile_0)[_S576 + 104U];
        float _S603 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 104U]), _S569);
        accLo_0[13U] = _S603;
        float _S604 = fma(pj_14, attnHi_0(vw_237), _S570);
        accHi_0[13U] = _S604;
        uint vw_238 = (*(&kernelContext_0)->kvTile_0)[_S576 + 112U];
        float _S605 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 112U]), _S571);
        accLo_0[14U] = _S605;
        float _S606 = fma(pj_14, attnHi_0(vw_238), _S572);
        accHi_0[14U] = _S606;
        uint vw_239 = (*(&kernelContext_0)->kvTile_0)[_S576 + 120U];
        float _S607 = fma(pj_14, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S576 + 120U]), _S573);
        accLo_0[15U] = _S607;
        float _S608 = fma(pj_14, attnHi_0(vw_239), _S574);
        accHi_0[15U] = _S608;
        float pj_15 = (*(&kernelContext_0)->ps_0)[_S63];
        float l_1 = _S575 + (*(&kernelContext_0)->ps_0)[_S63];
        uint _S609 = 1935U + kk_0;
        uint vw_240 = (*(&kernelContext_0)->kvTile_0)[_S609];
        accLo_0[0U] = fma((*(&kernelContext_0)->ps_0)[_S63], attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609]), _S577);
        accHi_0[0U] = fma(pj_15, attnHi_0(vw_240), _S578);
        uint vw_241 = (*(&kernelContext_0)->kvTile_0)[_S609 + 8U];
        accLo_0[1U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 8U]), _S579);
        accHi_0[1U] = fma(pj_15, attnHi_0(vw_241), _S580);
        uint vw_242 = (*(&kernelContext_0)->kvTile_0)[_S609 + 16U];
        accLo_0[2U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 16U]), _S581);
        accHi_0[2U] = fma(pj_15, attnHi_0(vw_242), _S582);
        uint vw_243 = (*(&kernelContext_0)->kvTile_0)[_S609 + 24U];
        accLo_0[3U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 24U]), _S583);
        accHi_0[3U] = fma(pj_15, attnHi_0(vw_243), _S584);
        uint vw_244 = (*(&kernelContext_0)->kvTile_0)[_S609 + 32U];
        accLo_0[4U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 32U]), _S585);
        accHi_0[4U] = fma(pj_15, attnHi_0(vw_244), _S586);
        uint vw_245 = (*(&kernelContext_0)->kvTile_0)[_S609 + 40U];
        accLo_0[5U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 40U]), _S587);
        accHi_0[5U] = fma(pj_15, attnHi_0(vw_245), _S588);
        uint vw_246 = (*(&kernelContext_0)->kvTile_0)[_S609 + 48U];
        accLo_0[6U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 48U]), _S589);
        accHi_0[6U] = fma(pj_15, attnHi_0(vw_246), _S590);
        uint vw_247 = (*(&kernelContext_0)->kvTile_0)[_S609 + 56U];
        accLo_0[7U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 56U]), _S591);
        accHi_0[7U] = fma(pj_15, attnHi_0(vw_247), _S592);
        uint vw_248 = (*(&kernelContext_0)->kvTile_0)[_S609 + 64U];
        accLo_0[8U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 64U]), _S593);
        accHi_0[8U] = fma(pj_15, attnHi_0(vw_248), _S594);
        uint vw_249 = (*(&kernelContext_0)->kvTile_0)[_S609 + 72U];
        accLo_0[9U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 72U]), _S595);
        accHi_0[9U] = fma(pj_15, attnHi_0(vw_249), _S596);
        uint vw_250 = (*(&kernelContext_0)->kvTile_0)[_S609 + 80U];
        accLo_0[10U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 80U]), _S597);
        accHi_0[10U] = fma(pj_15, attnHi_0(vw_250), _S598);
        uint vw_251 = (*(&kernelContext_0)->kvTile_0)[_S609 + 88U];
        accLo_0[11U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 88U]), _S599);
        accHi_0[11U] = fma(pj_15, attnHi_0(vw_251), _S600);
        uint vw_252 = (*(&kernelContext_0)->kvTile_0)[_S609 + 96U];
        accLo_0[12U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 96U]), _S601);
        accHi_0[12U] = fma(pj_15, attnHi_0(vw_252), _S602);
        uint vw_253 = (*(&kernelContext_0)->kvTile_0)[_S609 + 104U];
        accLo_0[13U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 104U]), _S603);
        accHi_0[13U] = fma(pj_15, attnHi_0(vw_253), _S604);
        uint vw_254 = (*(&kernelContext_0)->kvTile_0)[_S609 + 112U];
        accLo_0[14U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 112U]), _S605);
        accHi_0[14U] = fma(pj_15, attnHi_0(vw_254), _S606);
        uint vw_255 = (*(&kernelContext_0)->kvTile_0)[_S609 + 120U];
        accLo_0[15U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->kvTile_0)[_S609 + 120U]), _S607);
        accHi_0[15U] = fma(pj_15, attnHi_0(vw_255), _S608);
        b_2 = b_2 + 16U;
        m_2 = _S64;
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
        uint pr_17 = split_0 * rows_1 + row_0;
        uint _S610 = attnAccBase_0((&kernelContext_0)->p_0->splits_1, rows_1) + pr_17 * (&kernelContext_0)->p_0->headDim_0;
        if(kk_0 == 0U)
        {
            uint _S611 = 2U * pr_17;
            *((&kernelContext_0)->partials_0+_S611) = m_2;
            *((&kernelContext_0)->partials_0+(_S611 + 1U)) = l_0;
        }
        if(kk_0 < _S25)
        {
            uint _S612 = _S610 + 2U * kk_0;
            float device* _S613 = (&kernelContext_0)->partials_0+_S612;
            bool _S614 = l_0 == 0.0;
            if(_S614)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[0U];
            }
            *_S613 = m_2;
            float device* _S615 = (&kernelContext_0)->partials_0+(_S612 + 1U);
            if(_S614)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[0U];
            }
            *_S615 = m_2;
        }
        uint pair_0 = kk_0 + 8U;
        if(pair_0 < _S25)
        {
            uint _S616 = _S610 + 2U * pair_0;
            float device* _S617 = (&kernelContext_0)->partials_0+_S616;
            bool _S618 = l_0 == 0.0;
            if(_S618)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[1U];
            }
            *_S617 = m_2;
            float device* _S619 = (&kernelContext_0)->partials_0+(_S616 + 1U);
            if(_S618)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[1U];
            }
            *_S619 = m_2;
        }
        uint pair_1 = kk_0 + 16U;
        if(pair_1 < _S25)
        {
            uint _S620 = _S610 + 2U * pair_1;
            float device* _S621 = (&kernelContext_0)->partials_0+_S620;
            bool _S622 = l_0 == 0.0;
            if(_S622)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[2U];
            }
            *_S621 = m_2;
            float device* _S623 = (&kernelContext_0)->partials_0+(_S620 + 1U);
            if(_S622)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[2U];
            }
            *_S623 = m_2;
        }
        uint pair_2 = kk_0 + 24U;
        if(pair_2 < _S25)
        {
            uint _S624 = _S610 + 2U * pair_2;
            float device* _S625 = (&kernelContext_0)->partials_0+_S624;
            bool _S626 = l_0 == 0.0;
            if(_S626)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[3U];
            }
            *_S625 = m_2;
            float device* _S627 = (&kernelContext_0)->partials_0+(_S624 + 1U);
            if(_S626)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[3U];
            }
            *_S627 = m_2;
        }
        uint pair_3 = kk_0 + 32U;
        if(pair_3 < _S25)
        {
            uint _S628 = _S610 + 2U * pair_3;
            float device* _S629 = (&kernelContext_0)->partials_0+_S628;
            bool _S630 = l_0 == 0.0;
            if(_S630)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[4U];
            }
            *_S629 = m_2;
            float device* _S631 = (&kernelContext_0)->partials_0+(_S628 + 1U);
            if(_S630)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[4U];
            }
            *_S631 = m_2;
        }
        uint pair_4 = kk_0 + 40U;
        if(pair_4 < _S25)
        {
            uint _S632 = _S610 + 2U * pair_4;
            float device* _S633 = (&kernelContext_0)->partials_0+_S632;
            bool _S634 = l_0 == 0.0;
            if(_S634)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[5U];
            }
            *_S633 = m_2;
            float device* _S635 = (&kernelContext_0)->partials_0+(_S632 + 1U);
            if(_S634)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[5U];
            }
            *_S635 = m_2;
        }
        uint pair_5 = kk_0 + 48U;
        if(pair_5 < _S25)
        {
            uint _S636 = _S610 + 2U * pair_5;
            float device* _S637 = (&kernelContext_0)->partials_0+_S636;
            bool _S638 = l_0 == 0.0;
            if(_S638)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[6U];
            }
            *_S637 = m_2;
            float device* _S639 = (&kernelContext_0)->partials_0+(_S636 + 1U);
            if(_S638)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[6U];
            }
            *_S639 = m_2;
        }
        uint pair_6 = kk_0 + 56U;
        if(pair_6 < _S25)
        {
            uint _S640 = _S610 + 2U * pair_6;
            float device* _S641 = (&kernelContext_0)->partials_0+_S640;
            bool _S642 = l_0 == 0.0;
            if(_S642)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[7U];
            }
            *_S641 = m_2;
            float device* _S643 = (&kernelContext_0)->partials_0+(_S640 + 1U);
            if(_S642)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[7U];
            }
            *_S643 = m_2;
        }
        uint pair_7 = kk_0 + 64U;
        if(pair_7 < _S25)
        {
            uint _S644 = _S610 + 2U * pair_7;
            float device* _S645 = (&kernelContext_0)->partials_0+_S644;
            bool _S646 = l_0 == 0.0;
            if(_S646)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[8U];
            }
            *_S645 = m_2;
            float device* _S647 = (&kernelContext_0)->partials_0+(_S644 + 1U);
            if(_S646)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[8U];
            }
            *_S647 = m_2;
        }
        uint pair_8 = kk_0 + 72U;
        if(pair_8 < _S25)
        {
            uint _S648 = _S610 + 2U * pair_8;
            float device* _S649 = (&kernelContext_0)->partials_0+_S648;
            bool _S650 = l_0 == 0.0;
            if(_S650)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[9U];
            }
            *_S649 = m_2;
            float device* _S651 = (&kernelContext_0)->partials_0+(_S648 + 1U);
            if(_S650)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[9U];
            }
            *_S651 = m_2;
        }
        uint pair_9 = kk_0 + 80U;
        if(pair_9 < _S25)
        {
            uint _S652 = _S610 + 2U * pair_9;
            float device* _S653 = (&kernelContext_0)->partials_0+_S652;
            bool _S654 = l_0 == 0.0;
            if(_S654)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[10U];
            }
            *_S653 = m_2;
            float device* _S655 = (&kernelContext_0)->partials_0+(_S652 + 1U);
            if(_S654)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[10U];
            }
            *_S655 = m_2;
        }
        uint pair_10 = kk_0 + 88U;
        if(pair_10 < _S25)
        {
            uint _S656 = _S610 + 2U * pair_10;
            float device* _S657 = (&kernelContext_0)->partials_0+_S656;
            bool _S658 = l_0 == 0.0;
            if(_S658)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[11U];
            }
            *_S657 = m_2;
            float device* _S659 = (&kernelContext_0)->partials_0+(_S656 + 1U);
            if(_S658)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[11U];
            }
            *_S659 = m_2;
        }
        uint pair_11 = kk_0 + 96U;
        if(pair_11 < _S25)
        {
            uint _S660 = _S610 + 2U * pair_11;
            float device* _S661 = (&kernelContext_0)->partials_0+_S660;
            bool _S662 = l_0 == 0.0;
            if(_S662)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[12U];
            }
            *_S661 = m_2;
            float device* _S663 = (&kernelContext_0)->partials_0+(_S660 + 1U);
            if(_S662)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[12U];
            }
            *_S663 = m_2;
        }
        uint pair_12 = kk_0 + 104U;
        if(pair_12 < _S25)
        {
            uint _S664 = _S610 + 2U * pair_12;
            float device* _S665 = (&kernelContext_0)->partials_0+_S664;
            bool _S666 = l_0 == 0.0;
            if(_S666)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[13U];
            }
            *_S665 = m_2;
            float device* _S667 = (&kernelContext_0)->partials_0+(_S664 + 1U);
            if(_S666)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[13U];
            }
            *_S667 = m_2;
        }
        uint pair_13 = kk_0 + 112U;
        if(pair_13 < _S25)
        {
            uint _S668 = _S610 + 2U * pair_13;
            float device* _S669 = (&kernelContext_0)->partials_0+_S668;
            bool _S670 = l_0 == 0.0;
            if(_S670)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[14U];
            }
            *_S669 = m_2;
            float device* _S671 = (&kernelContext_0)->partials_0+(_S668 + 1U);
            if(_S670)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[14U];
            }
            *_S671 = m_2;
        }
        uint pair_14 = kk_0 + 120U;
        if(pair_14 < _S25)
        {
            uint _S672 = _S610 + 2U * pair_14;
            float device* _S673 = (&kernelContext_0)->partials_0+_S672;
            bool _S674 = l_0 == 0.0;
            if(_S674)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[15U];
            }
            *_S673 = m_2;
            float device* _S675 = (&kernelContext_0)->partials_0+(_S672 + 1U);
            if(_S674)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[15U];
            }
            *_S675 = m_2;
        }
        return;
    }
    if(((&kernelContext_0)->p_0->writeLse_0) != 0U)
    {
        _S24 = kk_0 == 0U;
    }
    else
    {
        _S24 = false;
    }
    if(_S24)
    {
        float device* _S676 = (&kernelContext_0)->lse_0+row_0;
        if(l_0 == 0.0)
        {
            m_2 = _S35;
        }
        else
        {
            m_2 = m_2 + attentionLog_0(l_0);
        }
        *_S676 = m_2;
    }
    for(;;)
    {
        for(;;)
        {
            for(;;)
            {
                if(kk_0 >= _S25)
                {
                    break;
                }
                bool _S677 = l_0 == 0.0;
                if(_S677)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[0U] / l_0;
                }
                if(_S677)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[0U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + kk_0)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_15 = kk_0 + 8U;
                if(pair_15 >= _S25)
                {
                    break;
                }
                bool _S678 = l_0 == 0.0;
                if(_S678)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[1U] / l_0;
                }
                if(_S678)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[1U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_15)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_16 = kk_0 + 16U;
                if(pair_16 >= _S25)
                {
                    break;
                }
                bool _S679 = l_0 == 0.0;
                if(_S679)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[2U] / l_0;
                }
                if(_S679)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[2U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_16)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_17 = kk_0 + 24U;
                if(pair_17 >= _S25)
                {
                    break;
                }
                bool _S680 = l_0 == 0.0;
                if(_S680)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[3U] / l_0;
                }
                if(_S680)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[3U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_17)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_18 = kk_0 + 32U;
                if(pair_18 >= _S25)
                {
                    break;
                }
                bool _S681 = l_0 == 0.0;
                if(_S681)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[4U] / l_0;
                }
                if(_S681)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[4U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_18)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_19 = kk_0 + 40U;
                if(pair_19 >= _S25)
                {
                    break;
                }
                bool _S682 = l_0 == 0.0;
                if(_S682)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[5U] / l_0;
                }
                if(_S682)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[5U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_19)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_20 = kk_0 + 48U;
                if(pair_20 >= _S25)
                {
                    break;
                }
                bool _S683 = l_0 == 0.0;
                if(_S683)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[6U] / l_0;
                }
                if(_S683)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[6U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_20)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_21 = kk_0 + 56U;
                if(pair_21 >= _S25)
                {
                    break;
                }
                bool _S684 = l_0 == 0.0;
                if(_S684)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[7U] / l_0;
                }
                if(_S684)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[7U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_21)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_22 = kk_0 + 64U;
                if(pair_22 >= _S25)
                {
                    break;
                }
                bool _S685 = l_0 == 0.0;
                if(_S685)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[8U] / l_0;
                }
                if(_S685)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[8U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_22)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_23 = kk_0 + 72U;
                if(pair_23 >= _S25)
                {
                    break;
                }
                bool _S686 = l_0 == 0.0;
                if(_S686)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[9U] / l_0;
                }
                if(_S686)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[9U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_23)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_24 = kk_0 + 80U;
                if(pair_24 >= _S25)
                {
                    break;
                }
                bool _S687 = l_0 == 0.0;
                if(_S687)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[10U] / l_0;
                }
                if(_S687)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[10U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_24)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_25 = kk_0 + 88U;
                if(pair_25 >= _S25)
                {
                    break;
                }
                bool _S688 = l_0 == 0.0;
                if(_S688)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[11U] / l_0;
                }
                if(_S688)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[11U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_25)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_26 = kk_0 + 96U;
                if(pair_26 >= _S25)
                {
                    break;
                }
                bool _S689 = l_0 == 0.0;
                if(_S689)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[12U] / l_0;
                }
                if(_S689)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[12U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_26)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_27 = kk_0 + 104U;
                if(pair_27 >= _S25)
                {
                    break;
                }
                bool _S690 = l_0 == 0.0;
                if(_S690)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[13U] / l_0;
                }
                if(_S690)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[13U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_27)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_28 = kk_0 + 112U;
                if(pair_28 >= _S25)
                {
                    break;
                }
                bool _S691 = l_0 == 0.0;
                if(_S691)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[14U] / l_0;
                }
                if(_S691)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[14U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_28)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_29 = kk_0 + 120U;
                if(pair_29 >= _S25)
                {
                    break;
                }
                bool _S692 = l_0 == 0.0;
                if(_S692)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[15U] / l_0;
                }
                if(_S692)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[15U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_0 * _S25 + pair_29)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        break;
    }
    return;
}


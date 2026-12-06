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
    array<uint, int(2064)> threadgroup* qs_0;
    array<uint, int(2064)> threadgroup* ks_0;
    array<uint, int(2064)> threadgroup* vs_0;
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
    threadgroup array<uint, int(2064)> qs_1;
    (&kernelContext_0)->qs_0 = &qs_1;
    threadgroup array<uint, int(2064)> ks_1;
    (&kernelContext_0)->ks_0 = &ks_1;
    threadgroup array<uint, int(2064)> vs_1;
    (&kernelContext_0)->vs_0 = &vs_1;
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
    bool ok_0;
    uint w_2;
    uint _S24 = (&kernelContext_0)->p_0->headDim_0 / 2U;
    uint offset_0 = (&kernelContext_0)->p_0->keys_0 - (&kernelContext_0)->p_0->queries_0;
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
        uint row_0 = r0_0 + e_5 / 128U;
        uint pr_0 = e_5 % 128U;
        if(row_0 < rowsKv_0)
        {
            ok_0 = pr_0 < _S24;
        }
        else
        {
            ok_0 = false;
        }
        if(ok_0)
        {
            uint _S25 = row_0 / (&kernelContext_0)->p_0->queries_0;
            uint h_3 = _S21 + _S25;
            uint i_1 = row_0 % (&kernelContext_0)->p_0->queries_0;
            w_2 = *((&kernelContext_0)->q_0+((h_3 * (&kernelContext_0)->p_0->queries_0 + i_1) * _S24 + pr_0));
        }
        else
        {
            w_2 = 0U;
        }
        (*(&kernelContext_0)->qs_0)[e_5 / 128U * 129U + pr_0] = w_2;
        e_5 = e_5 + 128U;
    }
    uint kStart_0 = split_0 * (&kernelContext_0)->p_0->splitKeys_0;
    uint _S26 = min((&kernelContext_0)->p_0->keys_0, kStart_0 + (&kernelContext_0)->p_0->splitKeys_0);
    uint rLast_0 = min(r0_0 + 16U, rowsKv_0) - 1U;
    uint _S27 = (&kernelContext_0)->p_0->lengthGroup_1;
    uint _S28 = r0_0 / (&kernelContext_0)->p_0->queries_0;
    uint _S29 = _S21 + _S28;
    uint _S30 = rLast_0 / (&kernelContext_0)->p_0->queries_0;
    uint kEnd_0 = attnKeyEnd_0((&kernelContext_0)->lens_1, _S27, _S29, _S21 + _S30, _S26);
    if(((&kernelContext_0)->p_0->causal_0) != 0U)
    {
        uint _S31 = r0_0 / (&kernelContext_0)->p_0->queries_0;
        uint _S32 = rLast_0 / (&kernelContext_0)->p_0->queries_0;
        if(_S31 != _S32)
        {
            w_2 = (&kernelContext_0)->p_0->queries_0 - 1U;
        }
        else
        {
            uint _S33 = rLast_0 % (&kernelContext_0)->p_0->queries_0;
            w_2 = _S33;
        }
        w_2 = min(kEnd_0, w_2 + offset_0 + 1U);
    }
    else
    {
        w_2 = kEnd_0;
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
        if(b_2 < w_2)
        {
        }
        else
        {
            break;
        }
        uint p0_0;
        uint at_0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        e_5 = t_0;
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
            if(key_0 < w_2)
            {
                ok_0 = pr_1 < _S24;
            }
            else
            {
                ok_0 = false;
            }
            if(ok_0)
            {
                if(((&kernelContext_0)->p_0->pageSize_0) == 0U)
                {
                    at_0 = (kvHead_0 * (&kernelContext_0)->p_0->cacheKeys_0 + key_0) * _S24 + pr_1;
                }
                else
                {
                    uint _S36 = key_0 / (&kernelContext_0)->p_0->pageSize_0;
                    uint _S37 = (*((&kernelContext_0)->table_0+_S36) * p_1->kvHeads_0 + kvHead_0) * (&kernelContext_0)->p_0->pageSize_0;
                    uint _S38 = key_0 % (&kernelContext_0)->p_0->pageSize_0;
                    at_0 = (_S37 + _S38) * _S24 + pr_1;
                }
            }
            else
            {
                at_0 = 0U;
            }
            uint _S39 = j_0 * 129U + pr_1;
            if(ok_0)
            {
                p0_0 = *((&kernelContext_0)->k_1+at_0);
            }
            else
            {
                p0_0 = 0U;
            }
            (*(&kernelContext_0)->ks_0)[_S39] = p0_0;
            uint _S40;
            if(ok_0)
            {
                _S40 = *((&kernelContext_0)->v_0+at_0);
            }
            else
            {
                _S40 = 0U;
            }
            (*(&kernelContext_0)->vs_0)[_S39] = _S40;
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
                    at_0 = 0U;
                    s_1 = 0.0;
                    for(;;)
                    {
                        if(at_0 < 128U)
                        {
                        }
                        else
                        {
                            break;
                        }
                        uint _S41 = lr_0 * 129U;
                        uint _S42 = kk_0 * 129U;
                        uint pr_2 = at_0 + 1U;
                        uint pr_3 = at_0 + 2U;
                        uint pr_4 = at_0 + 3U;
                        uint pr_5 = at_0 + 4U;
                        uint pr_6 = at_0 + 5U;
                        uint pr_7 = at_0 + 6U;
                        uint pr_8 = at_0 + 7U;
                        float s_2 = fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S41 + pr_8]), attnHi_0((*(&kernelContext_0)->ks_0)[_S42 + pr_8]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S41 + pr_8]), attnLo_0((*(&kernelContext_0)->ks_0)[_S42 + pr_8]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S41 + pr_7]), attnHi_0((*(&kernelContext_0)->ks_0)[_S42 + pr_7]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S41 + pr_7]), attnLo_0((*(&kernelContext_0)->ks_0)[_S42 + pr_7]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S41 + pr_6]), attnHi_0((*(&kernelContext_0)->ks_0)[_S42 + pr_6]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S41 + pr_6]), attnLo_0((*(&kernelContext_0)->ks_0)[_S42 + pr_6]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S41 + pr_5]), attnHi_0((*(&kernelContext_0)->ks_0)[_S42 + pr_5]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S41 + pr_5]), attnLo_0((*(&kernelContext_0)->ks_0)[_S42 + pr_5]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S41 + pr_4]), attnHi_0((*(&kernelContext_0)->ks_0)[_S42 + pr_4]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S41 + pr_4]), attnLo_0((*(&kernelContext_0)->ks_0)[_S42 + pr_4]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S41 + pr_3]), attnHi_0((*(&kernelContext_0)->ks_0)[_S42 + pr_3]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S41 + pr_3]), attnLo_0((*(&kernelContext_0)->ks_0)[_S42 + pr_3]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S41 + pr_2]), attnHi_0((*(&kernelContext_0)->ks_0)[_S42 + pr_2]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S41 + pr_2]), attnLo_0((*(&kernelContext_0)->ks_0)[_S42 + pr_2]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S41 + at_0]), attnHi_0((*(&kernelContext_0)->ks_0)[_S42 + at_0]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S41 + at_0]), attnLo_0((*(&kernelContext_0)->ks_0)[_S42 + at_0]), s_1))))))))))))))));
                        at_0 = at_0 + 8U;
                        s_1 = s_2;
                    }
                    if(live_0)
                    {
                        ok_0 = key_1 < w_2;
                    }
                    else
                    {
                        ok_0 = false;
                    }
                    bool visible_0;
                    if(ok_0)
                    {
                        visible_0 = key_1 < limit_0;
                    }
                    else
                    {
                        visible_0 = false;
                    }
                    uint _S43 = lr_0 * 16U;
                    _S15 = _S43;
                    uint _S44 = _S43 + kk_0;
                    _S19 = _S44;
                    _S16 = _S44;
                    if(visible_0)
                    {
                        hi_1 = s_1 * (&kernelContext_0)->p_0->scale_0;
                    }
                    else
                    {
                        hi_1 = _S35;
                    }
                    (*(&kernelContext_0)->ss_0)[_S44] = hi_1;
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
                    p0_0 = 0U;
                    float s_3 = 0.0;
                    for(;;)
                    {
                        if(p0_0 < 128U)
                        {
                        }
                        else
                        {
                            break;
                        }
                        uint _S45 = lr_0 * 129U;
                        uint _S46 = j_1 * 129U;
                        uint pr_9 = p0_0 + 1U;
                        uint pr_10 = p0_0 + 2U;
                        uint pr_11 = p0_0 + 3U;
                        uint pr_12 = p0_0 + 4U;
                        uint pr_13 = p0_0 + 5U;
                        uint pr_14 = p0_0 + 6U;
                        uint pr_15 = p0_0 + 7U;
                        float s_4 = fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S45 + pr_15]), attnHi_0((*(&kernelContext_0)->ks_0)[_S46 + pr_15]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S45 + pr_15]), attnLo_0((*(&kernelContext_0)->ks_0)[_S46 + pr_15]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S45 + pr_14]), attnHi_0((*(&kernelContext_0)->ks_0)[_S46 + pr_14]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S45 + pr_14]), attnLo_0((*(&kernelContext_0)->ks_0)[_S46 + pr_14]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S45 + pr_13]), attnHi_0((*(&kernelContext_0)->ks_0)[_S46 + pr_13]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S45 + pr_13]), attnLo_0((*(&kernelContext_0)->ks_0)[_S46 + pr_13]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S45 + pr_12]), attnHi_0((*(&kernelContext_0)->ks_0)[_S46 + pr_12]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S45 + pr_12]), attnLo_0((*(&kernelContext_0)->ks_0)[_S46 + pr_12]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S45 + pr_11]), attnHi_0((*(&kernelContext_0)->ks_0)[_S46 + pr_11]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S45 + pr_11]), attnLo_0((*(&kernelContext_0)->ks_0)[_S46 + pr_11]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S45 + pr_10]), attnHi_0((*(&kernelContext_0)->ks_0)[_S46 + pr_10]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S45 + pr_10]), attnLo_0((*(&kernelContext_0)->ks_0)[_S46 + pr_10]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S45 + pr_9]), attnHi_0((*(&kernelContext_0)->ks_0)[_S46 + pr_9]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S45 + pr_9]), attnLo_0((*(&kernelContext_0)->ks_0)[_S46 + pr_9]), fma(attnHi_0((*(&kernelContext_0)->qs_0)[_S45 + p0_0]), attnHi_0((*(&kernelContext_0)->ks_0)[_S46 + p0_0]), fma(attnLo_0((*(&kernelContext_0)->qs_0)[_S45 + p0_0]), attnLo_0((*(&kernelContext_0)->ks_0)[_S46 + p0_0]), s_3))))))))))))))));
                        p0_0 = p0_0 + 8U;
                        s_3 = s_4;
                    }
                    bool _S47;
                    if(live_0)
                    {
                        _S47 = key_2 < w_2;
                    }
                    else
                    {
                        _S47 = false;
                    }
                    bool visible_1;
                    if(_S47)
                    {
                        visible_1 = key_2 < limit_0;
                    }
                    else
                    {
                        visible_1 = false;
                    }
                    uint _S48 = _S15 + j_1;
                    _S20 = _S48;
                    _S18 = _S48;
                    float _S49;
                    if(visible_1)
                    {
                        _S49 = s_3 * (&kernelContext_0)->p_0->scale_0;
                    }
                    else
                    {
                        _S49 = _S35;
                    }
                    (*(&kernelContext_0)->ss_0)[_S48] = _S49;
                    break;
                }
                break;
            }
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint _S50 = _S15 + 1U;
        uint _S51 = _S15 + 2U;
        uint _S52 = _S15 + 3U;
        uint _S53 = _S15 + 4U;
        uint _S54 = _S15 + 5U;
        uint _S55 = _S15 + 6U;
        uint _S56 = _S15 + 7U;
        uint _S57 = _S15 + 8U;
        uint _S58 = _S15 + 9U;
        uint _S59 = _S15 + 10U;
        uint _S60 = _S15 + 11U;
        uint _S61 = _S15 + 12U;
        uint _S62 = _S15 + 13U;
        uint _S63 = _S15 + 14U;
        uint _S64 = _S15 + 15U;
        float _S65 = max(m_2, max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(max(_S35, (*(&kernelContext_0)->ss_0)[_S15]), (*(&kernelContext_0)->ss_0)[_S50]), (*(&kernelContext_0)->ss_0)[_S51]), (*(&kernelContext_0)->ss_0)[_S52]), (*(&kernelContext_0)->ss_0)[_S53]), (*(&kernelContext_0)->ss_0)[_S54]), (*(&kernelContext_0)->ss_0)[_S55]), (*(&kernelContext_0)->ss_0)[_S56]), (*(&kernelContext_0)->ss_0)[_S57]), (*(&kernelContext_0)->ss_0)[_S58]), (*(&kernelContext_0)->ss_0)[_S59]), (*(&kernelContext_0)->ss_0)[_S60]), (*(&kernelContext_0)->ss_0)[_S61]), (*(&kernelContext_0)->ss_0)[_S62]), (*(&kernelContext_0)->ss_0)[_S63]), (*(&kernelContext_0)->ss_0)[_S64]));
        float alpha_0;
        if(m_2 == _S35)
        {
            alpha_0 = 0.0;
        }
        else
        {
            alpha_0 = attentionExp_0(m_2 - _S65);
        }
        float s_5 = (*(&kernelContext_0)->ss_0)[_S19];
        float _S66;
        if(((*(&kernelContext_0)->ss_0)[_S19]) == _S35)
        {
            _S66 = 0.0;
        }
        else
        {
            _S66 = attentionExp_0(s_5 - _S65);
        }
        (*(&kernelContext_0)->ps_0)[_S16] = _S66;
        float s_6 = (*(&kernelContext_0)->ss_0)[_S20];
        float _S67;
        if(((*(&kernelContext_0)->ss_0)[_S20]) == _S35)
        {
            _S67 = 0.0;
        }
        else
        {
            _S67 = attentionExp_0(s_6 - _S65);
        }
        (*(&kernelContext_0)->ps_0)[_S18] = _S67;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float _S68 = l_0 * alpha_0;
        float _S69 = accLo_0[0U] * alpha_0;
        accLo_0[0U] = _S69;
        float _S70 = accHi_0[0U] * alpha_0;
        accHi_0[0U] = _S70;
        float _S71 = accLo_0[1U] * alpha_0;
        accLo_0[1U] = _S71;
        float _S72 = accHi_0[1U] * alpha_0;
        accHi_0[1U] = _S72;
        float _S73 = accLo_0[2U] * alpha_0;
        accLo_0[2U] = _S73;
        float _S74 = accHi_0[2U] * alpha_0;
        accHi_0[2U] = _S74;
        float _S75 = accLo_0[3U] * alpha_0;
        accLo_0[3U] = _S75;
        float _S76 = accHi_0[3U] * alpha_0;
        accHi_0[3U] = _S76;
        float _S77 = accLo_0[4U] * alpha_0;
        accLo_0[4U] = _S77;
        float _S78 = accHi_0[4U] * alpha_0;
        accHi_0[4U] = _S78;
        float _S79 = accLo_0[5U] * alpha_0;
        accLo_0[5U] = _S79;
        float _S80 = accHi_0[5U] * alpha_0;
        accHi_0[5U] = _S80;
        float _S81 = accLo_0[6U] * alpha_0;
        accLo_0[6U] = _S81;
        float _S82 = accHi_0[6U] * alpha_0;
        accHi_0[6U] = _S82;
        float _S83 = accLo_0[7U] * alpha_0;
        accLo_0[7U] = _S83;
        float _S84 = accHi_0[7U] * alpha_0;
        accHi_0[7U] = _S84;
        float _S85 = accLo_0[8U] * alpha_0;
        accLo_0[8U] = _S85;
        float _S86 = accHi_0[8U] * alpha_0;
        accHi_0[8U] = _S86;
        float _S87 = accLo_0[9U] * alpha_0;
        accLo_0[9U] = _S87;
        float _S88 = accHi_0[9U] * alpha_0;
        accHi_0[9U] = _S88;
        float _S89 = accLo_0[10U] * alpha_0;
        accLo_0[10U] = _S89;
        float _S90 = accHi_0[10U] * alpha_0;
        accHi_0[10U] = _S90;
        float _S91 = accLo_0[11U] * alpha_0;
        accLo_0[11U] = _S91;
        float _S92 = accHi_0[11U] * alpha_0;
        accHi_0[11U] = _S92;
        float _S93 = accLo_0[12U] * alpha_0;
        accLo_0[12U] = _S93;
        float _S94 = accHi_0[12U] * alpha_0;
        accHi_0[12U] = _S94;
        float _S95 = accLo_0[13U] * alpha_0;
        accLo_0[13U] = _S95;
        float _S96 = accHi_0[13U] * alpha_0;
        accHi_0[13U] = _S96;
        float _S97 = accLo_0[14U] * alpha_0;
        accLo_0[14U] = _S97;
        float _S98 = accHi_0[14U] * alpha_0;
        accHi_0[14U] = _S98;
        float _S99 = accLo_0[15U] * alpha_0;
        accLo_0[15U] = _S99;
        float _S100 = accHi_0[15U] * alpha_0;
        accHi_0[15U] = _S100;
        float pj_0 = (*(&kernelContext_0)->ps_0)[_S15];
        float _S101 = _S68 + (*(&kernelContext_0)->ps_0)[_S15];
        uint vw_0 = (*(&kernelContext_0)->vs_0)[kk_0];
        float _S102 = fma((*(&kernelContext_0)->ps_0)[_S15], attnLo_0((*(&kernelContext_0)->vs_0)[kk_0]), _S69);
        accLo_0[0U] = _S102;
        float _S103 = fma(pj_0, attnHi_0(vw_0), _S70);
        accHi_0[0U] = _S103;
        uint vw_1 = (*(&kernelContext_0)->vs_0)[_S17];
        float _S104 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[_S17]), _S71);
        accLo_0[1U] = _S104;
        float _S105 = fma(pj_0, attnHi_0(vw_1), _S72);
        accHi_0[1U] = _S105;
        uint vw_2 = (*(&kernelContext_0)->vs_0)[kk_0 + 16U];
        float _S106 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 16U]), _S73);
        accLo_0[2U] = _S106;
        float _S107 = fma(pj_0, attnHi_0(vw_2), _S74);
        accHi_0[2U] = _S107;
        uint vw_3 = (*(&kernelContext_0)->vs_0)[kk_0 + 24U];
        float _S108 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 24U]), _S75);
        accLo_0[3U] = _S108;
        float _S109 = fma(pj_0, attnHi_0(vw_3), _S76);
        accHi_0[3U] = _S109;
        uint vw_4 = (*(&kernelContext_0)->vs_0)[kk_0 + 32U];
        float _S110 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 32U]), _S77);
        accLo_0[4U] = _S110;
        float _S111 = fma(pj_0, attnHi_0(vw_4), _S78);
        accHi_0[4U] = _S111;
        uint vw_5 = (*(&kernelContext_0)->vs_0)[kk_0 + 40U];
        float _S112 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 40U]), _S79);
        accLo_0[5U] = _S112;
        float _S113 = fma(pj_0, attnHi_0(vw_5), _S80);
        accHi_0[5U] = _S113;
        uint vw_6 = (*(&kernelContext_0)->vs_0)[kk_0 + 48U];
        float _S114 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 48U]), _S81);
        accLo_0[6U] = _S114;
        float _S115 = fma(pj_0, attnHi_0(vw_6), _S82);
        accHi_0[6U] = _S115;
        uint vw_7 = (*(&kernelContext_0)->vs_0)[kk_0 + 56U];
        float _S116 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 56U]), _S83);
        accLo_0[7U] = _S116;
        float _S117 = fma(pj_0, attnHi_0(vw_7), _S84);
        accHi_0[7U] = _S117;
        uint vw_8 = (*(&kernelContext_0)->vs_0)[kk_0 + 64U];
        float _S118 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 64U]), _S85);
        accLo_0[8U] = _S118;
        float _S119 = fma(pj_0, attnHi_0(vw_8), _S86);
        accHi_0[8U] = _S119;
        uint vw_9 = (*(&kernelContext_0)->vs_0)[kk_0 + 72U];
        float _S120 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 72U]), _S87);
        accLo_0[9U] = _S120;
        float _S121 = fma(pj_0, attnHi_0(vw_9), _S88);
        accHi_0[9U] = _S121;
        uint vw_10 = (*(&kernelContext_0)->vs_0)[kk_0 + 80U];
        float _S122 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 80U]), _S89);
        accLo_0[10U] = _S122;
        float _S123 = fma(pj_0, attnHi_0(vw_10), _S90);
        accHi_0[10U] = _S123;
        uint vw_11 = (*(&kernelContext_0)->vs_0)[kk_0 + 88U];
        float _S124 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 88U]), _S91);
        accLo_0[11U] = _S124;
        float _S125 = fma(pj_0, attnHi_0(vw_11), _S92);
        accHi_0[11U] = _S125;
        uint vw_12 = (*(&kernelContext_0)->vs_0)[kk_0 + 96U];
        float _S126 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 96U]), _S93);
        accLo_0[12U] = _S126;
        float _S127 = fma(pj_0, attnHi_0(vw_12), _S94);
        accHi_0[12U] = _S127;
        uint vw_13 = (*(&kernelContext_0)->vs_0)[kk_0 + 104U];
        float _S128 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 104U]), _S95);
        accLo_0[13U] = _S128;
        float _S129 = fma(pj_0, attnHi_0(vw_13), _S96);
        accHi_0[13U] = _S129;
        uint vw_14 = (*(&kernelContext_0)->vs_0)[kk_0 + 112U];
        float _S130 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 112U]), _S97);
        accLo_0[14U] = _S130;
        float _S131 = fma(pj_0, attnHi_0(vw_14), _S98);
        accHi_0[14U] = _S131;
        uint vw_15 = (*(&kernelContext_0)->vs_0)[kk_0 + 120U];
        float _S132 = fma(pj_0, attnLo_0((*(&kernelContext_0)->vs_0)[kk_0 + 120U]), _S99);
        accLo_0[15U] = _S132;
        float _S133 = fma(pj_0, attnHi_0(vw_15), _S100);
        accHi_0[15U] = _S133;
        float pj_1 = (*(&kernelContext_0)->ps_0)[_S50];
        float _S134 = _S101 + (*(&kernelContext_0)->ps_0)[_S50];
        uint _S135 = 129U + kk_0;
        uint vw_16 = (*(&kernelContext_0)->vs_0)[_S135];
        float _S136 = fma((*(&kernelContext_0)->ps_0)[_S50], attnLo_0((*(&kernelContext_0)->vs_0)[_S135]), _S102);
        accLo_0[0U] = _S136;
        float _S137 = fma(pj_1, attnHi_0(vw_16), _S103);
        accHi_0[0U] = _S137;
        uint vw_17 = (*(&kernelContext_0)->vs_0)[_S135 + 8U];
        float _S138 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 8U]), _S104);
        accLo_0[1U] = _S138;
        float _S139 = fma(pj_1, attnHi_0(vw_17), _S105);
        accHi_0[1U] = _S139;
        uint vw_18 = (*(&kernelContext_0)->vs_0)[_S135 + 16U];
        float _S140 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 16U]), _S106);
        accLo_0[2U] = _S140;
        float _S141 = fma(pj_1, attnHi_0(vw_18), _S107);
        accHi_0[2U] = _S141;
        uint vw_19 = (*(&kernelContext_0)->vs_0)[_S135 + 24U];
        float _S142 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 24U]), _S108);
        accLo_0[3U] = _S142;
        float _S143 = fma(pj_1, attnHi_0(vw_19), _S109);
        accHi_0[3U] = _S143;
        uint vw_20 = (*(&kernelContext_0)->vs_0)[_S135 + 32U];
        float _S144 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 32U]), _S110);
        accLo_0[4U] = _S144;
        float _S145 = fma(pj_1, attnHi_0(vw_20), _S111);
        accHi_0[4U] = _S145;
        uint vw_21 = (*(&kernelContext_0)->vs_0)[_S135 + 40U];
        float _S146 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 40U]), _S112);
        accLo_0[5U] = _S146;
        float _S147 = fma(pj_1, attnHi_0(vw_21), _S113);
        accHi_0[5U] = _S147;
        uint vw_22 = (*(&kernelContext_0)->vs_0)[_S135 + 48U];
        float _S148 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 48U]), _S114);
        accLo_0[6U] = _S148;
        float _S149 = fma(pj_1, attnHi_0(vw_22), _S115);
        accHi_0[6U] = _S149;
        uint vw_23 = (*(&kernelContext_0)->vs_0)[_S135 + 56U];
        float _S150 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 56U]), _S116);
        accLo_0[7U] = _S150;
        float _S151 = fma(pj_1, attnHi_0(vw_23), _S117);
        accHi_0[7U] = _S151;
        uint vw_24 = (*(&kernelContext_0)->vs_0)[_S135 + 64U];
        float _S152 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 64U]), _S118);
        accLo_0[8U] = _S152;
        float _S153 = fma(pj_1, attnHi_0(vw_24), _S119);
        accHi_0[8U] = _S153;
        uint vw_25 = (*(&kernelContext_0)->vs_0)[_S135 + 72U];
        float _S154 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 72U]), _S120);
        accLo_0[9U] = _S154;
        float _S155 = fma(pj_1, attnHi_0(vw_25), _S121);
        accHi_0[9U] = _S155;
        uint vw_26 = (*(&kernelContext_0)->vs_0)[_S135 + 80U];
        float _S156 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 80U]), _S122);
        accLo_0[10U] = _S156;
        float _S157 = fma(pj_1, attnHi_0(vw_26), _S123);
        accHi_0[10U] = _S157;
        uint vw_27 = (*(&kernelContext_0)->vs_0)[_S135 + 88U];
        float _S158 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 88U]), _S124);
        accLo_0[11U] = _S158;
        float _S159 = fma(pj_1, attnHi_0(vw_27), _S125);
        accHi_0[11U] = _S159;
        uint vw_28 = (*(&kernelContext_0)->vs_0)[_S135 + 96U];
        float _S160 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 96U]), _S126);
        accLo_0[12U] = _S160;
        float _S161 = fma(pj_1, attnHi_0(vw_28), _S127);
        accHi_0[12U] = _S161;
        uint vw_29 = (*(&kernelContext_0)->vs_0)[_S135 + 104U];
        float _S162 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 104U]), _S128);
        accLo_0[13U] = _S162;
        float _S163 = fma(pj_1, attnHi_0(vw_29), _S129);
        accHi_0[13U] = _S163;
        uint vw_30 = (*(&kernelContext_0)->vs_0)[_S135 + 112U];
        float _S164 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 112U]), _S130);
        accLo_0[14U] = _S164;
        float _S165 = fma(pj_1, attnHi_0(vw_30), _S131);
        accHi_0[14U] = _S165;
        uint vw_31 = (*(&kernelContext_0)->vs_0)[_S135 + 120U];
        float _S166 = fma(pj_1, attnLo_0((*(&kernelContext_0)->vs_0)[_S135 + 120U]), _S132);
        accLo_0[15U] = _S166;
        float _S167 = fma(pj_1, attnHi_0(vw_31), _S133);
        accHi_0[15U] = _S167;
        float pj_2 = (*(&kernelContext_0)->ps_0)[_S51];
        float _S168 = _S134 + (*(&kernelContext_0)->ps_0)[_S51];
        uint _S169 = 258U + kk_0;
        uint vw_32 = (*(&kernelContext_0)->vs_0)[_S169];
        float _S170 = fma((*(&kernelContext_0)->ps_0)[_S51], attnLo_0((*(&kernelContext_0)->vs_0)[_S169]), _S136);
        accLo_0[0U] = _S170;
        float _S171 = fma(pj_2, attnHi_0(vw_32), _S137);
        accHi_0[0U] = _S171;
        uint vw_33 = (*(&kernelContext_0)->vs_0)[_S169 + 8U];
        float _S172 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 8U]), _S138);
        accLo_0[1U] = _S172;
        float _S173 = fma(pj_2, attnHi_0(vw_33), _S139);
        accHi_0[1U] = _S173;
        uint vw_34 = (*(&kernelContext_0)->vs_0)[_S169 + 16U];
        float _S174 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 16U]), _S140);
        accLo_0[2U] = _S174;
        float _S175 = fma(pj_2, attnHi_0(vw_34), _S141);
        accHi_0[2U] = _S175;
        uint vw_35 = (*(&kernelContext_0)->vs_0)[_S169 + 24U];
        float _S176 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 24U]), _S142);
        accLo_0[3U] = _S176;
        float _S177 = fma(pj_2, attnHi_0(vw_35), _S143);
        accHi_0[3U] = _S177;
        uint vw_36 = (*(&kernelContext_0)->vs_0)[_S169 + 32U];
        float _S178 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 32U]), _S144);
        accLo_0[4U] = _S178;
        float _S179 = fma(pj_2, attnHi_0(vw_36), _S145);
        accHi_0[4U] = _S179;
        uint vw_37 = (*(&kernelContext_0)->vs_0)[_S169 + 40U];
        float _S180 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 40U]), _S146);
        accLo_0[5U] = _S180;
        float _S181 = fma(pj_2, attnHi_0(vw_37), _S147);
        accHi_0[5U] = _S181;
        uint vw_38 = (*(&kernelContext_0)->vs_0)[_S169 + 48U];
        float _S182 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 48U]), _S148);
        accLo_0[6U] = _S182;
        float _S183 = fma(pj_2, attnHi_0(vw_38), _S149);
        accHi_0[6U] = _S183;
        uint vw_39 = (*(&kernelContext_0)->vs_0)[_S169 + 56U];
        float _S184 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 56U]), _S150);
        accLo_0[7U] = _S184;
        float _S185 = fma(pj_2, attnHi_0(vw_39), _S151);
        accHi_0[7U] = _S185;
        uint vw_40 = (*(&kernelContext_0)->vs_0)[_S169 + 64U];
        float _S186 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 64U]), _S152);
        accLo_0[8U] = _S186;
        float _S187 = fma(pj_2, attnHi_0(vw_40), _S153);
        accHi_0[8U] = _S187;
        uint vw_41 = (*(&kernelContext_0)->vs_0)[_S169 + 72U];
        float _S188 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 72U]), _S154);
        accLo_0[9U] = _S188;
        float _S189 = fma(pj_2, attnHi_0(vw_41), _S155);
        accHi_0[9U] = _S189;
        uint vw_42 = (*(&kernelContext_0)->vs_0)[_S169 + 80U];
        float _S190 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 80U]), _S156);
        accLo_0[10U] = _S190;
        float _S191 = fma(pj_2, attnHi_0(vw_42), _S157);
        accHi_0[10U] = _S191;
        uint vw_43 = (*(&kernelContext_0)->vs_0)[_S169 + 88U];
        float _S192 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 88U]), _S158);
        accLo_0[11U] = _S192;
        float _S193 = fma(pj_2, attnHi_0(vw_43), _S159);
        accHi_0[11U] = _S193;
        uint vw_44 = (*(&kernelContext_0)->vs_0)[_S169 + 96U];
        float _S194 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 96U]), _S160);
        accLo_0[12U] = _S194;
        float _S195 = fma(pj_2, attnHi_0(vw_44), _S161);
        accHi_0[12U] = _S195;
        uint vw_45 = (*(&kernelContext_0)->vs_0)[_S169 + 104U];
        float _S196 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 104U]), _S162);
        accLo_0[13U] = _S196;
        float _S197 = fma(pj_2, attnHi_0(vw_45), _S163);
        accHi_0[13U] = _S197;
        uint vw_46 = (*(&kernelContext_0)->vs_0)[_S169 + 112U];
        float _S198 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 112U]), _S164);
        accLo_0[14U] = _S198;
        float _S199 = fma(pj_2, attnHi_0(vw_46), _S165);
        accHi_0[14U] = _S199;
        uint vw_47 = (*(&kernelContext_0)->vs_0)[_S169 + 120U];
        float _S200 = fma(pj_2, attnLo_0((*(&kernelContext_0)->vs_0)[_S169 + 120U]), _S166);
        accLo_0[15U] = _S200;
        float _S201 = fma(pj_2, attnHi_0(vw_47), _S167);
        accHi_0[15U] = _S201;
        float pj_3 = (*(&kernelContext_0)->ps_0)[_S52];
        float _S202 = _S168 + (*(&kernelContext_0)->ps_0)[_S52];
        uint _S203 = 387U + kk_0;
        uint vw_48 = (*(&kernelContext_0)->vs_0)[_S203];
        float _S204 = fma((*(&kernelContext_0)->ps_0)[_S52], attnLo_0((*(&kernelContext_0)->vs_0)[_S203]), _S170);
        accLo_0[0U] = _S204;
        float _S205 = fma(pj_3, attnHi_0(vw_48), _S171);
        accHi_0[0U] = _S205;
        uint vw_49 = (*(&kernelContext_0)->vs_0)[_S203 + 8U];
        float _S206 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 8U]), _S172);
        accLo_0[1U] = _S206;
        float _S207 = fma(pj_3, attnHi_0(vw_49), _S173);
        accHi_0[1U] = _S207;
        uint vw_50 = (*(&kernelContext_0)->vs_0)[_S203 + 16U];
        float _S208 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 16U]), _S174);
        accLo_0[2U] = _S208;
        float _S209 = fma(pj_3, attnHi_0(vw_50), _S175);
        accHi_0[2U] = _S209;
        uint vw_51 = (*(&kernelContext_0)->vs_0)[_S203 + 24U];
        float _S210 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 24U]), _S176);
        accLo_0[3U] = _S210;
        float _S211 = fma(pj_3, attnHi_0(vw_51), _S177);
        accHi_0[3U] = _S211;
        uint vw_52 = (*(&kernelContext_0)->vs_0)[_S203 + 32U];
        float _S212 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 32U]), _S178);
        accLo_0[4U] = _S212;
        float _S213 = fma(pj_3, attnHi_0(vw_52), _S179);
        accHi_0[4U] = _S213;
        uint vw_53 = (*(&kernelContext_0)->vs_0)[_S203 + 40U];
        float _S214 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 40U]), _S180);
        accLo_0[5U] = _S214;
        float _S215 = fma(pj_3, attnHi_0(vw_53), _S181);
        accHi_0[5U] = _S215;
        uint vw_54 = (*(&kernelContext_0)->vs_0)[_S203 + 48U];
        float _S216 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 48U]), _S182);
        accLo_0[6U] = _S216;
        float _S217 = fma(pj_3, attnHi_0(vw_54), _S183);
        accHi_0[6U] = _S217;
        uint vw_55 = (*(&kernelContext_0)->vs_0)[_S203 + 56U];
        float _S218 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 56U]), _S184);
        accLo_0[7U] = _S218;
        float _S219 = fma(pj_3, attnHi_0(vw_55), _S185);
        accHi_0[7U] = _S219;
        uint vw_56 = (*(&kernelContext_0)->vs_0)[_S203 + 64U];
        float _S220 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 64U]), _S186);
        accLo_0[8U] = _S220;
        float _S221 = fma(pj_3, attnHi_0(vw_56), _S187);
        accHi_0[8U] = _S221;
        uint vw_57 = (*(&kernelContext_0)->vs_0)[_S203 + 72U];
        float _S222 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 72U]), _S188);
        accLo_0[9U] = _S222;
        float _S223 = fma(pj_3, attnHi_0(vw_57), _S189);
        accHi_0[9U] = _S223;
        uint vw_58 = (*(&kernelContext_0)->vs_0)[_S203 + 80U];
        float _S224 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 80U]), _S190);
        accLo_0[10U] = _S224;
        float _S225 = fma(pj_3, attnHi_0(vw_58), _S191);
        accHi_0[10U] = _S225;
        uint vw_59 = (*(&kernelContext_0)->vs_0)[_S203 + 88U];
        float _S226 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 88U]), _S192);
        accLo_0[11U] = _S226;
        float _S227 = fma(pj_3, attnHi_0(vw_59), _S193);
        accHi_0[11U] = _S227;
        uint vw_60 = (*(&kernelContext_0)->vs_0)[_S203 + 96U];
        float _S228 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 96U]), _S194);
        accLo_0[12U] = _S228;
        float _S229 = fma(pj_3, attnHi_0(vw_60), _S195);
        accHi_0[12U] = _S229;
        uint vw_61 = (*(&kernelContext_0)->vs_0)[_S203 + 104U];
        float _S230 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 104U]), _S196);
        accLo_0[13U] = _S230;
        float _S231 = fma(pj_3, attnHi_0(vw_61), _S197);
        accHi_0[13U] = _S231;
        uint vw_62 = (*(&kernelContext_0)->vs_0)[_S203 + 112U];
        float _S232 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 112U]), _S198);
        accLo_0[14U] = _S232;
        float _S233 = fma(pj_3, attnHi_0(vw_62), _S199);
        accHi_0[14U] = _S233;
        uint vw_63 = (*(&kernelContext_0)->vs_0)[_S203 + 120U];
        float _S234 = fma(pj_3, attnLo_0((*(&kernelContext_0)->vs_0)[_S203 + 120U]), _S200);
        accLo_0[15U] = _S234;
        float _S235 = fma(pj_3, attnHi_0(vw_63), _S201);
        accHi_0[15U] = _S235;
        float pj_4 = (*(&kernelContext_0)->ps_0)[_S53];
        float _S236 = _S202 + (*(&kernelContext_0)->ps_0)[_S53];
        uint _S237 = 516U + kk_0;
        uint vw_64 = (*(&kernelContext_0)->vs_0)[_S237];
        float _S238 = fma((*(&kernelContext_0)->ps_0)[_S53], attnLo_0((*(&kernelContext_0)->vs_0)[_S237]), _S204);
        accLo_0[0U] = _S238;
        float _S239 = fma(pj_4, attnHi_0(vw_64), _S205);
        accHi_0[0U] = _S239;
        uint vw_65 = (*(&kernelContext_0)->vs_0)[_S237 + 8U];
        float _S240 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 8U]), _S206);
        accLo_0[1U] = _S240;
        float _S241 = fma(pj_4, attnHi_0(vw_65), _S207);
        accHi_0[1U] = _S241;
        uint vw_66 = (*(&kernelContext_0)->vs_0)[_S237 + 16U];
        float _S242 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 16U]), _S208);
        accLo_0[2U] = _S242;
        float _S243 = fma(pj_4, attnHi_0(vw_66), _S209);
        accHi_0[2U] = _S243;
        uint vw_67 = (*(&kernelContext_0)->vs_0)[_S237 + 24U];
        float _S244 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 24U]), _S210);
        accLo_0[3U] = _S244;
        float _S245 = fma(pj_4, attnHi_0(vw_67), _S211);
        accHi_0[3U] = _S245;
        uint vw_68 = (*(&kernelContext_0)->vs_0)[_S237 + 32U];
        float _S246 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 32U]), _S212);
        accLo_0[4U] = _S246;
        float _S247 = fma(pj_4, attnHi_0(vw_68), _S213);
        accHi_0[4U] = _S247;
        uint vw_69 = (*(&kernelContext_0)->vs_0)[_S237 + 40U];
        float _S248 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 40U]), _S214);
        accLo_0[5U] = _S248;
        float _S249 = fma(pj_4, attnHi_0(vw_69), _S215);
        accHi_0[5U] = _S249;
        uint vw_70 = (*(&kernelContext_0)->vs_0)[_S237 + 48U];
        float _S250 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 48U]), _S216);
        accLo_0[6U] = _S250;
        float _S251 = fma(pj_4, attnHi_0(vw_70), _S217);
        accHi_0[6U] = _S251;
        uint vw_71 = (*(&kernelContext_0)->vs_0)[_S237 + 56U];
        float _S252 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 56U]), _S218);
        accLo_0[7U] = _S252;
        float _S253 = fma(pj_4, attnHi_0(vw_71), _S219);
        accHi_0[7U] = _S253;
        uint vw_72 = (*(&kernelContext_0)->vs_0)[_S237 + 64U];
        float _S254 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 64U]), _S220);
        accLo_0[8U] = _S254;
        float _S255 = fma(pj_4, attnHi_0(vw_72), _S221);
        accHi_0[8U] = _S255;
        uint vw_73 = (*(&kernelContext_0)->vs_0)[_S237 + 72U];
        float _S256 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 72U]), _S222);
        accLo_0[9U] = _S256;
        float _S257 = fma(pj_4, attnHi_0(vw_73), _S223);
        accHi_0[9U] = _S257;
        uint vw_74 = (*(&kernelContext_0)->vs_0)[_S237 + 80U];
        float _S258 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 80U]), _S224);
        accLo_0[10U] = _S258;
        float _S259 = fma(pj_4, attnHi_0(vw_74), _S225);
        accHi_0[10U] = _S259;
        uint vw_75 = (*(&kernelContext_0)->vs_0)[_S237 + 88U];
        float _S260 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 88U]), _S226);
        accLo_0[11U] = _S260;
        float _S261 = fma(pj_4, attnHi_0(vw_75), _S227);
        accHi_0[11U] = _S261;
        uint vw_76 = (*(&kernelContext_0)->vs_0)[_S237 + 96U];
        float _S262 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 96U]), _S228);
        accLo_0[12U] = _S262;
        float _S263 = fma(pj_4, attnHi_0(vw_76), _S229);
        accHi_0[12U] = _S263;
        uint vw_77 = (*(&kernelContext_0)->vs_0)[_S237 + 104U];
        float _S264 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 104U]), _S230);
        accLo_0[13U] = _S264;
        float _S265 = fma(pj_4, attnHi_0(vw_77), _S231);
        accHi_0[13U] = _S265;
        uint vw_78 = (*(&kernelContext_0)->vs_0)[_S237 + 112U];
        float _S266 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 112U]), _S232);
        accLo_0[14U] = _S266;
        float _S267 = fma(pj_4, attnHi_0(vw_78), _S233);
        accHi_0[14U] = _S267;
        uint vw_79 = (*(&kernelContext_0)->vs_0)[_S237 + 120U];
        float _S268 = fma(pj_4, attnLo_0((*(&kernelContext_0)->vs_0)[_S237 + 120U]), _S234);
        accLo_0[15U] = _S268;
        float _S269 = fma(pj_4, attnHi_0(vw_79), _S235);
        accHi_0[15U] = _S269;
        float pj_5 = (*(&kernelContext_0)->ps_0)[_S54];
        float _S270 = _S236 + (*(&kernelContext_0)->ps_0)[_S54];
        uint _S271 = 645U + kk_0;
        uint vw_80 = (*(&kernelContext_0)->vs_0)[_S271];
        float _S272 = fma((*(&kernelContext_0)->ps_0)[_S54], attnLo_0((*(&kernelContext_0)->vs_0)[_S271]), _S238);
        accLo_0[0U] = _S272;
        float _S273 = fma(pj_5, attnHi_0(vw_80), _S239);
        accHi_0[0U] = _S273;
        uint vw_81 = (*(&kernelContext_0)->vs_0)[_S271 + 8U];
        float _S274 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 8U]), _S240);
        accLo_0[1U] = _S274;
        float _S275 = fma(pj_5, attnHi_0(vw_81), _S241);
        accHi_0[1U] = _S275;
        uint vw_82 = (*(&kernelContext_0)->vs_0)[_S271 + 16U];
        float _S276 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 16U]), _S242);
        accLo_0[2U] = _S276;
        float _S277 = fma(pj_5, attnHi_0(vw_82), _S243);
        accHi_0[2U] = _S277;
        uint vw_83 = (*(&kernelContext_0)->vs_0)[_S271 + 24U];
        float _S278 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 24U]), _S244);
        accLo_0[3U] = _S278;
        float _S279 = fma(pj_5, attnHi_0(vw_83), _S245);
        accHi_0[3U] = _S279;
        uint vw_84 = (*(&kernelContext_0)->vs_0)[_S271 + 32U];
        float _S280 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 32U]), _S246);
        accLo_0[4U] = _S280;
        float _S281 = fma(pj_5, attnHi_0(vw_84), _S247);
        accHi_0[4U] = _S281;
        uint vw_85 = (*(&kernelContext_0)->vs_0)[_S271 + 40U];
        float _S282 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 40U]), _S248);
        accLo_0[5U] = _S282;
        float _S283 = fma(pj_5, attnHi_0(vw_85), _S249);
        accHi_0[5U] = _S283;
        uint vw_86 = (*(&kernelContext_0)->vs_0)[_S271 + 48U];
        float _S284 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 48U]), _S250);
        accLo_0[6U] = _S284;
        float _S285 = fma(pj_5, attnHi_0(vw_86), _S251);
        accHi_0[6U] = _S285;
        uint vw_87 = (*(&kernelContext_0)->vs_0)[_S271 + 56U];
        float _S286 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 56U]), _S252);
        accLo_0[7U] = _S286;
        float _S287 = fma(pj_5, attnHi_0(vw_87), _S253);
        accHi_0[7U] = _S287;
        uint vw_88 = (*(&kernelContext_0)->vs_0)[_S271 + 64U];
        float _S288 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 64U]), _S254);
        accLo_0[8U] = _S288;
        float _S289 = fma(pj_5, attnHi_0(vw_88), _S255);
        accHi_0[8U] = _S289;
        uint vw_89 = (*(&kernelContext_0)->vs_0)[_S271 + 72U];
        float _S290 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 72U]), _S256);
        accLo_0[9U] = _S290;
        float _S291 = fma(pj_5, attnHi_0(vw_89), _S257);
        accHi_0[9U] = _S291;
        uint vw_90 = (*(&kernelContext_0)->vs_0)[_S271 + 80U];
        float _S292 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 80U]), _S258);
        accLo_0[10U] = _S292;
        float _S293 = fma(pj_5, attnHi_0(vw_90), _S259);
        accHi_0[10U] = _S293;
        uint vw_91 = (*(&kernelContext_0)->vs_0)[_S271 + 88U];
        float _S294 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 88U]), _S260);
        accLo_0[11U] = _S294;
        float _S295 = fma(pj_5, attnHi_0(vw_91), _S261);
        accHi_0[11U] = _S295;
        uint vw_92 = (*(&kernelContext_0)->vs_0)[_S271 + 96U];
        float _S296 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 96U]), _S262);
        accLo_0[12U] = _S296;
        float _S297 = fma(pj_5, attnHi_0(vw_92), _S263);
        accHi_0[12U] = _S297;
        uint vw_93 = (*(&kernelContext_0)->vs_0)[_S271 + 104U];
        float _S298 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 104U]), _S264);
        accLo_0[13U] = _S298;
        float _S299 = fma(pj_5, attnHi_0(vw_93), _S265);
        accHi_0[13U] = _S299;
        uint vw_94 = (*(&kernelContext_0)->vs_0)[_S271 + 112U];
        float _S300 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 112U]), _S266);
        accLo_0[14U] = _S300;
        float _S301 = fma(pj_5, attnHi_0(vw_94), _S267);
        accHi_0[14U] = _S301;
        uint vw_95 = (*(&kernelContext_0)->vs_0)[_S271 + 120U];
        float _S302 = fma(pj_5, attnLo_0((*(&kernelContext_0)->vs_0)[_S271 + 120U]), _S268);
        accLo_0[15U] = _S302;
        float _S303 = fma(pj_5, attnHi_0(vw_95), _S269);
        accHi_0[15U] = _S303;
        float pj_6 = (*(&kernelContext_0)->ps_0)[_S55];
        float _S304 = _S270 + (*(&kernelContext_0)->ps_0)[_S55];
        uint _S305 = 774U + kk_0;
        uint vw_96 = (*(&kernelContext_0)->vs_0)[_S305];
        float _S306 = fma((*(&kernelContext_0)->ps_0)[_S55], attnLo_0((*(&kernelContext_0)->vs_0)[_S305]), _S272);
        accLo_0[0U] = _S306;
        float _S307 = fma(pj_6, attnHi_0(vw_96), _S273);
        accHi_0[0U] = _S307;
        uint vw_97 = (*(&kernelContext_0)->vs_0)[_S305 + 8U];
        float _S308 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 8U]), _S274);
        accLo_0[1U] = _S308;
        float _S309 = fma(pj_6, attnHi_0(vw_97), _S275);
        accHi_0[1U] = _S309;
        uint vw_98 = (*(&kernelContext_0)->vs_0)[_S305 + 16U];
        float _S310 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 16U]), _S276);
        accLo_0[2U] = _S310;
        float _S311 = fma(pj_6, attnHi_0(vw_98), _S277);
        accHi_0[2U] = _S311;
        uint vw_99 = (*(&kernelContext_0)->vs_0)[_S305 + 24U];
        float _S312 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 24U]), _S278);
        accLo_0[3U] = _S312;
        float _S313 = fma(pj_6, attnHi_0(vw_99), _S279);
        accHi_0[3U] = _S313;
        uint vw_100 = (*(&kernelContext_0)->vs_0)[_S305 + 32U];
        float _S314 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 32U]), _S280);
        accLo_0[4U] = _S314;
        float _S315 = fma(pj_6, attnHi_0(vw_100), _S281);
        accHi_0[4U] = _S315;
        uint vw_101 = (*(&kernelContext_0)->vs_0)[_S305 + 40U];
        float _S316 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 40U]), _S282);
        accLo_0[5U] = _S316;
        float _S317 = fma(pj_6, attnHi_0(vw_101), _S283);
        accHi_0[5U] = _S317;
        uint vw_102 = (*(&kernelContext_0)->vs_0)[_S305 + 48U];
        float _S318 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 48U]), _S284);
        accLo_0[6U] = _S318;
        float _S319 = fma(pj_6, attnHi_0(vw_102), _S285);
        accHi_0[6U] = _S319;
        uint vw_103 = (*(&kernelContext_0)->vs_0)[_S305 + 56U];
        float _S320 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 56U]), _S286);
        accLo_0[7U] = _S320;
        float _S321 = fma(pj_6, attnHi_0(vw_103), _S287);
        accHi_0[7U] = _S321;
        uint vw_104 = (*(&kernelContext_0)->vs_0)[_S305 + 64U];
        float _S322 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 64U]), _S288);
        accLo_0[8U] = _S322;
        float _S323 = fma(pj_6, attnHi_0(vw_104), _S289);
        accHi_0[8U] = _S323;
        uint vw_105 = (*(&kernelContext_0)->vs_0)[_S305 + 72U];
        float _S324 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 72U]), _S290);
        accLo_0[9U] = _S324;
        float _S325 = fma(pj_6, attnHi_0(vw_105), _S291);
        accHi_0[9U] = _S325;
        uint vw_106 = (*(&kernelContext_0)->vs_0)[_S305 + 80U];
        float _S326 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 80U]), _S292);
        accLo_0[10U] = _S326;
        float _S327 = fma(pj_6, attnHi_0(vw_106), _S293);
        accHi_0[10U] = _S327;
        uint vw_107 = (*(&kernelContext_0)->vs_0)[_S305 + 88U];
        float _S328 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 88U]), _S294);
        accLo_0[11U] = _S328;
        float _S329 = fma(pj_6, attnHi_0(vw_107), _S295);
        accHi_0[11U] = _S329;
        uint vw_108 = (*(&kernelContext_0)->vs_0)[_S305 + 96U];
        float _S330 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 96U]), _S296);
        accLo_0[12U] = _S330;
        float _S331 = fma(pj_6, attnHi_0(vw_108), _S297);
        accHi_0[12U] = _S331;
        uint vw_109 = (*(&kernelContext_0)->vs_0)[_S305 + 104U];
        float _S332 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 104U]), _S298);
        accLo_0[13U] = _S332;
        float _S333 = fma(pj_6, attnHi_0(vw_109), _S299);
        accHi_0[13U] = _S333;
        uint vw_110 = (*(&kernelContext_0)->vs_0)[_S305 + 112U];
        float _S334 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 112U]), _S300);
        accLo_0[14U] = _S334;
        float _S335 = fma(pj_6, attnHi_0(vw_110), _S301);
        accHi_0[14U] = _S335;
        uint vw_111 = (*(&kernelContext_0)->vs_0)[_S305 + 120U];
        float _S336 = fma(pj_6, attnLo_0((*(&kernelContext_0)->vs_0)[_S305 + 120U]), _S302);
        accLo_0[15U] = _S336;
        float _S337 = fma(pj_6, attnHi_0(vw_111), _S303);
        accHi_0[15U] = _S337;
        float pj_7 = (*(&kernelContext_0)->ps_0)[_S56];
        float _S338 = _S304 + (*(&kernelContext_0)->ps_0)[_S56];
        uint _S339 = 903U + kk_0;
        uint vw_112 = (*(&kernelContext_0)->vs_0)[_S339];
        float _S340 = fma((*(&kernelContext_0)->ps_0)[_S56], attnLo_0((*(&kernelContext_0)->vs_0)[_S339]), _S306);
        accLo_0[0U] = _S340;
        float _S341 = fma(pj_7, attnHi_0(vw_112), _S307);
        accHi_0[0U] = _S341;
        uint vw_113 = (*(&kernelContext_0)->vs_0)[_S339 + 8U];
        float _S342 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 8U]), _S308);
        accLo_0[1U] = _S342;
        float _S343 = fma(pj_7, attnHi_0(vw_113), _S309);
        accHi_0[1U] = _S343;
        uint vw_114 = (*(&kernelContext_0)->vs_0)[_S339 + 16U];
        float _S344 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 16U]), _S310);
        accLo_0[2U] = _S344;
        float _S345 = fma(pj_7, attnHi_0(vw_114), _S311);
        accHi_0[2U] = _S345;
        uint vw_115 = (*(&kernelContext_0)->vs_0)[_S339 + 24U];
        float _S346 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 24U]), _S312);
        accLo_0[3U] = _S346;
        float _S347 = fma(pj_7, attnHi_0(vw_115), _S313);
        accHi_0[3U] = _S347;
        uint vw_116 = (*(&kernelContext_0)->vs_0)[_S339 + 32U];
        float _S348 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 32U]), _S314);
        accLo_0[4U] = _S348;
        float _S349 = fma(pj_7, attnHi_0(vw_116), _S315);
        accHi_0[4U] = _S349;
        uint vw_117 = (*(&kernelContext_0)->vs_0)[_S339 + 40U];
        float _S350 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 40U]), _S316);
        accLo_0[5U] = _S350;
        float _S351 = fma(pj_7, attnHi_0(vw_117), _S317);
        accHi_0[5U] = _S351;
        uint vw_118 = (*(&kernelContext_0)->vs_0)[_S339 + 48U];
        float _S352 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 48U]), _S318);
        accLo_0[6U] = _S352;
        float _S353 = fma(pj_7, attnHi_0(vw_118), _S319);
        accHi_0[6U] = _S353;
        uint vw_119 = (*(&kernelContext_0)->vs_0)[_S339 + 56U];
        float _S354 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 56U]), _S320);
        accLo_0[7U] = _S354;
        float _S355 = fma(pj_7, attnHi_0(vw_119), _S321);
        accHi_0[7U] = _S355;
        uint vw_120 = (*(&kernelContext_0)->vs_0)[_S339 + 64U];
        float _S356 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 64U]), _S322);
        accLo_0[8U] = _S356;
        float _S357 = fma(pj_7, attnHi_0(vw_120), _S323);
        accHi_0[8U] = _S357;
        uint vw_121 = (*(&kernelContext_0)->vs_0)[_S339 + 72U];
        float _S358 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 72U]), _S324);
        accLo_0[9U] = _S358;
        float _S359 = fma(pj_7, attnHi_0(vw_121), _S325);
        accHi_0[9U] = _S359;
        uint vw_122 = (*(&kernelContext_0)->vs_0)[_S339 + 80U];
        float _S360 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 80U]), _S326);
        accLo_0[10U] = _S360;
        float _S361 = fma(pj_7, attnHi_0(vw_122), _S327);
        accHi_0[10U] = _S361;
        uint vw_123 = (*(&kernelContext_0)->vs_0)[_S339 + 88U];
        float _S362 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 88U]), _S328);
        accLo_0[11U] = _S362;
        float _S363 = fma(pj_7, attnHi_0(vw_123), _S329);
        accHi_0[11U] = _S363;
        uint vw_124 = (*(&kernelContext_0)->vs_0)[_S339 + 96U];
        float _S364 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 96U]), _S330);
        accLo_0[12U] = _S364;
        float _S365 = fma(pj_7, attnHi_0(vw_124), _S331);
        accHi_0[12U] = _S365;
        uint vw_125 = (*(&kernelContext_0)->vs_0)[_S339 + 104U];
        float _S366 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 104U]), _S332);
        accLo_0[13U] = _S366;
        float _S367 = fma(pj_7, attnHi_0(vw_125), _S333);
        accHi_0[13U] = _S367;
        uint vw_126 = (*(&kernelContext_0)->vs_0)[_S339 + 112U];
        float _S368 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 112U]), _S334);
        accLo_0[14U] = _S368;
        float _S369 = fma(pj_7, attnHi_0(vw_126), _S335);
        accHi_0[14U] = _S369;
        uint vw_127 = (*(&kernelContext_0)->vs_0)[_S339 + 120U];
        float _S370 = fma(pj_7, attnLo_0((*(&kernelContext_0)->vs_0)[_S339 + 120U]), _S336);
        accLo_0[15U] = _S370;
        float _S371 = fma(pj_7, attnHi_0(vw_127), _S337);
        accHi_0[15U] = _S371;
        float pj_8 = (*(&kernelContext_0)->ps_0)[_S57];
        float _S372 = _S338 + (*(&kernelContext_0)->ps_0)[_S57];
        uint _S373 = 1032U + kk_0;
        uint vw_128 = (*(&kernelContext_0)->vs_0)[_S373];
        float _S374 = fma((*(&kernelContext_0)->ps_0)[_S57], attnLo_0((*(&kernelContext_0)->vs_0)[_S373]), _S340);
        accLo_0[0U] = _S374;
        float _S375 = fma(pj_8, attnHi_0(vw_128), _S341);
        accHi_0[0U] = _S375;
        uint vw_129 = (*(&kernelContext_0)->vs_0)[_S373 + 8U];
        float _S376 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 8U]), _S342);
        accLo_0[1U] = _S376;
        float _S377 = fma(pj_8, attnHi_0(vw_129), _S343);
        accHi_0[1U] = _S377;
        uint vw_130 = (*(&kernelContext_0)->vs_0)[_S373 + 16U];
        float _S378 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 16U]), _S344);
        accLo_0[2U] = _S378;
        float _S379 = fma(pj_8, attnHi_0(vw_130), _S345);
        accHi_0[2U] = _S379;
        uint vw_131 = (*(&kernelContext_0)->vs_0)[_S373 + 24U];
        float _S380 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 24U]), _S346);
        accLo_0[3U] = _S380;
        float _S381 = fma(pj_8, attnHi_0(vw_131), _S347);
        accHi_0[3U] = _S381;
        uint vw_132 = (*(&kernelContext_0)->vs_0)[_S373 + 32U];
        float _S382 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 32U]), _S348);
        accLo_0[4U] = _S382;
        float _S383 = fma(pj_8, attnHi_0(vw_132), _S349);
        accHi_0[4U] = _S383;
        uint vw_133 = (*(&kernelContext_0)->vs_0)[_S373 + 40U];
        float _S384 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 40U]), _S350);
        accLo_0[5U] = _S384;
        float _S385 = fma(pj_8, attnHi_0(vw_133), _S351);
        accHi_0[5U] = _S385;
        uint vw_134 = (*(&kernelContext_0)->vs_0)[_S373 + 48U];
        float _S386 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 48U]), _S352);
        accLo_0[6U] = _S386;
        float _S387 = fma(pj_8, attnHi_0(vw_134), _S353);
        accHi_0[6U] = _S387;
        uint vw_135 = (*(&kernelContext_0)->vs_0)[_S373 + 56U];
        float _S388 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 56U]), _S354);
        accLo_0[7U] = _S388;
        float _S389 = fma(pj_8, attnHi_0(vw_135), _S355);
        accHi_0[7U] = _S389;
        uint vw_136 = (*(&kernelContext_0)->vs_0)[_S373 + 64U];
        float _S390 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 64U]), _S356);
        accLo_0[8U] = _S390;
        float _S391 = fma(pj_8, attnHi_0(vw_136), _S357);
        accHi_0[8U] = _S391;
        uint vw_137 = (*(&kernelContext_0)->vs_0)[_S373 + 72U];
        float _S392 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 72U]), _S358);
        accLo_0[9U] = _S392;
        float _S393 = fma(pj_8, attnHi_0(vw_137), _S359);
        accHi_0[9U] = _S393;
        uint vw_138 = (*(&kernelContext_0)->vs_0)[_S373 + 80U];
        float _S394 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 80U]), _S360);
        accLo_0[10U] = _S394;
        float _S395 = fma(pj_8, attnHi_0(vw_138), _S361);
        accHi_0[10U] = _S395;
        uint vw_139 = (*(&kernelContext_0)->vs_0)[_S373 + 88U];
        float _S396 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 88U]), _S362);
        accLo_0[11U] = _S396;
        float _S397 = fma(pj_8, attnHi_0(vw_139), _S363);
        accHi_0[11U] = _S397;
        uint vw_140 = (*(&kernelContext_0)->vs_0)[_S373 + 96U];
        float _S398 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 96U]), _S364);
        accLo_0[12U] = _S398;
        float _S399 = fma(pj_8, attnHi_0(vw_140), _S365);
        accHi_0[12U] = _S399;
        uint vw_141 = (*(&kernelContext_0)->vs_0)[_S373 + 104U];
        float _S400 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 104U]), _S366);
        accLo_0[13U] = _S400;
        float _S401 = fma(pj_8, attnHi_0(vw_141), _S367);
        accHi_0[13U] = _S401;
        uint vw_142 = (*(&kernelContext_0)->vs_0)[_S373 + 112U];
        float _S402 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 112U]), _S368);
        accLo_0[14U] = _S402;
        float _S403 = fma(pj_8, attnHi_0(vw_142), _S369);
        accHi_0[14U] = _S403;
        uint vw_143 = (*(&kernelContext_0)->vs_0)[_S373 + 120U];
        float _S404 = fma(pj_8, attnLo_0((*(&kernelContext_0)->vs_0)[_S373 + 120U]), _S370);
        accLo_0[15U] = _S404;
        float _S405 = fma(pj_8, attnHi_0(vw_143), _S371);
        accHi_0[15U] = _S405;
        float pj_9 = (*(&kernelContext_0)->ps_0)[_S58];
        float _S406 = _S372 + (*(&kernelContext_0)->ps_0)[_S58];
        uint _S407 = 1161U + kk_0;
        uint vw_144 = (*(&kernelContext_0)->vs_0)[_S407];
        float _S408 = fma((*(&kernelContext_0)->ps_0)[_S58], attnLo_0((*(&kernelContext_0)->vs_0)[_S407]), _S374);
        accLo_0[0U] = _S408;
        float _S409 = fma(pj_9, attnHi_0(vw_144), _S375);
        accHi_0[0U] = _S409;
        uint vw_145 = (*(&kernelContext_0)->vs_0)[_S407 + 8U];
        float _S410 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 8U]), _S376);
        accLo_0[1U] = _S410;
        float _S411 = fma(pj_9, attnHi_0(vw_145), _S377);
        accHi_0[1U] = _S411;
        uint vw_146 = (*(&kernelContext_0)->vs_0)[_S407 + 16U];
        float _S412 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 16U]), _S378);
        accLo_0[2U] = _S412;
        float _S413 = fma(pj_9, attnHi_0(vw_146), _S379);
        accHi_0[2U] = _S413;
        uint vw_147 = (*(&kernelContext_0)->vs_0)[_S407 + 24U];
        float _S414 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 24U]), _S380);
        accLo_0[3U] = _S414;
        float _S415 = fma(pj_9, attnHi_0(vw_147), _S381);
        accHi_0[3U] = _S415;
        uint vw_148 = (*(&kernelContext_0)->vs_0)[_S407 + 32U];
        float _S416 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 32U]), _S382);
        accLo_0[4U] = _S416;
        float _S417 = fma(pj_9, attnHi_0(vw_148), _S383);
        accHi_0[4U] = _S417;
        uint vw_149 = (*(&kernelContext_0)->vs_0)[_S407 + 40U];
        float _S418 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 40U]), _S384);
        accLo_0[5U] = _S418;
        float _S419 = fma(pj_9, attnHi_0(vw_149), _S385);
        accHi_0[5U] = _S419;
        uint vw_150 = (*(&kernelContext_0)->vs_0)[_S407 + 48U];
        float _S420 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 48U]), _S386);
        accLo_0[6U] = _S420;
        float _S421 = fma(pj_9, attnHi_0(vw_150), _S387);
        accHi_0[6U] = _S421;
        uint vw_151 = (*(&kernelContext_0)->vs_0)[_S407 + 56U];
        float _S422 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 56U]), _S388);
        accLo_0[7U] = _S422;
        float _S423 = fma(pj_9, attnHi_0(vw_151), _S389);
        accHi_0[7U] = _S423;
        uint vw_152 = (*(&kernelContext_0)->vs_0)[_S407 + 64U];
        float _S424 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 64U]), _S390);
        accLo_0[8U] = _S424;
        float _S425 = fma(pj_9, attnHi_0(vw_152), _S391);
        accHi_0[8U] = _S425;
        uint vw_153 = (*(&kernelContext_0)->vs_0)[_S407 + 72U];
        float _S426 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 72U]), _S392);
        accLo_0[9U] = _S426;
        float _S427 = fma(pj_9, attnHi_0(vw_153), _S393);
        accHi_0[9U] = _S427;
        uint vw_154 = (*(&kernelContext_0)->vs_0)[_S407 + 80U];
        float _S428 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 80U]), _S394);
        accLo_0[10U] = _S428;
        float _S429 = fma(pj_9, attnHi_0(vw_154), _S395);
        accHi_0[10U] = _S429;
        uint vw_155 = (*(&kernelContext_0)->vs_0)[_S407 + 88U];
        float _S430 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 88U]), _S396);
        accLo_0[11U] = _S430;
        float _S431 = fma(pj_9, attnHi_0(vw_155), _S397);
        accHi_0[11U] = _S431;
        uint vw_156 = (*(&kernelContext_0)->vs_0)[_S407 + 96U];
        float _S432 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 96U]), _S398);
        accLo_0[12U] = _S432;
        float _S433 = fma(pj_9, attnHi_0(vw_156), _S399);
        accHi_0[12U] = _S433;
        uint vw_157 = (*(&kernelContext_0)->vs_0)[_S407 + 104U];
        float _S434 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 104U]), _S400);
        accLo_0[13U] = _S434;
        float _S435 = fma(pj_9, attnHi_0(vw_157), _S401);
        accHi_0[13U] = _S435;
        uint vw_158 = (*(&kernelContext_0)->vs_0)[_S407 + 112U];
        float _S436 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 112U]), _S402);
        accLo_0[14U] = _S436;
        float _S437 = fma(pj_9, attnHi_0(vw_158), _S403);
        accHi_0[14U] = _S437;
        uint vw_159 = (*(&kernelContext_0)->vs_0)[_S407 + 120U];
        float _S438 = fma(pj_9, attnLo_0((*(&kernelContext_0)->vs_0)[_S407 + 120U]), _S404);
        accLo_0[15U] = _S438;
        float _S439 = fma(pj_9, attnHi_0(vw_159), _S405);
        accHi_0[15U] = _S439;
        float pj_10 = (*(&kernelContext_0)->ps_0)[_S59];
        float _S440 = _S406 + (*(&kernelContext_0)->ps_0)[_S59];
        uint _S441 = 1290U + kk_0;
        uint vw_160 = (*(&kernelContext_0)->vs_0)[_S441];
        float _S442 = fma((*(&kernelContext_0)->ps_0)[_S59], attnLo_0((*(&kernelContext_0)->vs_0)[_S441]), _S408);
        accLo_0[0U] = _S442;
        float _S443 = fma(pj_10, attnHi_0(vw_160), _S409);
        accHi_0[0U] = _S443;
        uint vw_161 = (*(&kernelContext_0)->vs_0)[_S441 + 8U];
        float _S444 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 8U]), _S410);
        accLo_0[1U] = _S444;
        float _S445 = fma(pj_10, attnHi_0(vw_161), _S411);
        accHi_0[1U] = _S445;
        uint vw_162 = (*(&kernelContext_0)->vs_0)[_S441 + 16U];
        float _S446 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 16U]), _S412);
        accLo_0[2U] = _S446;
        float _S447 = fma(pj_10, attnHi_0(vw_162), _S413);
        accHi_0[2U] = _S447;
        uint vw_163 = (*(&kernelContext_0)->vs_0)[_S441 + 24U];
        float _S448 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 24U]), _S414);
        accLo_0[3U] = _S448;
        float _S449 = fma(pj_10, attnHi_0(vw_163), _S415);
        accHi_0[3U] = _S449;
        uint vw_164 = (*(&kernelContext_0)->vs_0)[_S441 + 32U];
        float _S450 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 32U]), _S416);
        accLo_0[4U] = _S450;
        float _S451 = fma(pj_10, attnHi_0(vw_164), _S417);
        accHi_0[4U] = _S451;
        uint vw_165 = (*(&kernelContext_0)->vs_0)[_S441 + 40U];
        float _S452 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 40U]), _S418);
        accLo_0[5U] = _S452;
        float _S453 = fma(pj_10, attnHi_0(vw_165), _S419);
        accHi_0[5U] = _S453;
        uint vw_166 = (*(&kernelContext_0)->vs_0)[_S441 + 48U];
        float _S454 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 48U]), _S420);
        accLo_0[6U] = _S454;
        float _S455 = fma(pj_10, attnHi_0(vw_166), _S421);
        accHi_0[6U] = _S455;
        uint vw_167 = (*(&kernelContext_0)->vs_0)[_S441 + 56U];
        float _S456 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 56U]), _S422);
        accLo_0[7U] = _S456;
        float _S457 = fma(pj_10, attnHi_0(vw_167), _S423);
        accHi_0[7U] = _S457;
        uint vw_168 = (*(&kernelContext_0)->vs_0)[_S441 + 64U];
        float _S458 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 64U]), _S424);
        accLo_0[8U] = _S458;
        float _S459 = fma(pj_10, attnHi_0(vw_168), _S425);
        accHi_0[8U] = _S459;
        uint vw_169 = (*(&kernelContext_0)->vs_0)[_S441 + 72U];
        float _S460 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 72U]), _S426);
        accLo_0[9U] = _S460;
        float _S461 = fma(pj_10, attnHi_0(vw_169), _S427);
        accHi_0[9U] = _S461;
        uint vw_170 = (*(&kernelContext_0)->vs_0)[_S441 + 80U];
        float _S462 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 80U]), _S428);
        accLo_0[10U] = _S462;
        float _S463 = fma(pj_10, attnHi_0(vw_170), _S429);
        accHi_0[10U] = _S463;
        uint vw_171 = (*(&kernelContext_0)->vs_0)[_S441 + 88U];
        float _S464 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 88U]), _S430);
        accLo_0[11U] = _S464;
        float _S465 = fma(pj_10, attnHi_0(vw_171), _S431);
        accHi_0[11U] = _S465;
        uint vw_172 = (*(&kernelContext_0)->vs_0)[_S441 + 96U];
        float _S466 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 96U]), _S432);
        accLo_0[12U] = _S466;
        float _S467 = fma(pj_10, attnHi_0(vw_172), _S433);
        accHi_0[12U] = _S467;
        uint vw_173 = (*(&kernelContext_0)->vs_0)[_S441 + 104U];
        float _S468 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 104U]), _S434);
        accLo_0[13U] = _S468;
        float _S469 = fma(pj_10, attnHi_0(vw_173), _S435);
        accHi_0[13U] = _S469;
        uint vw_174 = (*(&kernelContext_0)->vs_0)[_S441 + 112U];
        float _S470 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 112U]), _S436);
        accLo_0[14U] = _S470;
        float _S471 = fma(pj_10, attnHi_0(vw_174), _S437);
        accHi_0[14U] = _S471;
        uint vw_175 = (*(&kernelContext_0)->vs_0)[_S441 + 120U];
        float _S472 = fma(pj_10, attnLo_0((*(&kernelContext_0)->vs_0)[_S441 + 120U]), _S438);
        accLo_0[15U] = _S472;
        float _S473 = fma(pj_10, attnHi_0(vw_175), _S439);
        accHi_0[15U] = _S473;
        float pj_11 = (*(&kernelContext_0)->ps_0)[_S60];
        float _S474 = _S440 + (*(&kernelContext_0)->ps_0)[_S60];
        uint _S475 = 1419U + kk_0;
        uint vw_176 = (*(&kernelContext_0)->vs_0)[_S475];
        float _S476 = fma((*(&kernelContext_0)->ps_0)[_S60], attnLo_0((*(&kernelContext_0)->vs_0)[_S475]), _S442);
        accLo_0[0U] = _S476;
        float _S477 = fma(pj_11, attnHi_0(vw_176), _S443);
        accHi_0[0U] = _S477;
        uint vw_177 = (*(&kernelContext_0)->vs_0)[_S475 + 8U];
        float _S478 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 8U]), _S444);
        accLo_0[1U] = _S478;
        float _S479 = fma(pj_11, attnHi_0(vw_177), _S445);
        accHi_0[1U] = _S479;
        uint vw_178 = (*(&kernelContext_0)->vs_0)[_S475 + 16U];
        float _S480 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 16U]), _S446);
        accLo_0[2U] = _S480;
        float _S481 = fma(pj_11, attnHi_0(vw_178), _S447);
        accHi_0[2U] = _S481;
        uint vw_179 = (*(&kernelContext_0)->vs_0)[_S475 + 24U];
        float _S482 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 24U]), _S448);
        accLo_0[3U] = _S482;
        float _S483 = fma(pj_11, attnHi_0(vw_179), _S449);
        accHi_0[3U] = _S483;
        uint vw_180 = (*(&kernelContext_0)->vs_0)[_S475 + 32U];
        float _S484 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 32U]), _S450);
        accLo_0[4U] = _S484;
        float _S485 = fma(pj_11, attnHi_0(vw_180), _S451);
        accHi_0[4U] = _S485;
        uint vw_181 = (*(&kernelContext_0)->vs_0)[_S475 + 40U];
        float _S486 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 40U]), _S452);
        accLo_0[5U] = _S486;
        float _S487 = fma(pj_11, attnHi_0(vw_181), _S453);
        accHi_0[5U] = _S487;
        uint vw_182 = (*(&kernelContext_0)->vs_0)[_S475 + 48U];
        float _S488 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 48U]), _S454);
        accLo_0[6U] = _S488;
        float _S489 = fma(pj_11, attnHi_0(vw_182), _S455);
        accHi_0[6U] = _S489;
        uint vw_183 = (*(&kernelContext_0)->vs_0)[_S475 + 56U];
        float _S490 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 56U]), _S456);
        accLo_0[7U] = _S490;
        float _S491 = fma(pj_11, attnHi_0(vw_183), _S457);
        accHi_0[7U] = _S491;
        uint vw_184 = (*(&kernelContext_0)->vs_0)[_S475 + 64U];
        float _S492 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 64U]), _S458);
        accLo_0[8U] = _S492;
        float _S493 = fma(pj_11, attnHi_0(vw_184), _S459);
        accHi_0[8U] = _S493;
        uint vw_185 = (*(&kernelContext_0)->vs_0)[_S475 + 72U];
        float _S494 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 72U]), _S460);
        accLo_0[9U] = _S494;
        float _S495 = fma(pj_11, attnHi_0(vw_185), _S461);
        accHi_0[9U] = _S495;
        uint vw_186 = (*(&kernelContext_0)->vs_0)[_S475 + 80U];
        float _S496 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 80U]), _S462);
        accLo_0[10U] = _S496;
        float _S497 = fma(pj_11, attnHi_0(vw_186), _S463);
        accHi_0[10U] = _S497;
        uint vw_187 = (*(&kernelContext_0)->vs_0)[_S475 + 88U];
        float _S498 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 88U]), _S464);
        accLo_0[11U] = _S498;
        float _S499 = fma(pj_11, attnHi_0(vw_187), _S465);
        accHi_0[11U] = _S499;
        uint vw_188 = (*(&kernelContext_0)->vs_0)[_S475 + 96U];
        float _S500 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 96U]), _S466);
        accLo_0[12U] = _S500;
        float _S501 = fma(pj_11, attnHi_0(vw_188), _S467);
        accHi_0[12U] = _S501;
        uint vw_189 = (*(&kernelContext_0)->vs_0)[_S475 + 104U];
        float _S502 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 104U]), _S468);
        accLo_0[13U] = _S502;
        float _S503 = fma(pj_11, attnHi_0(vw_189), _S469);
        accHi_0[13U] = _S503;
        uint vw_190 = (*(&kernelContext_0)->vs_0)[_S475 + 112U];
        float _S504 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 112U]), _S470);
        accLo_0[14U] = _S504;
        float _S505 = fma(pj_11, attnHi_0(vw_190), _S471);
        accHi_0[14U] = _S505;
        uint vw_191 = (*(&kernelContext_0)->vs_0)[_S475 + 120U];
        float _S506 = fma(pj_11, attnLo_0((*(&kernelContext_0)->vs_0)[_S475 + 120U]), _S472);
        accLo_0[15U] = _S506;
        float _S507 = fma(pj_11, attnHi_0(vw_191), _S473);
        accHi_0[15U] = _S507;
        float pj_12 = (*(&kernelContext_0)->ps_0)[_S61];
        float _S508 = _S474 + (*(&kernelContext_0)->ps_0)[_S61];
        uint _S509 = 1548U + kk_0;
        uint vw_192 = (*(&kernelContext_0)->vs_0)[_S509];
        float _S510 = fma((*(&kernelContext_0)->ps_0)[_S61], attnLo_0((*(&kernelContext_0)->vs_0)[_S509]), _S476);
        accLo_0[0U] = _S510;
        float _S511 = fma(pj_12, attnHi_0(vw_192), _S477);
        accHi_0[0U] = _S511;
        uint vw_193 = (*(&kernelContext_0)->vs_0)[_S509 + 8U];
        float _S512 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 8U]), _S478);
        accLo_0[1U] = _S512;
        float _S513 = fma(pj_12, attnHi_0(vw_193), _S479);
        accHi_0[1U] = _S513;
        uint vw_194 = (*(&kernelContext_0)->vs_0)[_S509 + 16U];
        float _S514 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 16U]), _S480);
        accLo_0[2U] = _S514;
        float _S515 = fma(pj_12, attnHi_0(vw_194), _S481);
        accHi_0[2U] = _S515;
        uint vw_195 = (*(&kernelContext_0)->vs_0)[_S509 + 24U];
        float _S516 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 24U]), _S482);
        accLo_0[3U] = _S516;
        float _S517 = fma(pj_12, attnHi_0(vw_195), _S483);
        accHi_0[3U] = _S517;
        uint vw_196 = (*(&kernelContext_0)->vs_0)[_S509 + 32U];
        float _S518 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 32U]), _S484);
        accLo_0[4U] = _S518;
        float _S519 = fma(pj_12, attnHi_0(vw_196), _S485);
        accHi_0[4U] = _S519;
        uint vw_197 = (*(&kernelContext_0)->vs_0)[_S509 + 40U];
        float _S520 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 40U]), _S486);
        accLo_0[5U] = _S520;
        float _S521 = fma(pj_12, attnHi_0(vw_197), _S487);
        accHi_0[5U] = _S521;
        uint vw_198 = (*(&kernelContext_0)->vs_0)[_S509 + 48U];
        float _S522 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 48U]), _S488);
        accLo_0[6U] = _S522;
        float _S523 = fma(pj_12, attnHi_0(vw_198), _S489);
        accHi_0[6U] = _S523;
        uint vw_199 = (*(&kernelContext_0)->vs_0)[_S509 + 56U];
        float _S524 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 56U]), _S490);
        accLo_0[7U] = _S524;
        float _S525 = fma(pj_12, attnHi_0(vw_199), _S491);
        accHi_0[7U] = _S525;
        uint vw_200 = (*(&kernelContext_0)->vs_0)[_S509 + 64U];
        float _S526 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 64U]), _S492);
        accLo_0[8U] = _S526;
        float _S527 = fma(pj_12, attnHi_0(vw_200), _S493);
        accHi_0[8U] = _S527;
        uint vw_201 = (*(&kernelContext_0)->vs_0)[_S509 + 72U];
        float _S528 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 72U]), _S494);
        accLo_0[9U] = _S528;
        float _S529 = fma(pj_12, attnHi_0(vw_201), _S495);
        accHi_0[9U] = _S529;
        uint vw_202 = (*(&kernelContext_0)->vs_0)[_S509 + 80U];
        float _S530 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 80U]), _S496);
        accLo_0[10U] = _S530;
        float _S531 = fma(pj_12, attnHi_0(vw_202), _S497);
        accHi_0[10U] = _S531;
        uint vw_203 = (*(&kernelContext_0)->vs_0)[_S509 + 88U];
        float _S532 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 88U]), _S498);
        accLo_0[11U] = _S532;
        float _S533 = fma(pj_12, attnHi_0(vw_203), _S499);
        accHi_0[11U] = _S533;
        uint vw_204 = (*(&kernelContext_0)->vs_0)[_S509 + 96U];
        float _S534 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 96U]), _S500);
        accLo_0[12U] = _S534;
        float _S535 = fma(pj_12, attnHi_0(vw_204), _S501);
        accHi_0[12U] = _S535;
        uint vw_205 = (*(&kernelContext_0)->vs_0)[_S509 + 104U];
        float _S536 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 104U]), _S502);
        accLo_0[13U] = _S536;
        float _S537 = fma(pj_12, attnHi_0(vw_205), _S503);
        accHi_0[13U] = _S537;
        uint vw_206 = (*(&kernelContext_0)->vs_0)[_S509 + 112U];
        float _S538 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 112U]), _S504);
        accLo_0[14U] = _S538;
        float _S539 = fma(pj_12, attnHi_0(vw_206), _S505);
        accHi_0[14U] = _S539;
        uint vw_207 = (*(&kernelContext_0)->vs_0)[_S509 + 120U];
        float _S540 = fma(pj_12, attnLo_0((*(&kernelContext_0)->vs_0)[_S509 + 120U]), _S506);
        accLo_0[15U] = _S540;
        float _S541 = fma(pj_12, attnHi_0(vw_207), _S507);
        accHi_0[15U] = _S541;
        float pj_13 = (*(&kernelContext_0)->ps_0)[_S62];
        float _S542 = _S508 + (*(&kernelContext_0)->ps_0)[_S62];
        uint _S543 = 1677U + kk_0;
        uint vw_208 = (*(&kernelContext_0)->vs_0)[_S543];
        float _S544 = fma((*(&kernelContext_0)->ps_0)[_S62], attnLo_0((*(&kernelContext_0)->vs_0)[_S543]), _S510);
        accLo_0[0U] = _S544;
        float _S545 = fma(pj_13, attnHi_0(vw_208), _S511);
        accHi_0[0U] = _S545;
        uint vw_209 = (*(&kernelContext_0)->vs_0)[_S543 + 8U];
        float _S546 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 8U]), _S512);
        accLo_0[1U] = _S546;
        float _S547 = fma(pj_13, attnHi_0(vw_209), _S513);
        accHi_0[1U] = _S547;
        uint vw_210 = (*(&kernelContext_0)->vs_0)[_S543 + 16U];
        float _S548 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 16U]), _S514);
        accLo_0[2U] = _S548;
        float _S549 = fma(pj_13, attnHi_0(vw_210), _S515);
        accHi_0[2U] = _S549;
        uint vw_211 = (*(&kernelContext_0)->vs_0)[_S543 + 24U];
        float _S550 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 24U]), _S516);
        accLo_0[3U] = _S550;
        float _S551 = fma(pj_13, attnHi_0(vw_211), _S517);
        accHi_0[3U] = _S551;
        uint vw_212 = (*(&kernelContext_0)->vs_0)[_S543 + 32U];
        float _S552 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 32U]), _S518);
        accLo_0[4U] = _S552;
        float _S553 = fma(pj_13, attnHi_0(vw_212), _S519);
        accHi_0[4U] = _S553;
        uint vw_213 = (*(&kernelContext_0)->vs_0)[_S543 + 40U];
        float _S554 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 40U]), _S520);
        accLo_0[5U] = _S554;
        float _S555 = fma(pj_13, attnHi_0(vw_213), _S521);
        accHi_0[5U] = _S555;
        uint vw_214 = (*(&kernelContext_0)->vs_0)[_S543 + 48U];
        float _S556 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 48U]), _S522);
        accLo_0[6U] = _S556;
        float _S557 = fma(pj_13, attnHi_0(vw_214), _S523);
        accHi_0[6U] = _S557;
        uint vw_215 = (*(&kernelContext_0)->vs_0)[_S543 + 56U];
        float _S558 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 56U]), _S524);
        accLo_0[7U] = _S558;
        float _S559 = fma(pj_13, attnHi_0(vw_215), _S525);
        accHi_0[7U] = _S559;
        uint vw_216 = (*(&kernelContext_0)->vs_0)[_S543 + 64U];
        float _S560 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 64U]), _S526);
        accLo_0[8U] = _S560;
        float _S561 = fma(pj_13, attnHi_0(vw_216), _S527);
        accHi_0[8U] = _S561;
        uint vw_217 = (*(&kernelContext_0)->vs_0)[_S543 + 72U];
        float _S562 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 72U]), _S528);
        accLo_0[9U] = _S562;
        float _S563 = fma(pj_13, attnHi_0(vw_217), _S529);
        accHi_0[9U] = _S563;
        uint vw_218 = (*(&kernelContext_0)->vs_0)[_S543 + 80U];
        float _S564 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 80U]), _S530);
        accLo_0[10U] = _S564;
        float _S565 = fma(pj_13, attnHi_0(vw_218), _S531);
        accHi_0[10U] = _S565;
        uint vw_219 = (*(&kernelContext_0)->vs_0)[_S543 + 88U];
        float _S566 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 88U]), _S532);
        accLo_0[11U] = _S566;
        float _S567 = fma(pj_13, attnHi_0(vw_219), _S533);
        accHi_0[11U] = _S567;
        uint vw_220 = (*(&kernelContext_0)->vs_0)[_S543 + 96U];
        float _S568 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 96U]), _S534);
        accLo_0[12U] = _S568;
        float _S569 = fma(pj_13, attnHi_0(vw_220), _S535);
        accHi_0[12U] = _S569;
        uint vw_221 = (*(&kernelContext_0)->vs_0)[_S543 + 104U];
        float _S570 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 104U]), _S536);
        accLo_0[13U] = _S570;
        float _S571 = fma(pj_13, attnHi_0(vw_221), _S537);
        accHi_0[13U] = _S571;
        uint vw_222 = (*(&kernelContext_0)->vs_0)[_S543 + 112U];
        float _S572 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 112U]), _S538);
        accLo_0[14U] = _S572;
        float _S573 = fma(pj_13, attnHi_0(vw_222), _S539);
        accHi_0[14U] = _S573;
        uint vw_223 = (*(&kernelContext_0)->vs_0)[_S543 + 120U];
        float _S574 = fma(pj_13, attnLo_0((*(&kernelContext_0)->vs_0)[_S543 + 120U]), _S540);
        accLo_0[15U] = _S574;
        float _S575 = fma(pj_13, attnHi_0(vw_223), _S541);
        accHi_0[15U] = _S575;
        float pj_14 = (*(&kernelContext_0)->ps_0)[_S63];
        float _S576 = _S542 + (*(&kernelContext_0)->ps_0)[_S63];
        uint _S577 = 1806U + kk_0;
        uint vw_224 = (*(&kernelContext_0)->vs_0)[_S577];
        float _S578 = fma((*(&kernelContext_0)->ps_0)[_S63], attnLo_0((*(&kernelContext_0)->vs_0)[_S577]), _S544);
        accLo_0[0U] = _S578;
        float _S579 = fma(pj_14, attnHi_0(vw_224), _S545);
        accHi_0[0U] = _S579;
        uint vw_225 = (*(&kernelContext_0)->vs_0)[_S577 + 8U];
        float _S580 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 8U]), _S546);
        accLo_0[1U] = _S580;
        float _S581 = fma(pj_14, attnHi_0(vw_225), _S547);
        accHi_0[1U] = _S581;
        uint vw_226 = (*(&kernelContext_0)->vs_0)[_S577 + 16U];
        float _S582 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 16U]), _S548);
        accLo_0[2U] = _S582;
        float _S583 = fma(pj_14, attnHi_0(vw_226), _S549);
        accHi_0[2U] = _S583;
        uint vw_227 = (*(&kernelContext_0)->vs_0)[_S577 + 24U];
        float _S584 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 24U]), _S550);
        accLo_0[3U] = _S584;
        float _S585 = fma(pj_14, attnHi_0(vw_227), _S551);
        accHi_0[3U] = _S585;
        uint vw_228 = (*(&kernelContext_0)->vs_0)[_S577 + 32U];
        float _S586 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 32U]), _S552);
        accLo_0[4U] = _S586;
        float _S587 = fma(pj_14, attnHi_0(vw_228), _S553);
        accHi_0[4U] = _S587;
        uint vw_229 = (*(&kernelContext_0)->vs_0)[_S577 + 40U];
        float _S588 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 40U]), _S554);
        accLo_0[5U] = _S588;
        float _S589 = fma(pj_14, attnHi_0(vw_229), _S555);
        accHi_0[5U] = _S589;
        uint vw_230 = (*(&kernelContext_0)->vs_0)[_S577 + 48U];
        float _S590 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 48U]), _S556);
        accLo_0[6U] = _S590;
        float _S591 = fma(pj_14, attnHi_0(vw_230), _S557);
        accHi_0[6U] = _S591;
        uint vw_231 = (*(&kernelContext_0)->vs_0)[_S577 + 56U];
        float _S592 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 56U]), _S558);
        accLo_0[7U] = _S592;
        float _S593 = fma(pj_14, attnHi_0(vw_231), _S559);
        accHi_0[7U] = _S593;
        uint vw_232 = (*(&kernelContext_0)->vs_0)[_S577 + 64U];
        float _S594 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 64U]), _S560);
        accLo_0[8U] = _S594;
        float _S595 = fma(pj_14, attnHi_0(vw_232), _S561);
        accHi_0[8U] = _S595;
        uint vw_233 = (*(&kernelContext_0)->vs_0)[_S577 + 72U];
        float _S596 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 72U]), _S562);
        accLo_0[9U] = _S596;
        float _S597 = fma(pj_14, attnHi_0(vw_233), _S563);
        accHi_0[9U] = _S597;
        uint vw_234 = (*(&kernelContext_0)->vs_0)[_S577 + 80U];
        float _S598 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 80U]), _S564);
        accLo_0[10U] = _S598;
        float _S599 = fma(pj_14, attnHi_0(vw_234), _S565);
        accHi_0[10U] = _S599;
        uint vw_235 = (*(&kernelContext_0)->vs_0)[_S577 + 88U];
        float _S600 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 88U]), _S566);
        accLo_0[11U] = _S600;
        float _S601 = fma(pj_14, attnHi_0(vw_235), _S567);
        accHi_0[11U] = _S601;
        uint vw_236 = (*(&kernelContext_0)->vs_0)[_S577 + 96U];
        float _S602 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 96U]), _S568);
        accLo_0[12U] = _S602;
        float _S603 = fma(pj_14, attnHi_0(vw_236), _S569);
        accHi_0[12U] = _S603;
        uint vw_237 = (*(&kernelContext_0)->vs_0)[_S577 + 104U];
        float _S604 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 104U]), _S570);
        accLo_0[13U] = _S604;
        float _S605 = fma(pj_14, attnHi_0(vw_237), _S571);
        accHi_0[13U] = _S605;
        uint vw_238 = (*(&kernelContext_0)->vs_0)[_S577 + 112U];
        float _S606 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 112U]), _S572);
        accLo_0[14U] = _S606;
        float _S607 = fma(pj_14, attnHi_0(vw_238), _S573);
        accHi_0[14U] = _S607;
        uint vw_239 = (*(&kernelContext_0)->vs_0)[_S577 + 120U];
        float _S608 = fma(pj_14, attnLo_0((*(&kernelContext_0)->vs_0)[_S577 + 120U]), _S574);
        accLo_0[15U] = _S608;
        float _S609 = fma(pj_14, attnHi_0(vw_239), _S575);
        accHi_0[15U] = _S609;
        float pj_15 = (*(&kernelContext_0)->ps_0)[_S64];
        float l_1 = _S576 + (*(&kernelContext_0)->ps_0)[_S64];
        uint _S610 = 1935U + kk_0;
        uint vw_240 = (*(&kernelContext_0)->vs_0)[_S610];
        accLo_0[0U] = fma((*(&kernelContext_0)->ps_0)[_S64], attnLo_0((*(&kernelContext_0)->vs_0)[_S610]), _S578);
        accHi_0[0U] = fma(pj_15, attnHi_0(vw_240), _S579);
        uint vw_241 = (*(&kernelContext_0)->vs_0)[_S610 + 8U];
        accLo_0[1U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 8U]), _S580);
        accHi_0[1U] = fma(pj_15, attnHi_0(vw_241), _S581);
        uint vw_242 = (*(&kernelContext_0)->vs_0)[_S610 + 16U];
        accLo_0[2U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 16U]), _S582);
        accHi_0[2U] = fma(pj_15, attnHi_0(vw_242), _S583);
        uint vw_243 = (*(&kernelContext_0)->vs_0)[_S610 + 24U];
        accLo_0[3U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 24U]), _S584);
        accHi_0[3U] = fma(pj_15, attnHi_0(vw_243), _S585);
        uint vw_244 = (*(&kernelContext_0)->vs_0)[_S610 + 32U];
        accLo_0[4U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 32U]), _S586);
        accHi_0[4U] = fma(pj_15, attnHi_0(vw_244), _S587);
        uint vw_245 = (*(&kernelContext_0)->vs_0)[_S610 + 40U];
        accLo_0[5U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 40U]), _S588);
        accHi_0[5U] = fma(pj_15, attnHi_0(vw_245), _S589);
        uint vw_246 = (*(&kernelContext_0)->vs_0)[_S610 + 48U];
        accLo_0[6U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 48U]), _S590);
        accHi_0[6U] = fma(pj_15, attnHi_0(vw_246), _S591);
        uint vw_247 = (*(&kernelContext_0)->vs_0)[_S610 + 56U];
        accLo_0[7U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 56U]), _S592);
        accHi_0[7U] = fma(pj_15, attnHi_0(vw_247), _S593);
        uint vw_248 = (*(&kernelContext_0)->vs_0)[_S610 + 64U];
        accLo_0[8U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 64U]), _S594);
        accHi_0[8U] = fma(pj_15, attnHi_0(vw_248), _S595);
        uint vw_249 = (*(&kernelContext_0)->vs_0)[_S610 + 72U];
        accLo_0[9U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 72U]), _S596);
        accHi_0[9U] = fma(pj_15, attnHi_0(vw_249), _S597);
        uint vw_250 = (*(&kernelContext_0)->vs_0)[_S610 + 80U];
        accLo_0[10U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 80U]), _S598);
        accHi_0[10U] = fma(pj_15, attnHi_0(vw_250), _S599);
        uint vw_251 = (*(&kernelContext_0)->vs_0)[_S610 + 88U];
        accLo_0[11U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 88U]), _S600);
        accHi_0[11U] = fma(pj_15, attnHi_0(vw_251), _S601);
        uint vw_252 = (*(&kernelContext_0)->vs_0)[_S610 + 96U];
        accLo_0[12U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 96U]), _S602);
        accHi_0[12U] = fma(pj_15, attnHi_0(vw_252), _S603);
        uint vw_253 = (*(&kernelContext_0)->vs_0)[_S610 + 104U];
        accLo_0[13U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 104U]), _S604);
        accHi_0[13U] = fma(pj_15, attnHi_0(vw_253), _S605);
        uint vw_254 = (*(&kernelContext_0)->vs_0)[_S610 + 112U];
        accLo_0[14U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 112U]), _S606);
        accHi_0[14U] = fma(pj_15, attnHi_0(vw_254), _S607);
        uint vw_255 = (*(&kernelContext_0)->vs_0)[_S610 + 120U];
        accLo_0[15U] = fma(pj_15, attnLo_0((*(&kernelContext_0)->vs_0)[_S610 + 120U]), _S608);
        accHi_0[15U] = fma(pj_15, attnHi_0(vw_255), _S609);
        b_2 = b_2 + 16U;
        m_2 = _S65;
        l_0 = l_1;
    }
    if(!live_0)
    {
        return;
    }
    uint row_1 = head_0 * (&kernelContext_0)->p_0->queries_0 + qi_0;
    if(((&kernelContext_0)->p_0->splits_1) > 1U)
    {
        uint rows_1 = p_1->heads_0 * (&kernelContext_0)->p_0->queries_0;
        uint pr_16 = split_0 * rows_1 + row_1;
        uint _S611 = attnAccBase_0((&kernelContext_0)->p_0->splits_1, rows_1) + pr_16 * (&kernelContext_0)->p_0->headDim_0;
        if(kk_0 == 0U)
        {
            uint _S612 = 2U * pr_16;
            *((&kernelContext_0)->partials_0+_S612) = m_2;
            *((&kernelContext_0)->partials_0+(_S612 + 1U)) = l_0;
        }
        if(kk_0 < _S24)
        {
            uint _S613 = _S611 + 2U * kk_0;
            float device* _S614 = (&kernelContext_0)->partials_0+_S613;
            bool _S615 = l_0 == 0.0;
            if(_S615)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[0U];
            }
            *_S614 = m_2;
            float device* _S616 = (&kernelContext_0)->partials_0+(_S613 + 1U);
            if(_S615)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[0U];
            }
            *_S616 = m_2;
        }
        uint pair_0 = kk_0 + 8U;
        if(pair_0 < _S24)
        {
            uint _S617 = _S611 + 2U * pair_0;
            float device* _S618 = (&kernelContext_0)->partials_0+_S617;
            bool _S619 = l_0 == 0.0;
            if(_S619)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[1U];
            }
            *_S618 = m_2;
            float device* _S620 = (&kernelContext_0)->partials_0+(_S617 + 1U);
            if(_S619)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[1U];
            }
            *_S620 = m_2;
        }
        uint pair_1 = kk_0 + 16U;
        if(pair_1 < _S24)
        {
            uint _S621 = _S611 + 2U * pair_1;
            float device* _S622 = (&kernelContext_0)->partials_0+_S621;
            bool _S623 = l_0 == 0.0;
            if(_S623)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[2U];
            }
            *_S622 = m_2;
            float device* _S624 = (&kernelContext_0)->partials_0+(_S621 + 1U);
            if(_S623)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[2U];
            }
            *_S624 = m_2;
        }
        uint pair_2 = kk_0 + 24U;
        if(pair_2 < _S24)
        {
            uint _S625 = _S611 + 2U * pair_2;
            float device* _S626 = (&kernelContext_0)->partials_0+_S625;
            bool _S627 = l_0 == 0.0;
            if(_S627)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[3U];
            }
            *_S626 = m_2;
            float device* _S628 = (&kernelContext_0)->partials_0+(_S625 + 1U);
            if(_S627)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[3U];
            }
            *_S628 = m_2;
        }
        uint pair_3 = kk_0 + 32U;
        if(pair_3 < _S24)
        {
            uint _S629 = _S611 + 2U * pair_3;
            float device* _S630 = (&kernelContext_0)->partials_0+_S629;
            bool _S631 = l_0 == 0.0;
            if(_S631)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[4U];
            }
            *_S630 = m_2;
            float device* _S632 = (&kernelContext_0)->partials_0+(_S629 + 1U);
            if(_S631)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[4U];
            }
            *_S632 = m_2;
        }
        uint pair_4 = kk_0 + 40U;
        if(pair_4 < _S24)
        {
            uint _S633 = _S611 + 2U * pair_4;
            float device* _S634 = (&kernelContext_0)->partials_0+_S633;
            bool _S635 = l_0 == 0.0;
            if(_S635)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[5U];
            }
            *_S634 = m_2;
            float device* _S636 = (&kernelContext_0)->partials_0+(_S633 + 1U);
            if(_S635)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[5U];
            }
            *_S636 = m_2;
        }
        uint pair_5 = kk_0 + 48U;
        if(pair_5 < _S24)
        {
            uint _S637 = _S611 + 2U * pair_5;
            float device* _S638 = (&kernelContext_0)->partials_0+_S637;
            bool _S639 = l_0 == 0.0;
            if(_S639)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[6U];
            }
            *_S638 = m_2;
            float device* _S640 = (&kernelContext_0)->partials_0+(_S637 + 1U);
            if(_S639)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[6U];
            }
            *_S640 = m_2;
        }
        uint pair_6 = kk_0 + 56U;
        if(pair_6 < _S24)
        {
            uint _S641 = _S611 + 2U * pair_6;
            float device* _S642 = (&kernelContext_0)->partials_0+_S641;
            bool _S643 = l_0 == 0.0;
            if(_S643)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[7U];
            }
            *_S642 = m_2;
            float device* _S644 = (&kernelContext_0)->partials_0+(_S641 + 1U);
            if(_S643)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[7U];
            }
            *_S644 = m_2;
        }
        uint pair_7 = kk_0 + 64U;
        if(pair_7 < _S24)
        {
            uint _S645 = _S611 + 2U * pair_7;
            float device* _S646 = (&kernelContext_0)->partials_0+_S645;
            bool _S647 = l_0 == 0.0;
            if(_S647)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[8U];
            }
            *_S646 = m_2;
            float device* _S648 = (&kernelContext_0)->partials_0+(_S645 + 1U);
            if(_S647)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[8U];
            }
            *_S648 = m_2;
        }
        uint pair_8 = kk_0 + 72U;
        if(pair_8 < _S24)
        {
            uint _S649 = _S611 + 2U * pair_8;
            float device* _S650 = (&kernelContext_0)->partials_0+_S649;
            bool _S651 = l_0 == 0.0;
            if(_S651)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[9U];
            }
            *_S650 = m_2;
            float device* _S652 = (&kernelContext_0)->partials_0+(_S649 + 1U);
            if(_S651)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[9U];
            }
            *_S652 = m_2;
        }
        uint pair_9 = kk_0 + 80U;
        if(pair_9 < _S24)
        {
            uint _S653 = _S611 + 2U * pair_9;
            float device* _S654 = (&kernelContext_0)->partials_0+_S653;
            bool _S655 = l_0 == 0.0;
            if(_S655)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[10U];
            }
            *_S654 = m_2;
            float device* _S656 = (&kernelContext_0)->partials_0+(_S653 + 1U);
            if(_S655)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[10U];
            }
            *_S656 = m_2;
        }
        uint pair_10 = kk_0 + 88U;
        if(pair_10 < _S24)
        {
            uint _S657 = _S611 + 2U * pair_10;
            float device* _S658 = (&kernelContext_0)->partials_0+_S657;
            bool _S659 = l_0 == 0.0;
            if(_S659)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[11U];
            }
            *_S658 = m_2;
            float device* _S660 = (&kernelContext_0)->partials_0+(_S657 + 1U);
            if(_S659)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[11U];
            }
            *_S660 = m_2;
        }
        uint pair_11 = kk_0 + 96U;
        if(pair_11 < _S24)
        {
            uint _S661 = _S611 + 2U * pair_11;
            float device* _S662 = (&kernelContext_0)->partials_0+_S661;
            bool _S663 = l_0 == 0.0;
            if(_S663)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[12U];
            }
            *_S662 = m_2;
            float device* _S664 = (&kernelContext_0)->partials_0+(_S661 + 1U);
            if(_S663)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[12U];
            }
            *_S664 = m_2;
        }
        uint pair_12 = kk_0 + 104U;
        if(pair_12 < _S24)
        {
            uint _S665 = _S611 + 2U * pair_12;
            float device* _S666 = (&kernelContext_0)->partials_0+_S665;
            bool _S667 = l_0 == 0.0;
            if(_S667)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[13U];
            }
            *_S666 = m_2;
            float device* _S668 = (&kernelContext_0)->partials_0+(_S665 + 1U);
            if(_S667)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[13U];
            }
            *_S668 = m_2;
        }
        uint pair_13 = kk_0 + 112U;
        if(pair_13 < _S24)
        {
            uint _S669 = _S611 + 2U * pair_13;
            float device* _S670 = (&kernelContext_0)->partials_0+_S669;
            bool _S671 = l_0 == 0.0;
            if(_S671)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[14U];
            }
            *_S670 = m_2;
            float device* _S672 = (&kernelContext_0)->partials_0+(_S669 + 1U);
            if(_S671)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[14U];
            }
            *_S672 = m_2;
        }
        uint pair_14 = kk_0 + 120U;
        if(pair_14 < _S24)
        {
            uint _S673 = _S611 + 2U * pair_14;
            float device* _S674 = (&kernelContext_0)->partials_0+_S673;
            bool _S675 = l_0 == 0.0;
            if(_S675)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accLo_0[15U];
            }
            *_S674 = m_2;
            float device* _S676 = (&kernelContext_0)->partials_0+(_S673 + 1U);
            if(_S675)
            {
                m_2 = 0.0;
            }
            else
            {
                m_2 = accHi_0[15U];
            }
            *_S676 = m_2;
        }
        return;
    }
    if(((&kernelContext_0)->p_0->writeLse_0) != 0U)
    {
        ok_0 = kk_0 == 0U;
    }
    else
    {
        ok_0 = false;
    }
    if(ok_0)
    {
        float device* _S677 = (&kernelContext_0)->lse_0+row_1;
        if(l_0 == 0.0)
        {
            m_2 = _S35;
        }
        else
        {
            m_2 = m_2 + attentionLog_0(l_0);
        }
        *_S677 = m_2;
    }
    for(;;)
    {
        for(;;)
        {
            for(;;)
            {
                if(kk_0 >= _S24)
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
                    s_1 = accLo_0[0U] / l_0;
                }
                if(_S678)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[0U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + kk_0)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_15 = kk_0 + 8U;
                if(pair_15 >= _S24)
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
                    s_1 = accLo_0[1U] / l_0;
                }
                if(_S679)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[1U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_15)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_16 = kk_0 + 16U;
                if(pair_16 >= _S24)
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
                    s_1 = accLo_0[2U] / l_0;
                }
                if(_S680)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[2U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_16)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_17 = kk_0 + 24U;
                if(pair_17 >= _S24)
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
                    s_1 = accLo_0[3U] / l_0;
                }
                if(_S681)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[3U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_17)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_18 = kk_0 + 32U;
                if(pair_18 >= _S24)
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
                    s_1 = accLo_0[4U] / l_0;
                }
                if(_S682)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[4U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_18)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_19 = kk_0 + 40U;
                if(pair_19 >= _S24)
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
                    s_1 = accLo_0[5U] / l_0;
                }
                if(_S683)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[5U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_19)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_20 = kk_0 + 48U;
                if(pair_20 >= _S24)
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
                    s_1 = accLo_0[6U] / l_0;
                }
                if(_S684)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[6U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_20)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_21 = kk_0 + 56U;
                if(pair_21 >= _S24)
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
                    s_1 = accLo_0[7U] / l_0;
                }
                if(_S685)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[7U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_21)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_22 = kk_0 + 64U;
                if(pair_22 >= _S24)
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
                    s_1 = accLo_0[8U] / l_0;
                }
                if(_S686)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[8U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_22)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_23 = kk_0 + 72U;
                if(pair_23 >= _S24)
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
                    s_1 = accLo_0[9U] / l_0;
                }
                if(_S687)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[9U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_23)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_24 = kk_0 + 80U;
                if(pair_24 >= _S24)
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
                    s_1 = accLo_0[10U] / l_0;
                }
                if(_S688)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[10U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_24)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_25 = kk_0 + 88U;
                if(pair_25 >= _S24)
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
                    s_1 = accLo_0[11U] / l_0;
                }
                if(_S689)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[11U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_25)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_26 = kk_0 + 96U;
                if(pair_26 >= _S24)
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
                    s_1 = accLo_0[12U] / l_0;
                }
                if(_S690)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[12U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_26)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_27 = kk_0 + 104U;
                if(pair_27 >= _S24)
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
                    s_1 = accLo_0[13U] / l_0;
                }
                if(_S691)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[13U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_27)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_28 = kk_0 + 112U;
                if(pair_28 >= _S24)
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
                    s_1 = accLo_0[14U] / l_0;
                }
                if(_S692)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[14U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_28)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        for(;;)
        {
            for(;;)
            {
                uint pair_29 = kk_0 + 120U;
                if(pair_29 >= _S24)
                {
                    break;
                }
                bool _S693 = l_0 == 0.0;
                if(_S693)
                {
                    s_1 = 0.0;
                }
                else
                {
                    s_1 = accLo_0[15U] / l_0;
                }
                if(_S693)
                {
                    hi_1 = 0.0;
                }
                else
                {
                    hi_1 = accHi_0[15U] / l_0;
                }
                *((&kernelContext_0)->o_0+(row_1 * _S24 + pair_29)) = attnPack_0(s_1, hi_1);
                break;
            }
            break;
        }
        break;
    }
    return;
}


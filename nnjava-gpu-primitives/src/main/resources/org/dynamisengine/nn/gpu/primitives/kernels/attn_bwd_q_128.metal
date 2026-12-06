#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
struct AttnBwdParams_0
{
    uint heads_0;
    uint kvHeads_0;
    uint queries_0;
    uint keys_0;
    uint headDim_0;
    uint cacheKeys_0;
    float scale_0;
    uint causal_0;
    uint gridX_0;
    uint lengthGroup_0;
    uint pad1_0;
    uint pad2_0;
};

struct KernelContext_0
{
    AttnBwdParams_0 constant* p_0;
    uint device* dD_0;
    uint device* q_0;
    float device* lse_0;
    uint device* k_0;
    uint device* v_0;
    float device* dO_0;
    float device* out0_0;
    array<uint, int(1040)> threadgroup* qs_0;
    array<uint, int(16)> threadgroup* outputGradientRow_0;
    array<float, int(16)> threadgroup* ls_0;
    array<float, int(16)> threadgroup* ds_0;
    array<uint, int(1040)> threadgroup* ks_0;
    array<float, int(256)> threadgroup* ps_0;
    array<float, int(256)> threadgroup* dss_0;
};

uint validKeys_0(uint row_0, KernelContext_0 thread* kernelContext_0)
{
    if((kernelContext_0->p_0->lengthGroup_0) == 0U)
    {
        return kernelContext_0->p_0->keys_0;
    }
    uint _S1 = kernelContext_0->p_0->heads_0 * kernelContext_0->p_0->queries_0;
    uint _S2 = row_0 / kernelContext_0->p_0->queries_0;
    uint _S3 = _S2 / kernelContext_0->p_0->lengthGroup_0;
    return *(kernelContext_0->dD_0+(_S1 + _S3));
}

void loadRows_0(uint t_0, uint base_0, uint r0_0, uint rows_0, uint d2_0, KernelContext_0 thread* kernelContext_1)
{
    uint end_0;
    uint e_0 = t_0;
    for(;;)
    {
        if(e_0 < 1024U)
        {
        }
        else
        {
            break;
        }
        uint i_0 = e_0 / 64U;
        uint pr_0 = e_0 % 64U;
        uint r_0 = r0_0 + i_0;
        bool _S4;
        if(r_0 < rows_0)
        {
            _S4 = pr_0 < d2_0;
        }
        else
        {
            _S4 = false;
        }
        bool ok_0;
        if(_S4)
        {
            uint _S5 = validKeys_0(base_0 + r_0, kernelContext_1);
            ok_0 = _S5 != 0U;
        }
        else
        {
            ok_0 = false;
        }
        if(ok_0)
        {
            end_0 = *(kernelContext_1->q_0+((base_0 + r_0) * d2_0 + pr_0));
        }
        else
        {
            end_0 = 0U;
        }
        (*kernelContext_1->qs_0)[i_0 * 65U + pr_0] = end_0;
        e_0 = e_0 + 128U;
    }
    if(t_0 < 16U)
    {
        uint r_1 = r0_0 + t_0;
        if(r_1 < rows_0)
        {
            uint _S6 = validKeys_0(base_0 + r_1, kernelContext_1);
            end_0 = _S6;
        }
        else
        {
            end_0 = 0U;
        }
        if(end_0 != 0U)
        {
            e_0 = base_0 + r_1;
        }
        else
        {
            e_0 = 4294967295U;
        }
        (*kernelContext_1->outputGradientRow_0)[t_0] = e_0;
        if((kernelContext_1->p_0->causal_0) != 0U)
        {
            uint _S7 = r_1 % kernelContext_1->p_0->queries_0;
            end_0 = min(end_0, _S7 + (kernelContext_1->p_0->keys_0 - kernelContext_1->p_0->queries_0) + 1U);
        }
        (*kernelContext_1->qs_0)[t_0 * 65U + 64U] = end_0;
        bool _S8 = end_0 != 0U;
        float _S9;
        if(_S8)
        {
            _S9 = *(kernelContext_1->lse_0+(base_0 + r_1));
        }
        else
        {
            _S9 = 0.0;
        }
        (*kernelContext_1->ls_0)[t_0] = _S9;
        if(_S8)
        {
            _S9 = (as_type<float>((*(kernelContext_1->dD_0+(base_0 + r_1)))));
        }
        else
        {
            _S9 = 0.0;
        }
        (*kernelContext_1->ds_0)[t_0] = _S9;
    }
    return;
}

uint maxValidKeys_0(uint firstHead_0, uint lastHead_0, KernelContext_0 thread* kernelContext_2)
{
    if((kernelContext_2->p_0->lengthGroup_0) == 0U)
    {
        return kernelContext_2->p_0->keys_0;
    }
    uint _S10 = firstHead_0 / kernelContext_2->p_0->lengthGroup_0;
    uint end_1 = 0U;
    uint g_0 = _S10;
    for(;;)
    {
        uint _S11 = lastHead_0 / kernelContext_2->p_0->lengthGroup_0;
        if(g_0 <= _S11)
        {
        }
        else
        {
            break;
        }
        uint _S12 = max(end_1, *(kernelContext_2->dD_0+(kernelContext_2->p_0->heads_0 * kernelContext_2->p_0->queries_0 + g_0)));
        uint _S13 = g_0 + 1U;
        end_1 = _S12;
        g_0 = _S13;
    }
    return end_1;
}

void loadKeys_0(uint t_1, uint kvHead_0, uint k0_0, uint d2_1, uint end_2, KernelContext_0 thread* kernelContext_3)
{
    uint e_1 = t_1;
    for(;;)
    {
        if(e_1 < 1024U)
        {
        }
        else
        {
            break;
        }
        uint kk_0 = e_1 / 64U;
        uint pr_1 = e_1 % 64U;
        uint key_0 = k0_0 + kk_0;
        bool ok_1;
        if(key_0 < end_2)
        {
            ok_1 = pr_1 < d2_1;
        }
        else
        {
            ok_1 = false;
        }
        uint at_0 = (kvHead_0 * kernelContext_3->p_0->cacheKeys_0 + key_0) * d2_1 + pr_1;
        uint _S14;
        if(ok_1)
        {
            _S14 = *(kernelContext_3->k_0+at_0);
        }
        else
        {
            _S14 = 0U;
        }
        (*kernelContext_3->ks_0)[kk_0 * 65U + pr_1] = _S14;
        e_1 = e_1 + 128U;
    }
    return;
}

float attnLo_0(uint w_0)
{
    return (as_type<half>((ushort)((w_0 & 65535U))));
}

float attnHi_0(uint w_1)
{
    return (as_type<half>((ushort)((w_1 >> 16U))));
}

float outputGradient_0(uint row_1, uint col_0, KernelContext_0 thread* kernelContext_4)
{
    uint index_0 = (*kernelContext_4->outputGradientRow_0)[row_1];
    bool _S15;
    if(((*kernelContext_4->outputGradientRow_0)[row_1]) != 4294967295U)
    {
        _S15 = col_0 < (kernelContext_4->p_0->headDim_0);
    }
    else
    {
        _S15 = false;
    }
    float _S16;
    if(_S15)
    {
        _S16 = *(kernelContext_4->dO_0+(index_0 * kernelContext_4->p_0->headDim_0 + col_0));
    }
    else
    {
        _S16 = 0.0;
    }
    return _S16;
}

constant uint fc_REPRODUCIBLE_MATH_0 [[function_constant(2)]];
constant uint REPRODUCIBLE_MATH_0 = is_function_constant_defined(fc_REPRODUCIBLE_MATH_0) ? fc_REPRODUCIBLE_MATH_0 : 0U;
float jmax_0(float a_0, float b_0)
{
    if(a_0 != a_0)
    {
        return a_0;
    }
    bool _S17;
    if(a_0 == 0.0)
    {
        _S17 = b_0 == 0.0;
    }
    else
    {
        _S17 = false;
    }
    if(_S17)
    {
        _S17 = (as_type<uint>((a_0))) == 2147483648U;
    }
    else
    {
        _S17 = false;
    }
    if(_S17)
    {
        return b_0;
    }
    float _S18;
    if(a_0 >= b_0)
    {
        _S18 = a_0;
    }
    else
    {
        _S18 = b_0;
    }
    return _S18;
}

float jmin_0(float a_1, float b_1)
{
    if(a_1 != a_1)
    {
        return a_1;
    }
    bool _S19;
    if(a_1 == 0.0)
    {
        _S19 = b_1 == 0.0;
    }
    else
    {
        _S19 = false;
    }
    if(_S19)
    {
        _S19 = (as_type<uint>((b_1))) == 2147483648U;
    }
    else
    {
        _S19 = false;
    }
    if(_S19)
    {
        return b_1;
    }
    float _S20;
    if(a_1 <= b_1)
    {
        _S20 = a_1;
    }
    else
    {
        _S20 = b_1;
    }
    return _S20;
}

float reproducibleExp_0(float x_0)
{
    float c_0 = jmin_0(jmax_0(x_0, -104.0), 89.0);
    float kf_0 = c_0 * 1.4426950216293335 + 1.2582912e+07 - 1.2582912e+07;
    float r_2 = fma(kf_0, 0.00021219444170129, fma(kf_0, -0.693359375, c_0));
    int k_1 = int(kf_0);
    int k1_0 = k_1 >> 1U;
    return (fma(fma(fma(fma(fma(fma(0.0001984127011383, r_2, 0.00138888892251998), r_2, 0.00833333376795053), r_2, 0.0416666679084301), r_2, 0.1666666716337204), r_2, 0.5), r_2 * r_2, r_2) + 1.0) * (as_type<float>((uint((k1_0 + int(127)) << 23U)))) * (as_type<float>((uint((k_1 - k1_0 + int(127)) << 23U))));
}

float attentionExp_0(float x_1)
{
    float _S21;
    if(REPRODUCIBLE_MATH_0 != 0U)
    {
        _S21 = reproducibleExp_0(x_1);
    }
    else
    {
        _S21 = exp(x_1);
    }
    return _S21;
}

void pairs_0(uint t_2, uint kvHead_1, uint k0_1, uint d2_2, uint keyEnd_0, KernelContext_0 thread* kernelContext_5)
{
    thread array<uint, int(2)> ii_0;
    ii_0[0U] = t_2 / 16U;
    thread array<uint, int(2)> kv_0;
    kv_0[0U] = t_2 % 16U;
    thread array<float, int(2)> sv_0;
    sv_0[0U] = 0.0;
    thread array<float, int(2)> dp_0;
    dp_0[0U] = 0.0;
    uint e_2 = t_2 + 128U;
    ii_0[1U] = e_2 / 16U;
    kv_0[1U] = e_2 % 16U;
    sv_0[1U] = 0.0;
    dp_0[1U] = 0.0;
    uint p0_0 = 0U;
    for(;;)
    {
        if(p0_0 < 64U)
        {
        }
        else
        {
            break;
        }
        uint vw_0;
        uint vw_1;
        if(p0_0 < d2_2)
        {
            uint qw_0 = (*kernelContext_5->qs_0)[ii_0[0U] * 65U + p0_0];
            uint kw_0 = (*kernelContext_5->ks_0)[kv_0[0U] * 65U + p0_0];
            uint key_1 = k0_1 + kv_0[0U];
            if(key_1 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_1) * d2_2 + p0_0));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_0), attnHi_0(kw_0), fma(attnLo_0(qw_0), attnLo_0(kw_0), sv_0[0U]));
            uint _S22 = 2U * p0_0;
            float _S23 = outputGradient_0(ii_0[0U], _S22, kernelContext_5);
            float _S24 = dp_0[0U] + _S23 * attnLo_0(vw_0);
            uint _S25 = _S22 + 1U;
            float _S26 = outputGradient_0(ii_0[0U], _S25, kernelContext_5);
            dp_0[0U] = _S24 + _S26 * attnHi_0(vw_0);
            uint qw_1 = (*kernelContext_5->qs_0)[ii_0[1U] * 65U + p0_0];
            uint kw_1 = (*kernelContext_5->ks_0)[kv_0[1U] * 65U + p0_0];
            uint key_2 = k0_1 + kv_0[1U];
            if(key_2 < keyEnd_0)
            {
                vw_1 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_2) * d2_2 + p0_0));
            }
            else
            {
                vw_1 = 0U;
            }
            sv_0[1U] = fma(attnHi_0(qw_1), attnHi_0(kw_1), fma(attnLo_0(qw_1), attnLo_0(kw_1), sv_0[1U]));
            float _S27 = outputGradient_0(ii_0[1U], _S22, kernelContext_5);
            float _S28 = dp_0[1U] + _S27 * attnLo_0(vw_1);
            float _S29 = outputGradient_0(ii_0[1U], _S25, kernelContext_5);
            dp_0[1U] = _S28 + _S29 * attnHi_0(vw_1);
        }
        uint pr_2 = p0_0 + 1U;
        if(pr_2 < d2_2)
        {
            uint qw_2 = (*kernelContext_5->qs_0)[ii_0[0U] * 65U + pr_2];
            uint kw_2 = (*kernelContext_5->ks_0)[kv_0[0U] * 65U + pr_2];
            uint key_3 = k0_1 + kv_0[0U];
            if(key_3 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_3) * d2_2 + pr_2));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_2), attnHi_0(kw_2), fma(attnLo_0(qw_2), attnLo_0(kw_2), sv_0[0U]));
            uint _S30 = 2U * pr_2;
            float _S31 = outputGradient_0(ii_0[0U], _S30, kernelContext_5);
            float _S32 = dp_0[0U] + _S31 * attnLo_0(vw_0);
            uint _S33 = _S30 + 1U;
            float _S34 = outputGradient_0(ii_0[0U], _S33, kernelContext_5);
            dp_0[0U] = _S32 + _S34 * attnHi_0(vw_0);
            uint qw_3 = (*kernelContext_5->qs_0)[ii_0[1U] * 65U + pr_2];
            uint kw_3 = (*kernelContext_5->ks_0)[kv_0[1U] * 65U + pr_2];
            uint key_4 = k0_1 + kv_0[1U];
            if(key_4 < keyEnd_0)
            {
                vw_1 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_4) * d2_2 + pr_2));
            }
            else
            {
                vw_1 = 0U;
            }
            sv_0[1U] = fma(attnHi_0(qw_3), attnHi_0(kw_3), fma(attnLo_0(qw_3), attnLo_0(kw_3), sv_0[1U]));
            float _S35 = outputGradient_0(ii_0[1U], _S30, kernelContext_5);
            float _S36 = dp_0[1U] + _S35 * attnLo_0(vw_1);
            float _S37 = outputGradient_0(ii_0[1U], _S33, kernelContext_5);
            dp_0[1U] = _S36 + _S37 * attnHi_0(vw_1);
        }
        uint pr_3 = p0_0 + 2U;
        if(pr_3 < d2_2)
        {
            uint qw_4 = (*kernelContext_5->qs_0)[ii_0[0U] * 65U + pr_3];
            uint kw_4 = (*kernelContext_5->ks_0)[kv_0[0U] * 65U + pr_3];
            uint key_5 = k0_1 + kv_0[0U];
            if(key_5 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_5) * d2_2 + pr_3));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_4), attnHi_0(kw_4), fma(attnLo_0(qw_4), attnLo_0(kw_4), sv_0[0U]));
            uint _S38 = 2U * pr_3;
            float _S39 = outputGradient_0(ii_0[0U], _S38, kernelContext_5);
            float _S40 = dp_0[0U] + _S39 * attnLo_0(vw_0);
            uint _S41 = _S38 + 1U;
            float _S42 = outputGradient_0(ii_0[0U], _S41, kernelContext_5);
            dp_0[0U] = _S40 + _S42 * attnHi_0(vw_0);
            uint qw_5 = (*kernelContext_5->qs_0)[ii_0[1U] * 65U + pr_3];
            uint kw_5 = (*kernelContext_5->ks_0)[kv_0[1U] * 65U + pr_3];
            uint key_6 = k0_1 + kv_0[1U];
            if(key_6 < keyEnd_0)
            {
                vw_1 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_6) * d2_2 + pr_3));
            }
            else
            {
                vw_1 = 0U;
            }
            sv_0[1U] = fma(attnHi_0(qw_5), attnHi_0(kw_5), fma(attnLo_0(qw_5), attnLo_0(kw_5), sv_0[1U]));
            float _S43 = outputGradient_0(ii_0[1U], _S38, kernelContext_5);
            float _S44 = dp_0[1U] + _S43 * attnLo_0(vw_1);
            float _S45 = outputGradient_0(ii_0[1U], _S41, kernelContext_5);
            dp_0[1U] = _S44 + _S45 * attnHi_0(vw_1);
        }
        uint pr_4 = p0_0 + 3U;
        if(pr_4 < d2_2)
        {
            uint qw_6 = (*kernelContext_5->qs_0)[ii_0[0U] * 65U + pr_4];
            uint kw_6 = (*kernelContext_5->ks_0)[kv_0[0U] * 65U + pr_4];
            uint key_7 = k0_1 + kv_0[0U];
            if(key_7 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_7) * d2_2 + pr_4));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_6), attnHi_0(kw_6), fma(attnLo_0(qw_6), attnLo_0(kw_6), sv_0[0U]));
            uint _S46 = 2U * pr_4;
            float _S47 = outputGradient_0(ii_0[0U], _S46, kernelContext_5);
            float _S48 = dp_0[0U] + _S47 * attnLo_0(vw_0);
            uint _S49 = _S46 + 1U;
            float _S50 = outputGradient_0(ii_0[0U], _S49, kernelContext_5);
            dp_0[0U] = _S48 + _S50 * attnHi_0(vw_0);
            uint qw_7 = (*kernelContext_5->qs_0)[ii_0[1U] * 65U + pr_4];
            uint kw_7 = (*kernelContext_5->ks_0)[kv_0[1U] * 65U + pr_4];
            uint key_8 = k0_1 + kv_0[1U];
            if(key_8 < keyEnd_0)
            {
                vw_1 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_8) * d2_2 + pr_4));
            }
            else
            {
                vw_1 = 0U;
            }
            sv_0[1U] = fma(attnHi_0(qw_7), attnHi_0(kw_7), fma(attnLo_0(qw_7), attnLo_0(kw_7), sv_0[1U]));
            float _S51 = outputGradient_0(ii_0[1U], _S46, kernelContext_5);
            float _S52 = dp_0[1U] + _S51 * attnLo_0(vw_1);
            float _S53 = outputGradient_0(ii_0[1U], _S49, kernelContext_5);
            dp_0[1U] = _S52 + _S53 * attnHi_0(vw_1);
        }
        uint pr_5 = p0_0 + 4U;
        if(pr_5 < d2_2)
        {
            uint qw_8 = (*kernelContext_5->qs_0)[ii_0[0U] * 65U + pr_5];
            uint kw_8 = (*kernelContext_5->ks_0)[kv_0[0U] * 65U + pr_5];
            uint key_9 = k0_1 + kv_0[0U];
            if(key_9 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_9) * d2_2 + pr_5));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_8), attnHi_0(kw_8), fma(attnLo_0(qw_8), attnLo_0(kw_8), sv_0[0U]));
            uint _S54 = 2U * pr_5;
            float _S55 = outputGradient_0(ii_0[0U], _S54, kernelContext_5);
            float _S56 = dp_0[0U] + _S55 * attnLo_0(vw_0);
            uint _S57 = _S54 + 1U;
            float _S58 = outputGradient_0(ii_0[0U], _S57, kernelContext_5);
            dp_0[0U] = _S56 + _S58 * attnHi_0(vw_0);
            uint qw_9 = (*kernelContext_5->qs_0)[ii_0[1U] * 65U + pr_5];
            uint kw_9 = (*kernelContext_5->ks_0)[kv_0[1U] * 65U + pr_5];
            uint key_10 = k0_1 + kv_0[1U];
            if(key_10 < keyEnd_0)
            {
                vw_1 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_10) * d2_2 + pr_5));
            }
            else
            {
                vw_1 = 0U;
            }
            sv_0[1U] = fma(attnHi_0(qw_9), attnHi_0(kw_9), fma(attnLo_0(qw_9), attnLo_0(kw_9), sv_0[1U]));
            float _S59 = outputGradient_0(ii_0[1U], _S54, kernelContext_5);
            float _S60 = dp_0[1U] + _S59 * attnLo_0(vw_1);
            float _S61 = outputGradient_0(ii_0[1U], _S57, kernelContext_5);
            dp_0[1U] = _S60 + _S61 * attnHi_0(vw_1);
        }
        uint pr_6 = p0_0 + 5U;
        if(pr_6 < d2_2)
        {
            uint qw_10 = (*kernelContext_5->qs_0)[ii_0[0U] * 65U + pr_6];
            uint kw_10 = (*kernelContext_5->ks_0)[kv_0[0U] * 65U + pr_6];
            uint key_11 = k0_1 + kv_0[0U];
            if(key_11 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_11) * d2_2 + pr_6));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_10), attnHi_0(kw_10), fma(attnLo_0(qw_10), attnLo_0(kw_10), sv_0[0U]));
            uint _S62 = 2U * pr_6;
            float _S63 = outputGradient_0(ii_0[0U], _S62, kernelContext_5);
            float _S64 = dp_0[0U] + _S63 * attnLo_0(vw_0);
            uint _S65 = _S62 + 1U;
            float _S66 = outputGradient_0(ii_0[0U], _S65, kernelContext_5);
            dp_0[0U] = _S64 + _S66 * attnHi_0(vw_0);
            uint qw_11 = (*kernelContext_5->qs_0)[ii_0[1U] * 65U + pr_6];
            uint kw_11 = (*kernelContext_5->ks_0)[kv_0[1U] * 65U + pr_6];
            uint key_12 = k0_1 + kv_0[1U];
            if(key_12 < keyEnd_0)
            {
                vw_1 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_12) * d2_2 + pr_6));
            }
            else
            {
                vw_1 = 0U;
            }
            sv_0[1U] = fma(attnHi_0(qw_11), attnHi_0(kw_11), fma(attnLo_0(qw_11), attnLo_0(kw_11), sv_0[1U]));
            float _S67 = outputGradient_0(ii_0[1U], _S62, kernelContext_5);
            float _S68 = dp_0[1U] + _S67 * attnLo_0(vw_1);
            float _S69 = outputGradient_0(ii_0[1U], _S65, kernelContext_5);
            dp_0[1U] = _S68 + _S69 * attnHi_0(vw_1);
        }
        uint pr_7 = p0_0 + 6U;
        if(pr_7 < d2_2)
        {
            uint qw_12 = (*kernelContext_5->qs_0)[ii_0[0U] * 65U + pr_7];
            uint kw_12 = (*kernelContext_5->ks_0)[kv_0[0U] * 65U + pr_7];
            uint key_13 = k0_1 + kv_0[0U];
            if(key_13 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_13) * d2_2 + pr_7));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_12), attnHi_0(kw_12), fma(attnLo_0(qw_12), attnLo_0(kw_12), sv_0[0U]));
            uint _S70 = 2U * pr_7;
            float _S71 = outputGradient_0(ii_0[0U], _S70, kernelContext_5);
            float _S72 = dp_0[0U] + _S71 * attnLo_0(vw_0);
            uint _S73 = _S70 + 1U;
            float _S74 = outputGradient_0(ii_0[0U], _S73, kernelContext_5);
            dp_0[0U] = _S72 + _S74 * attnHi_0(vw_0);
            uint qw_13 = (*kernelContext_5->qs_0)[ii_0[1U] * 65U + pr_7];
            uint kw_13 = (*kernelContext_5->ks_0)[kv_0[1U] * 65U + pr_7];
            uint key_14 = k0_1 + kv_0[1U];
            if(key_14 < keyEnd_0)
            {
                vw_1 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_14) * d2_2 + pr_7));
            }
            else
            {
                vw_1 = 0U;
            }
            sv_0[1U] = fma(attnHi_0(qw_13), attnHi_0(kw_13), fma(attnLo_0(qw_13), attnLo_0(kw_13), sv_0[1U]));
            float _S75 = outputGradient_0(ii_0[1U], _S70, kernelContext_5);
            float _S76 = dp_0[1U] + _S75 * attnLo_0(vw_1);
            float _S77 = outputGradient_0(ii_0[1U], _S73, kernelContext_5);
            dp_0[1U] = _S76 + _S77 * attnHi_0(vw_1);
        }
        uint pr_8 = p0_0 + 7U;
        if(pr_8 < d2_2)
        {
            uint qw_14 = (*kernelContext_5->qs_0)[ii_0[0U] * 65U + pr_8];
            uint kw_14 = (*kernelContext_5->ks_0)[kv_0[0U] * 65U + pr_8];
            uint key_15 = k0_1 + kv_0[0U];
            if(key_15 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_15) * d2_2 + pr_8));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_14), attnHi_0(kw_14), fma(attnLo_0(qw_14), attnLo_0(kw_14), sv_0[0U]));
            uint _S78 = 2U * pr_8;
            float _S79 = outputGradient_0(ii_0[0U], _S78, kernelContext_5);
            float _S80 = dp_0[0U] + _S79 * attnLo_0(vw_0);
            uint _S81 = _S78 + 1U;
            float _S82 = outputGradient_0(ii_0[0U], _S81, kernelContext_5);
            dp_0[0U] = _S80 + _S82 * attnHi_0(vw_0);
            uint qw_15 = (*kernelContext_5->qs_0)[ii_0[1U] * 65U + pr_8];
            uint kw_15 = (*kernelContext_5->ks_0)[kv_0[1U] * 65U + pr_8];
            uint key_16 = k0_1 + kv_0[1U];
            if(key_16 < keyEnd_0)
            {
                vw_1 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_16) * d2_2 + pr_8));
            }
            else
            {
                vw_1 = 0U;
            }
            sv_0[1U] = fma(attnHi_0(qw_15), attnHi_0(kw_15), fma(attnLo_0(qw_15), attnLo_0(kw_15), sv_0[1U]));
            float _S83 = outputGradient_0(ii_0[1U], _S78, kernelContext_5);
            float _S84 = dp_0[1U] + _S83 * attnLo_0(vw_1);
            float _S85 = outputGradient_0(ii_0[1U], _S81, kernelContext_5);
            dp_0[1U] = _S84 + _S85 * attnHi_0(vw_1);
        }
        p0_0 = p0_0 + 8U;
    }
    uint i_1 = ii_0[0U];
    uint kk_1 = kv_0[0U];
    bool live_0 = (k0_1 + kv_0[0U]) < (*kernelContext_5->qs_0)[ii_0[0U] * 65U + 64U];
    float pv_0;
    if(live_0)
    {
        pv_0 = attentionExp_0(sv_0[0U] * kernelContext_5->p_0->scale_0 - (*kernelContext_5->ls_0)[i_1]);
    }
    else
    {
        pv_0 = 0.0;
    }
    uint _S86 = i_1 * 16U + kk_1;
    (*kernelContext_5->ps_0)[_S86] = pv_0;
    if(live_0)
    {
        pv_0 = pv_0 * (dp_0[0U] - (*kernelContext_5->ds_0)[i_1]);
    }
    else
    {
        pv_0 = 0.0;
    }
    (*kernelContext_5->dss_0)[_S86] = pv_0;
    uint i_2 = ii_0[1U];
    uint kk_2 = kv_0[1U];
    bool live_1 = (k0_1 + kv_0[1U]) < (*kernelContext_5->qs_0)[ii_0[1U] * 65U + 64U];
    if(live_1)
    {
        pv_0 = attentionExp_0(sv_0[1U] * kernelContext_5->p_0->scale_0 - (*kernelContext_5->ls_0)[i_2]);
    }
    else
    {
        pv_0 = 0.0;
    }
    uint _S87 = i_2 * 16U + kk_2;
    (*kernelContext_5->ps_0)[_S87] = pv_0;
    if(live_1)
    {
        pv_0 = pv_0 * (dp_0[1U] - (*kernelContext_5->ds_0)[i_2]);
    }
    else
    {
        pv_0 = 0.0;
    }
    (*kernelContext_5->dss_0)[_S87] = pv_0;
    return;
}

float half2At_0(uint w_2, uint c_1)
{
    float _S88;
    if((c_1 & 1U) == 0U)
    {
        _S88 = attnLo_0(w_2);
    }
    else
    {
        _S88 = attnHi_0(w_2);
    }
    return _S88;
}

[[kernel]] void attn_bwd_q_128(uint3 group_0 [[threadgroup_position_in_grid]], uint3 local_0 [[thread_position_in_threadgroup]], AttnBwdParams_0 constant* p_1 [[buffer(7)]], uint device* dD_1 [[buffer(5)]], uint device* q_1 [[buffer(0)]], float device* lse_1 [[buffer(4)]], uint device* k_2 [[buffer(1)]], uint device* v_1 [[buffer(2)]], float device* dO_1 [[buffer(3)]], float device* out0_1 [[buffer(6)]])
{
    thread KernelContext_0 kernelContext_6;
    (&kernelContext_6)->p_0 = p_1;
    (&kernelContext_6)->dD_0 = dD_1;
    (&kernelContext_6)->q_0 = q_1;
    (&kernelContext_6)->lse_0 = lse_1;
    (&kernelContext_6)->k_0 = k_2;
    (&kernelContext_6)->v_0 = v_1;
    (&kernelContext_6)->dO_0 = dO_1;
    (&kernelContext_6)->out0_0 = out0_1;
    threadgroup array<uint, int(1040)> qs_1;
    (&kernelContext_6)->qs_0 = &qs_1;
    threadgroup array<uint, int(16)> outputGradientRow_1;
    (&kernelContext_6)->outputGradientRow_0 = &outputGradientRow_1;
    threadgroup array<float, int(16)> ls_1;
    (&kernelContext_6)->ls_0 = &ls_1;
    threadgroup array<float, int(16)> ds_1;
    (&kernelContext_6)->ds_0 = &ds_1;
    threadgroup array<uint, int(1040)> ks_1;
    (&kernelContext_6)->ks_0 = &ks_1;
    threadgroup array<float, int(256)> ps_1;
    (&kernelContext_6)->ps_0 = &ps_1;
    threadgroup array<float, int(256)> dss_1;
    (&kernelContext_6)->dss_0 = &dss_1;
    uint t_3 = local_0.x;
    uint kvHead_2 = group_0.y;
    uint d2_3 = p_1->headDim_0 / 2U;
    uint hpk_0 = p_1->heads_0 / p_1->kvHeads_0;
    uint rows_1 = hpk_0 * (&kernelContext_6)->p_0->queries_0;
    uint base_1 = kvHead_2 * rows_1;
    uint offset_0 = (&kernelContext_6)->p_0->keys_0 - (&kernelContext_6)->p_0->queries_0;
    uint owner_0 = t_3 / 8U;
    uint _S89 = t_3 % 8U;
    thread array<float, int(16)> a0_0;
    a0_0[0U] = 0.0;
    thread array<float, int(16)> a1_0;
    a1_0[0U] = 0.0;
    a0_0[1U] = 0.0;
    a1_0[1U] = 0.0;
    a0_0[2U] = 0.0;
    a1_0[2U] = 0.0;
    a0_0[3U] = 0.0;
    a1_0[3U] = 0.0;
    a0_0[4U] = 0.0;
    a1_0[4U] = 0.0;
    a0_0[5U] = 0.0;
    a1_0[5U] = 0.0;
    a0_0[6U] = 0.0;
    a1_0[6U] = 0.0;
    a0_0[7U] = 0.0;
    a1_0[7U] = 0.0;
    a0_0[8U] = 0.0;
    a1_0[8U] = 0.0;
    a0_0[9U] = 0.0;
    a1_0[9U] = 0.0;
    a0_0[10U] = 0.0;
    a1_0[10U] = 0.0;
    a0_0[11U] = 0.0;
    a1_0[11U] = 0.0;
    a0_0[12U] = 0.0;
    a1_0[12U] = 0.0;
    a0_0[13U] = 0.0;
    a1_0[13U] = 0.0;
    a0_0[14U] = 0.0;
    a1_0[14U] = 0.0;
    a0_0[15U] = 0.0;
    a1_0[15U] = 0.0;
    uint r0_1 = group_0.x * 16U;
    loadRows_0(t_3, base_1, r0_1, rows_1, d2_3, &kernelContext_6);
    uint rLast_0 = min(r0_1 + 16U, rows_1) - 1U;
    uint _S90 = kvHead_2 * hpk_0;
    uint _S91 = r0_1 / (&kernelContext_6)->p_0->queries_0;
    uint _S92 = _S90 + _S91;
    uint _S93 = rLast_0 / (&kernelContext_6)->p_0->queries_0;
    uint _S94 = maxValidKeys_0(_S92, _S90 + _S93, &kernelContext_6);
    uint kEnd_0;
    if(((&kernelContext_6)->p_0->causal_0) != 0U)
    {
        uint _S95 = r0_1 / (&kernelContext_6)->p_0->queries_0;
        uint _S96 = rLast_0 / (&kernelContext_6)->p_0->queries_0;
        if(_S95 != _S96)
        {
            kEnd_0 = (&kernelContext_6)->p_0->queries_0 - 1U;
        }
        else
        {
            uint _S97 = rLast_0 % (&kernelContext_6)->p_0->queries_0;
            kEnd_0 = _S97;
        }
        kEnd_0 = min(_S94, kEnd_0 + offset_0 + 1U);
    }
    else
    {
        kEnd_0 = _S94;
    }
    uint k0_2 = 0U;
    for(;;)
    {
        if(k0_2 < kEnd_0)
        {
        }
        else
        {
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loadKeys_0(t_3, kvHead_2, k0_2, d2_3, kEnd_0, &kernelContext_6);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pairs_0(t_3, kvHead_2, k0_2, d2_3, kEnd_0, &kernelContext_6);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(owner_0 < 16U)
        {
            uint kk_3 = 0U;
            for(;;)
            {
                if(kk_3 < 16U)
                {
                }
                else
                {
                    break;
                }
                float _S98 = (*(&kernelContext_6)->dss_0)[owner_0 * 16U + kk_3];
                uint _S99 = kk_3 * 65U;
                a0_0[0U] = a0_0[0U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + _S89 / 2U], _S89);
                uint col_1 = _S89 + 8U;
                a0_0[1U] = a0_0[1U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_1 / 2U], col_1);
                uint col_2 = _S89 + 16U;
                a0_0[2U] = a0_0[2U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_2 / 2U], col_2);
                uint col_3 = _S89 + 24U;
                a0_0[3U] = a0_0[3U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_3 / 2U], col_3);
                uint col_4 = _S89 + 32U;
                a0_0[4U] = a0_0[4U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_4 / 2U], col_4);
                uint col_5 = _S89 + 40U;
                a0_0[5U] = a0_0[5U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_5 / 2U], col_5);
                uint col_6 = _S89 + 48U;
                a0_0[6U] = a0_0[6U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_6 / 2U], col_6);
                uint col_7 = _S89 + 56U;
                a0_0[7U] = a0_0[7U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_7 / 2U], col_7);
                uint col_8 = _S89 + 64U;
                a0_0[8U] = a0_0[8U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_8 / 2U], col_8);
                uint col_9 = _S89 + 72U;
                a0_0[9U] = a0_0[9U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_9 / 2U], col_9);
                uint col_10 = _S89 + 80U;
                a0_0[10U] = a0_0[10U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_10 / 2U], col_10);
                uint col_11 = _S89 + 88U;
                a0_0[11U] = a0_0[11U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_11 / 2U], col_11);
                uint col_12 = _S89 + 96U;
                a0_0[12U] = a0_0[12U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_12 / 2U], col_12);
                uint col_13 = _S89 + 104U;
                a0_0[13U] = a0_0[13U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_13 / 2U], col_13);
                uint col_14 = _S89 + 112U;
                a0_0[14U] = a0_0[14U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_14 / 2U], col_14);
                uint col_15 = _S89 + 120U;
                a0_0[15U] = a0_0[15U] + _S98 * half2At_0((*(&kernelContext_6)->ks_0)[_S99 + col_15 / 2U], col_15);
                kk_3 = kk_3 + 1U;
            }
        }
        k0_2 = k0_2 + 16U;
    }
    uint r_3 = r0_1 + owner_0;
    bool _S100;
    if(owner_0 < 16U)
    {
        _S100 = r_3 < rows_1;
    }
    else
    {
        _S100 = false;
    }
    if(_S100)
    {
        uint _S101 = base_1 + r_3;
        uint _S102 = _S101 * p_1->headDim_0;
        uint _S103 = validKeys_0(_S101, &kernelContext_6);
        bool _S104 = _S103 != 0U;
        float _S105;
        if(_S89 < (p_1->headDim_0))
        {
            float device* _S106 = (&kernelContext_6)->out0_0+(_S102 + _S89);
            if(_S104)
            {
                _S105 = a0_0[0U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S106 = _S105;
        }
        uint col_16 = _S89 + 8U;
        if(col_16 < (p_1->headDim_0))
        {
            float device* _S107 = (&kernelContext_6)->out0_0+(_S102 + col_16);
            if(_S104)
            {
                _S105 = a0_0[1U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S107 = _S105;
        }
        uint col_17 = _S89 + 16U;
        if(col_17 < (p_1->headDim_0))
        {
            float device* _S108 = (&kernelContext_6)->out0_0+(_S102 + col_17);
            if(_S104)
            {
                _S105 = a0_0[2U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S108 = _S105;
        }
        uint col_18 = _S89 + 24U;
        if(col_18 < (p_1->headDim_0))
        {
            float device* _S109 = (&kernelContext_6)->out0_0+(_S102 + col_18);
            if(_S104)
            {
                _S105 = a0_0[3U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S109 = _S105;
        }
        uint col_19 = _S89 + 32U;
        if(col_19 < (p_1->headDim_0))
        {
            float device* _S110 = (&kernelContext_6)->out0_0+(_S102 + col_19);
            if(_S104)
            {
                _S105 = a0_0[4U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S110 = _S105;
        }
        uint col_20 = _S89 + 40U;
        if(col_20 < (p_1->headDim_0))
        {
            float device* _S111 = (&kernelContext_6)->out0_0+(_S102 + col_20);
            if(_S104)
            {
                _S105 = a0_0[5U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S111 = _S105;
        }
        uint col_21 = _S89 + 48U;
        if(col_21 < (p_1->headDim_0))
        {
            float device* _S112 = (&kernelContext_6)->out0_0+(_S102 + col_21);
            if(_S104)
            {
                _S105 = a0_0[6U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S112 = _S105;
        }
        uint col_22 = _S89 + 56U;
        if(col_22 < (p_1->headDim_0))
        {
            float device* _S113 = (&kernelContext_6)->out0_0+(_S102 + col_22);
            if(_S104)
            {
                _S105 = a0_0[7U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S113 = _S105;
        }
        uint col_23 = _S89 + 64U;
        if(col_23 < (p_1->headDim_0))
        {
            float device* _S114 = (&kernelContext_6)->out0_0+(_S102 + col_23);
            if(_S104)
            {
                _S105 = a0_0[8U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S114 = _S105;
        }
        uint col_24 = _S89 + 72U;
        if(col_24 < (p_1->headDim_0))
        {
            float device* _S115 = (&kernelContext_6)->out0_0+(_S102 + col_24);
            if(_S104)
            {
                _S105 = a0_0[9U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S115 = _S105;
        }
        uint col_25 = _S89 + 80U;
        if(col_25 < (p_1->headDim_0))
        {
            float device* _S116 = (&kernelContext_6)->out0_0+(_S102 + col_25);
            if(_S104)
            {
                _S105 = a0_0[10U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S116 = _S105;
        }
        uint col_26 = _S89 + 88U;
        if(col_26 < (p_1->headDim_0))
        {
            float device* _S117 = (&kernelContext_6)->out0_0+(_S102 + col_26);
            if(_S104)
            {
                _S105 = a0_0[11U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S117 = _S105;
        }
        uint col_27 = _S89 + 96U;
        if(col_27 < (p_1->headDim_0))
        {
            float device* _S118 = (&kernelContext_6)->out0_0+(_S102 + col_27);
            if(_S104)
            {
                _S105 = a0_0[12U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S118 = _S105;
        }
        uint col_28 = _S89 + 104U;
        if(col_28 < (p_1->headDim_0))
        {
            float device* _S119 = (&kernelContext_6)->out0_0+(_S102 + col_28);
            if(_S104)
            {
                _S105 = a0_0[13U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S119 = _S105;
        }
        uint col_29 = _S89 + 112U;
        if(col_29 < (p_1->headDim_0))
        {
            float device* _S120 = (&kernelContext_6)->out0_0+(_S102 + col_29);
            if(_S104)
            {
                _S105 = a0_0[14U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S120 = _S105;
        }
        uint col_30 = _S89 + 120U;
        if(col_30 < (p_1->headDim_0))
        {
            float device* _S121 = (&kernelContext_6)->out0_0+(_S102 + col_30);
            if(_S104)
            {
                _S105 = a0_0[15U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S105 = 0.0;
            }
            *_S121 = _S105;
        }
    }
    return;
}


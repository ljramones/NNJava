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
    uint device* k_0;
    uint device* v_0;
    uint device* q_0;
    float device* dO_0;
    float device* lse_0;
    float device* out0_0;
    float device* out1_0;
    array<uint, int(1040)> threadgroup* ks_0;
    array<uint, int(1040)> threadgroup* vs_0;
    array<uint, int(1040)> threadgroup* qs_0;
    array<float, int(2064)> threadgroup* dos_0;
    array<float, int(16)> threadgroup* ls_0;
    array<float, int(16)> threadgroup* ds_0;
    array<float, int(256)> threadgroup* ps_0;
    array<float, int(256)> threadgroup* dss_0;
};

uint maxValidKeys_0(uint firstHead_0, uint lastHead_0, KernelContext_0 thread* kernelContext_0)
{
    if((kernelContext_0->p_0->lengthGroup_0) == 0U)
    {
        return kernelContext_0->p_0->keys_0;
    }
    uint _S1 = firstHead_0 / kernelContext_0->p_0->lengthGroup_0;
    uint end_0 = 0U;
    uint g_0 = _S1;
    for(;;)
    {
        uint _S2 = lastHead_0 / kernelContext_0->p_0->lengthGroup_0;
        if(g_0 <= _S2)
        {
        }
        else
        {
            break;
        }
        uint _S3 = max(end_0, *(kernelContext_0->dD_0+(kernelContext_0->p_0->heads_0 * kernelContext_0->p_0->queries_0 + g_0)));
        uint _S4 = g_0 + 1U;
        end_0 = _S3;
        g_0 = _S4;
    }
    return end_0;
}

void loadKeys_0(uint t_0, uint kvHead_0, uint k0_0, uint d2_0, uint end_1, KernelContext_0 thread* kernelContext_1)
{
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
        uint kk_0 = e_0 / 64U;
        uint pr_0 = e_0 % 64U;
        uint key_0 = k0_0 + kk_0;
        bool ok_0;
        if(key_0 < end_1)
        {
            ok_0 = pr_0 < d2_0;
        }
        else
        {
            ok_0 = false;
        }
        uint at_0 = (kvHead_0 * kernelContext_1->p_0->cacheKeys_0 + key_0) * d2_0 + pr_0;
        uint _S5 = kk_0 * 65U + pr_0;
        uint _S6;
        if(ok_0)
        {
            _S6 = *(kernelContext_1->k_0+at_0);
        }
        else
        {
            _S6 = 0U;
        }
        (*kernelContext_1->ks_0)[_S5] = _S6;
        uint _S7;
        if(ok_0)
        {
            _S7 = *(kernelContext_1->v_0+at_0);
        }
        else
        {
            _S7 = 0U;
        }
        (*kernelContext_1->vs_0)[_S5] = _S7;
        e_0 = e_0 + 128U;
    }
    return;
}

uint validKeys_0(uint row_0, KernelContext_0 thread* kernelContext_2)
{
    if((kernelContext_2->p_0->lengthGroup_0) == 0U)
    {
        return kernelContext_2->p_0->keys_0;
    }
    uint _S8 = kernelContext_2->p_0->heads_0 * kernelContext_2->p_0->queries_0;
    uint _S9 = row_0 / kernelContext_2->p_0->queries_0;
    uint _S10 = _S9 / kernelContext_2->p_0->lengthGroup_0;
    return *(kernelContext_2->dD_0+(_S8 + _S10));
}

void loadRows_0(uint t_1, uint base_0, uint r0_0, uint rows_0, uint d2_1, KernelContext_0 thread* kernelContext_3)
{
    float _S11;
    uint end_2;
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
        uint i_0 = e_1 / 64U;
        uint pr_1 = e_1 % 64U;
        uint r_0 = r0_0 + i_0;
        bool _S12;
        if(r_0 < rows_0)
        {
            _S12 = pr_1 < d2_1;
        }
        else
        {
            _S12 = false;
        }
        bool ok_1;
        if(_S12)
        {
            uint _S13 = validKeys_0(base_0 + r_0, kernelContext_3);
            ok_1 = _S13 != 0U;
        }
        else
        {
            ok_1 = false;
        }
        if(ok_1)
        {
            end_2 = *(kernelContext_3->q_0+((base_0 + r_0) * d2_1 + pr_1));
        }
        else
        {
            end_2 = 0U;
        }
        (*kernelContext_3->qs_0)[i_0 * 65U + pr_1] = end_2;
        uint _S14 = 2U * pr_1;
        uint _S15 = i_0 * 129U + _S14;
        if(ok_1)
        {
            _S11 = *(kernelContext_3->dO_0+((base_0 + r_0) * kernelContext_3->p_0->headDim_0 + _S14));
        }
        else
        {
            _S11 = 0.0;
        }
        (*kernelContext_3->dos_0)[_S15] = _S11;
        float _S16;
        if(ok_1)
        {
            _S16 = *(kernelContext_3->dO_0+((base_0 + r_0) * kernelContext_3->p_0->headDim_0 + _S14 + 1U));
        }
        else
        {
            _S16 = 0.0;
        }
        (*kernelContext_3->dos_0)[_S15 + 1U] = _S16;
        e_1 = e_1 + 128U;
    }
    if(t_1 < 16U)
    {
        uint r_1 = r0_0 + t_1;
        if(r_1 < rows_0)
        {
            uint _S17 = validKeys_0(base_0 + r_1, kernelContext_3);
            end_2 = _S17;
        }
        else
        {
            end_2 = 0U;
        }
        if((kernelContext_3->p_0->causal_0) != 0U)
        {
            uint _S18 = r_1 % kernelContext_3->p_0->queries_0;
            end_2 = min(end_2, _S18 + (kernelContext_3->p_0->keys_0 - kernelContext_3->p_0->queries_0) + 1U);
        }
        (*kernelContext_3->qs_0)[t_1 * 65U + 64U] = end_2;
        bool _S19 = end_2 != 0U;
        if(_S19)
        {
            _S11 = *(kernelContext_3->lse_0+(base_0 + r_1));
        }
        else
        {
            _S11 = 0.0;
        }
        (*kernelContext_3->ls_0)[t_1] = _S11;
        if(_S19)
        {
            _S11 = (as_type<float>((*(kernelContext_3->dD_0+(base_0 + r_1)))));
        }
        else
        {
            _S11 = 0.0;
        }
        (*kernelContext_3->ds_0)[t_1] = _S11;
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

constant uint fc_REPRODUCIBLE_MATH_0 [[function_constant(2)]];
constant uint REPRODUCIBLE_MATH_0 = is_function_constant_defined(fc_REPRODUCIBLE_MATH_0) ? fc_REPRODUCIBLE_MATH_0 : 0U;
float jmax_0(float a_0, float b_0)
{
    if(a_0 != a_0)
    {
        return a_0;
    }
    bool _S20;
    if(a_0 == 0.0)
    {
        _S20 = b_0 == 0.0;
    }
    else
    {
        _S20 = false;
    }
    if(_S20)
    {
        _S20 = (as_type<uint>((a_0))) == 2147483648U;
    }
    else
    {
        _S20 = false;
    }
    if(_S20)
    {
        return b_0;
    }
    float _S21;
    if(a_0 >= b_0)
    {
        _S21 = a_0;
    }
    else
    {
        _S21 = b_0;
    }
    return _S21;
}

float jmin_0(float a_1, float b_1)
{
    if(a_1 != a_1)
    {
        return a_1;
    }
    bool _S22;
    if(a_1 == 0.0)
    {
        _S22 = b_1 == 0.0;
    }
    else
    {
        _S22 = false;
    }
    if(_S22)
    {
        _S22 = (as_type<uint>((b_1))) == 2147483648U;
    }
    else
    {
        _S22 = false;
    }
    if(_S22)
    {
        return b_1;
    }
    float _S23;
    if(a_1 <= b_1)
    {
        _S23 = a_1;
    }
    else
    {
        _S23 = b_1;
    }
    return _S23;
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
    float _S24;
    if(REPRODUCIBLE_MATH_0 != 0U)
    {
        _S24 = reproducibleExp_0(x_1);
    }
    else
    {
        _S24 = exp(x_1);
    }
    return _S24;
}

void pairs_0(uint t_2, uint k0_1, uint d2_2, KernelContext_0 thread* kernelContext_4)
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
        if(p0_0 < d2_2)
        {
            uint vw_0 = (*kernelContext_4->vs_0)[kv_0[0U] * 65U + p0_0];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + p0_0]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + p0_0]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + p0_0]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + p0_0]), sv_0[0U]));
            uint _S25 = 2U * p0_0;
            float _S26 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S25] * attnLo_0(vw_0);
            dp_0[0U] = _S26;
            dp_0[0U] = _S26 + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S25 + 1U] * attnHi_0(vw_0);
            uint vw_1 = (*kernelContext_4->vs_0)[kv_0[1U] * 65U + p0_0];
            sv_0[1U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + p0_0]), attnHi_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + p0_0]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + p0_0]), attnLo_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + p0_0]), sv_0[1U]));
            float _S27 = dp_0[1U] + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S25] * attnLo_0(vw_1);
            dp_0[1U] = _S27;
            dp_0[1U] = _S27 + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S25 + 1U] * attnHi_0(vw_1);
        }
        uint pr_2 = p0_0 + 1U;
        if(pr_2 < d2_2)
        {
            uint vw_2 = (*kernelContext_4->vs_0)[kv_0[0U] * 65U + pr_2];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_2]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_2]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_2]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_2]), sv_0[0U]));
            uint _S28 = 2U * pr_2;
            float _S29 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S28] * attnLo_0(vw_2);
            dp_0[0U] = _S29;
            dp_0[0U] = _S29 + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S28 + 1U] * attnHi_0(vw_2);
            uint vw_3 = (*kernelContext_4->vs_0)[kv_0[1U] * 65U + pr_2];
            sv_0[1U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_2]), attnHi_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_2]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_2]), attnLo_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_2]), sv_0[1U]));
            float _S30 = dp_0[1U] + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S28] * attnLo_0(vw_3);
            dp_0[1U] = _S30;
            dp_0[1U] = _S30 + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S28 + 1U] * attnHi_0(vw_3);
        }
        uint pr_3 = p0_0 + 2U;
        if(pr_3 < d2_2)
        {
            uint vw_4 = (*kernelContext_4->vs_0)[kv_0[0U] * 65U + pr_3];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_3]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_3]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_3]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_3]), sv_0[0U]));
            uint _S31 = 2U * pr_3;
            float _S32 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S31] * attnLo_0(vw_4);
            dp_0[0U] = _S32;
            dp_0[0U] = _S32 + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S31 + 1U] * attnHi_0(vw_4);
            uint vw_5 = (*kernelContext_4->vs_0)[kv_0[1U] * 65U + pr_3];
            sv_0[1U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_3]), attnHi_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_3]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_3]), attnLo_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_3]), sv_0[1U]));
            float _S33 = dp_0[1U] + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S31] * attnLo_0(vw_5);
            dp_0[1U] = _S33;
            dp_0[1U] = _S33 + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S31 + 1U] * attnHi_0(vw_5);
        }
        uint pr_4 = p0_0 + 3U;
        if(pr_4 < d2_2)
        {
            uint vw_6 = (*kernelContext_4->vs_0)[kv_0[0U] * 65U + pr_4];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_4]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_4]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_4]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_4]), sv_0[0U]));
            uint _S34 = 2U * pr_4;
            float _S35 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S34] * attnLo_0(vw_6);
            dp_0[0U] = _S35;
            dp_0[0U] = _S35 + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S34 + 1U] * attnHi_0(vw_6);
            uint vw_7 = (*kernelContext_4->vs_0)[kv_0[1U] * 65U + pr_4];
            sv_0[1U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_4]), attnHi_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_4]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_4]), attnLo_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_4]), sv_0[1U]));
            float _S36 = dp_0[1U] + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S34] * attnLo_0(vw_7);
            dp_0[1U] = _S36;
            dp_0[1U] = _S36 + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S34 + 1U] * attnHi_0(vw_7);
        }
        uint pr_5 = p0_0 + 4U;
        if(pr_5 < d2_2)
        {
            uint vw_8 = (*kernelContext_4->vs_0)[kv_0[0U] * 65U + pr_5];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_5]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_5]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_5]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_5]), sv_0[0U]));
            uint _S37 = 2U * pr_5;
            float _S38 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S37] * attnLo_0(vw_8);
            dp_0[0U] = _S38;
            dp_0[0U] = _S38 + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S37 + 1U] * attnHi_0(vw_8);
            uint vw_9 = (*kernelContext_4->vs_0)[kv_0[1U] * 65U + pr_5];
            sv_0[1U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_5]), attnHi_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_5]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_5]), attnLo_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_5]), sv_0[1U]));
            float _S39 = dp_0[1U] + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S37] * attnLo_0(vw_9);
            dp_0[1U] = _S39;
            dp_0[1U] = _S39 + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S37 + 1U] * attnHi_0(vw_9);
        }
        uint pr_6 = p0_0 + 5U;
        if(pr_6 < d2_2)
        {
            uint vw_10 = (*kernelContext_4->vs_0)[kv_0[0U] * 65U + pr_6];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_6]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_6]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_6]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_6]), sv_0[0U]));
            uint _S40 = 2U * pr_6;
            float _S41 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S40] * attnLo_0(vw_10);
            dp_0[0U] = _S41;
            dp_0[0U] = _S41 + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S40 + 1U] * attnHi_0(vw_10);
            uint vw_11 = (*kernelContext_4->vs_0)[kv_0[1U] * 65U + pr_6];
            sv_0[1U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_6]), attnHi_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_6]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_6]), attnLo_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_6]), sv_0[1U]));
            float _S42 = dp_0[1U] + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S40] * attnLo_0(vw_11);
            dp_0[1U] = _S42;
            dp_0[1U] = _S42 + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S40 + 1U] * attnHi_0(vw_11);
        }
        uint pr_7 = p0_0 + 6U;
        if(pr_7 < d2_2)
        {
            uint vw_12 = (*kernelContext_4->vs_0)[kv_0[0U] * 65U + pr_7];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_7]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_7]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_7]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_7]), sv_0[0U]));
            uint _S43 = 2U * pr_7;
            float _S44 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S43] * attnLo_0(vw_12);
            dp_0[0U] = _S44;
            dp_0[0U] = _S44 + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S43 + 1U] * attnHi_0(vw_12);
            uint vw_13 = (*kernelContext_4->vs_0)[kv_0[1U] * 65U + pr_7];
            sv_0[1U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_7]), attnHi_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_7]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_7]), attnLo_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_7]), sv_0[1U]));
            float _S45 = dp_0[1U] + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S43] * attnLo_0(vw_13);
            dp_0[1U] = _S45;
            dp_0[1U] = _S45 + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S43 + 1U] * attnHi_0(vw_13);
        }
        uint pr_8 = p0_0 + 7U;
        if(pr_8 < d2_2)
        {
            uint vw_14 = (*kernelContext_4->vs_0)[kv_0[0U] * 65U + pr_8];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_8]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_8]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 65U + pr_8]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 65U + pr_8]), sv_0[0U]));
            uint _S46 = 2U * pr_8;
            float _S47 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S46] * attnLo_0(vw_14);
            dp_0[0U] = _S47;
            dp_0[0U] = _S47 + (*kernelContext_4->dos_0)[ii_0[0U] * 129U + _S46 + 1U] * attnHi_0(vw_14);
            uint vw_15 = (*kernelContext_4->vs_0)[kv_0[1U] * 65U + pr_8];
            sv_0[1U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_8]), attnHi_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_8]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[1U] * 65U + pr_8]), attnLo_0((*kernelContext_4->ks_0)[kv_0[1U] * 65U + pr_8]), sv_0[1U]));
            float _S48 = dp_0[1U] + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S46] * attnLo_0(vw_15);
            dp_0[1U] = _S48;
            dp_0[1U] = _S48 + (*kernelContext_4->dos_0)[ii_0[1U] * 129U + _S46 + 1U] * attnHi_0(vw_15);
        }
        p0_0 = p0_0 + 8U;
    }
    uint i_1 = ii_0[0U];
    uint kk_1 = kv_0[0U];
    bool live_0 = (k0_1 + kv_0[0U]) < (*kernelContext_4->qs_0)[ii_0[0U] * 65U + 64U];
    float pv_0;
    if(live_0)
    {
        pv_0 = attentionExp_0(sv_0[0U] * kernelContext_4->p_0->scale_0 - (*kernelContext_4->ls_0)[i_1]);
    }
    else
    {
        pv_0 = 0.0;
    }
    uint _S49 = i_1 * 16U + kk_1;
    (*kernelContext_4->ps_0)[_S49] = pv_0;
    if(live_0)
    {
        pv_0 = pv_0 * (dp_0[0U] - (*kernelContext_4->ds_0)[i_1]);
    }
    else
    {
        pv_0 = 0.0;
    }
    (*kernelContext_4->dss_0)[_S49] = pv_0;
    uint i_2 = ii_0[1U];
    uint kk_2 = kv_0[1U];
    bool live_1 = (k0_1 + kv_0[1U]) < (*kernelContext_4->qs_0)[ii_0[1U] * 65U + 64U];
    if(live_1)
    {
        pv_0 = attentionExp_0(sv_0[1U] * kernelContext_4->p_0->scale_0 - (*kernelContext_4->ls_0)[i_2]);
    }
    else
    {
        pv_0 = 0.0;
    }
    uint _S50 = i_2 * 16U + kk_2;
    (*kernelContext_4->ps_0)[_S50] = pv_0;
    if(live_1)
    {
        pv_0 = pv_0 * (dp_0[1U] - (*kernelContext_4->ds_0)[i_2]);
    }
    else
    {
        pv_0 = 0.0;
    }
    (*kernelContext_4->dss_0)[_S50] = pv_0;
    return;
}

float half2At_0(uint w_2, uint c_1)
{
    float _S51;
    if((c_1 & 1U) == 0U)
    {
        _S51 = attnLo_0(w_2);
    }
    else
    {
        _S51 = attnHi_0(w_2);
    }
    return _S51;
}

[[kernel]] void attn_bwd_kv_128(uint3 group_0 [[threadgroup_position_in_grid]], uint3 local_0 [[thread_position_in_threadgroup]], AttnBwdParams_0 constant* p_1 [[buffer(8)]], uint device* dD_1 [[buffer(5)]], uint device* k_2 [[buffer(1)]], uint device* v_1 [[buffer(2)]], uint device* q_1 [[buffer(0)]], float device* dO_1 [[buffer(3)]], float device* lse_1 [[buffer(4)]], float device* out0_1 [[buffer(6)]], float device* out1_1 [[buffer(7)]])
{
    thread KernelContext_0 kernelContext_5;
    (&kernelContext_5)->p_0 = p_1;
    (&kernelContext_5)->dD_0 = dD_1;
    (&kernelContext_5)->k_0 = k_2;
    (&kernelContext_5)->v_0 = v_1;
    (&kernelContext_5)->q_0 = q_1;
    (&kernelContext_5)->dO_0 = dO_1;
    (&kernelContext_5)->lse_0 = lse_1;
    (&kernelContext_5)->out0_0 = out0_1;
    (&kernelContext_5)->out1_0 = out1_1;
    threadgroup array<uint, int(1040)> ks_1;
    (&kernelContext_5)->ks_0 = &ks_1;
    threadgroup array<uint, int(1040)> vs_1;
    (&kernelContext_5)->vs_0 = &vs_1;
    threadgroup array<uint, int(1040)> qs_1;
    (&kernelContext_5)->qs_0 = &qs_1;
    threadgroup array<float, int(2064)> dos_1;
    (&kernelContext_5)->dos_0 = &dos_1;
    threadgroup array<float, int(16)> ls_1;
    (&kernelContext_5)->ls_0 = &ls_1;
    threadgroup array<float, int(16)> ds_1;
    (&kernelContext_5)->ds_0 = &ds_1;
    threadgroup array<float, int(256)> ps_1;
    (&kernelContext_5)->ps_0 = &ps_1;
    threadgroup array<float, int(256)> dss_1;
    (&kernelContext_5)->dss_0 = &dss_1;
    uint t_3 = local_0.x;
    uint kvHead_1 = group_0.y;
    uint d2_3 = p_1->headDim_0 / 2U;
    uint hpk_0 = p_1->heads_0 / p_1->kvHeads_0;
    uint rows_1 = hpk_0 * (&kernelContext_5)->p_0->queries_0;
    uint _S52 = kvHead_1 * rows_1;
    uint _S53 = (&kernelContext_5)->p_0->keys_0 - (&kernelContext_5)->p_0->queries_0;
    uint owner_0 = t_3 / 8U;
    uint _S54 = t_3 % 8U;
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
    uint k0_2 = group_0.x * 16U;
    uint _S55 = maxValidKeys_0(kvHead_1 * hpk_0, (kvHead_1 + 1U) * hpk_0 - 1U, &kernelContext_5);
    loadKeys_0(t_3, kvHead_1, k0_2, d2_3, _S55, &kernelContext_5);
    uint r0_1 = 0U;
    for(;;)
    {
        bool _S56;
        if(r0_1 < rows_1)
        {
            _S56 = k0_2 < _S55;
        }
        else
        {
            _S56 = false;
        }
        if(_S56)
        {
        }
        else
        {
            break;
        }
        uint i_3;
        if(((&kernelContext_5)->p_0->causal_0) != 0U)
        {
            uint rLast_0 = min(r0_1 + 16U, rows_1) - 1U;
            uint _S57 = r0_1 / (&kernelContext_5)->p_0->queries_0;
            uint _S58 = rLast_0 / (&kernelContext_5)->p_0->queries_0;
            if(_S57 != _S58)
            {
                i_3 = (&kernelContext_5)->p_0->queries_0 - 1U;
            }
            else
            {
                uint _S59 = rLast_0 % (&kernelContext_5)->p_0->queries_0;
                i_3 = _S59;
            }
            if((i_3 + _S53) < k0_2)
            {
                r0_1 = r0_1 + 16U;
                continue;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loadRows_0(t_3, _S52, r0_1, rows_1, d2_3, &kernelContext_5);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pairs_0(t_3, k0_2, d2_3, &kernelContext_5);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        i_3 = 0U;
        for(;;)
        {
            if(i_3 < 16U)
            {
            }
            else
            {
                break;
            }
            uint _S60 = i_3 * 16U + owner_0;
            float _S61 = (*(&kernelContext_5)->ps_0)[_S60];
            float _S62 = (*(&kernelContext_5)->dss_0)[_S60];
            uint _S63 = i_3 * 129U;
            a1_0[0U] = a1_0[0U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + _S54];
            uint _S64 = i_3 * 65U;
            a0_0[0U] = a0_0[0U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + _S54 / 2U], _S54);
            uint col_0 = _S54 + 8U;
            a1_0[1U] = a1_0[1U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_0];
            a0_0[1U] = a0_0[1U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_0 / 2U], col_0);
            uint col_1 = _S54 + 16U;
            a1_0[2U] = a1_0[2U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_1];
            a0_0[2U] = a0_0[2U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_1 / 2U], col_1);
            uint col_2 = _S54 + 24U;
            a1_0[3U] = a1_0[3U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_2];
            a0_0[3U] = a0_0[3U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_2 / 2U], col_2);
            uint col_3 = _S54 + 32U;
            a1_0[4U] = a1_0[4U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_3];
            a0_0[4U] = a0_0[4U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_3 / 2U], col_3);
            uint col_4 = _S54 + 40U;
            a1_0[5U] = a1_0[5U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_4];
            a0_0[5U] = a0_0[5U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_4 / 2U], col_4);
            uint col_5 = _S54 + 48U;
            a1_0[6U] = a1_0[6U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_5];
            a0_0[6U] = a0_0[6U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_5 / 2U], col_5);
            uint col_6 = _S54 + 56U;
            a1_0[7U] = a1_0[7U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_6];
            a0_0[7U] = a0_0[7U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_6 / 2U], col_6);
            uint col_7 = _S54 + 64U;
            a1_0[8U] = a1_0[8U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_7];
            a0_0[8U] = a0_0[8U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_7 / 2U], col_7);
            uint col_8 = _S54 + 72U;
            a1_0[9U] = a1_0[9U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_8];
            a0_0[9U] = a0_0[9U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_8 / 2U], col_8);
            uint col_9 = _S54 + 80U;
            a1_0[10U] = a1_0[10U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_9];
            a0_0[10U] = a0_0[10U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_9 / 2U], col_9);
            uint col_10 = _S54 + 88U;
            a1_0[11U] = a1_0[11U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_10];
            a0_0[11U] = a0_0[11U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_10 / 2U], col_10);
            uint col_11 = _S54 + 96U;
            a1_0[12U] = a1_0[12U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_11];
            a0_0[12U] = a0_0[12U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_11 / 2U], col_11);
            uint col_12 = _S54 + 104U;
            a1_0[13U] = a1_0[13U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_12];
            a0_0[13U] = a0_0[13U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_12 / 2U], col_12);
            uint col_13 = _S54 + 112U;
            a1_0[14U] = a1_0[14U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_13];
            a0_0[14U] = a0_0[14U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_13 / 2U], col_13);
            uint col_14 = _S54 + 120U;
            a1_0[15U] = a1_0[15U] + _S61 * (*(&kernelContext_5)->dos_0)[_S63 + col_14];
            a0_0[15U] = a0_0[15U] + _S62 * half2At_0((*(&kernelContext_5)->qs_0)[_S64 + col_14 / 2U], col_14);
            i_3 = i_3 + 1U;
        }
        r0_1 = r0_1 + 16U;
    }
    uint key_1 = k0_2 + owner_0;
    if(key_1 < ((&kernelContext_5)->p_0->keys_0))
    {
        uint _S65 = (kvHead_1 * (&kernelContext_5)->p_0->cacheKeys_0 + key_1) * p_1->headDim_0;
        float _S66;
        if(_S54 < (p_1->headDim_0))
        {
            uint _S67 = _S65 + _S54;
            float device* _S68 = (&kernelContext_5)->out0_0+_S67;
            if(key_1 < _S55)
            {
                _S66 = a0_0[0U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S68 = _S66;
            *((&kernelContext_5)->out1_0+_S67) = a1_0[0U];
        }
        uint col_15 = _S54 + 8U;
        if(col_15 < (p_1->headDim_0))
        {
            uint _S69 = _S65 + col_15;
            float device* _S70 = (&kernelContext_5)->out0_0+_S69;
            if(key_1 < _S55)
            {
                _S66 = a0_0[1U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S70 = _S66;
            *((&kernelContext_5)->out1_0+_S69) = a1_0[1U];
        }
        uint col_16 = _S54 + 16U;
        if(col_16 < (p_1->headDim_0))
        {
            uint _S71 = _S65 + col_16;
            float device* _S72 = (&kernelContext_5)->out0_0+_S71;
            if(key_1 < _S55)
            {
                _S66 = a0_0[2U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S72 = _S66;
            *((&kernelContext_5)->out1_0+_S71) = a1_0[2U];
        }
        uint col_17 = _S54 + 24U;
        if(col_17 < (p_1->headDim_0))
        {
            uint _S73 = _S65 + col_17;
            float device* _S74 = (&kernelContext_5)->out0_0+_S73;
            if(key_1 < _S55)
            {
                _S66 = a0_0[3U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S74 = _S66;
            *((&kernelContext_5)->out1_0+_S73) = a1_0[3U];
        }
        uint col_18 = _S54 + 32U;
        if(col_18 < (p_1->headDim_0))
        {
            uint _S75 = _S65 + col_18;
            float device* _S76 = (&kernelContext_5)->out0_0+_S75;
            if(key_1 < _S55)
            {
                _S66 = a0_0[4U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S76 = _S66;
            *((&kernelContext_5)->out1_0+_S75) = a1_0[4U];
        }
        uint col_19 = _S54 + 40U;
        if(col_19 < (p_1->headDim_0))
        {
            uint _S77 = _S65 + col_19;
            float device* _S78 = (&kernelContext_5)->out0_0+_S77;
            if(key_1 < _S55)
            {
                _S66 = a0_0[5U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S78 = _S66;
            *((&kernelContext_5)->out1_0+_S77) = a1_0[5U];
        }
        uint col_20 = _S54 + 48U;
        if(col_20 < (p_1->headDim_0))
        {
            uint _S79 = _S65 + col_20;
            float device* _S80 = (&kernelContext_5)->out0_0+_S79;
            if(key_1 < _S55)
            {
                _S66 = a0_0[6U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S80 = _S66;
            *((&kernelContext_5)->out1_0+_S79) = a1_0[6U];
        }
        uint col_21 = _S54 + 56U;
        if(col_21 < (p_1->headDim_0))
        {
            uint _S81 = _S65 + col_21;
            float device* _S82 = (&kernelContext_5)->out0_0+_S81;
            if(key_1 < _S55)
            {
                _S66 = a0_0[7U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S82 = _S66;
            *((&kernelContext_5)->out1_0+_S81) = a1_0[7U];
        }
        uint col_22 = _S54 + 64U;
        if(col_22 < (p_1->headDim_0))
        {
            uint _S83 = _S65 + col_22;
            float device* _S84 = (&kernelContext_5)->out0_0+_S83;
            if(key_1 < _S55)
            {
                _S66 = a0_0[8U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S84 = _S66;
            *((&kernelContext_5)->out1_0+_S83) = a1_0[8U];
        }
        uint col_23 = _S54 + 72U;
        if(col_23 < (p_1->headDim_0))
        {
            uint _S85 = _S65 + col_23;
            float device* _S86 = (&kernelContext_5)->out0_0+_S85;
            if(key_1 < _S55)
            {
                _S66 = a0_0[9U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S86 = _S66;
            *((&kernelContext_5)->out1_0+_S85) = a1_0[9U];
        }
        uint col_24 = _S54 + 80U;
        if(col_24 < (p_1->headDim_0))
        {
            uint _S87 = _S65 + col_24;
            float device* _S88 = (&kernelContext_5)->out0_0+_S87;
            if(key_1 < _S55)
            {
                _S66 = a0_0[10U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S88 = _S66;
            *((&kernelContext_5)->out1_0+_S87) = a1_0[10U];
        }
        uint col_25 = _S54 + 88U;
        if(col_25 < (p_1->headDim_0))
        {
            uint _S89 = _S65 + col_25;
            float device* _S90 = (&kernelContext_5)->out0_0+_S89;
            if(key_1 < _S55)
            {
                _S66 = a0_0[11U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S90 = _S66;
            *((&kernelContext_5)->out1_0+_S89) = a1_0[11U];
        }
        uint col_26 = _S54 + 96U;
        if(col_26 < (p_1->headDim_0))
        {
            uint _S91 = _S65 + col_26;
            float device* _S92 = (&kernelContext_5)->out0_0+_S91;
            if(key_1 < _S55)
            {
                _S66 = a0_0[12U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S92 = _S66;
            *((&kernelContext_5)->out1_0+_S91) = a1_0[12U];
        }
        uint col_27 = _S54 + 104U;
        if(col_27 < (p_1->headDim_0))
        {
            uint _S93 = _S65 + col_27;
            float device* _S94 = (&kernelContext_5)->out0_0+_S93;
            if(key_1 < _S55)
            {
                _S66 = a0_0[13U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S94 = _S66;
            *((&kernelContext_5)->out1_0+_S93) = a1_0[13U];
        }
        uint col_28 = _S54 + 112U;
        if(col_28 < (p_1->headDim_0))
        {
            uint _S95 = _S65 + col_28;
            float device* _S96 = (&kernelContext_5)->out0_0+_S95;
            if(key_1 < _S55)
            {
                _S66 = a0_0[14U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S96 = _S66;
            *((&kernelContext_5)->out1_0+_S95) = a1_0[14U];
        }
        uint col_29 = _S54 + 120U;
        if(col_29 < (p_1->headDim_0))
        {
            uint _S97 = _S65 + col_29;
            float device* _S98 = (&kernelContext_5)->out0_0+_S97;
            if(key_1 < _S55)
            {
                _S66 = a0_0[15U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S66 = 0.0;
            }
            *_S98 = _S66;
            *((&kernelContext_5)->out1_0+_S97) = a1_0[15U];
        }
    }
    return;
}


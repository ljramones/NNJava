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
    array<uint, int(2064)> threadgroup* ks_0;
    array<uint, int(2064)> threadgroup* vs_0;
    array<uint, int(1032)> threadgroup* qs_0;
    array<float, int(2056)> threadgroup* dos_0;
    array<float, int(8)> threadgroup* ls_0;
    array<float, int(8)> threadgroup* ds_0;
    array<float, int(128)> threadgroup* ps_0;
    array<float, int(128)> threadgroup* dss_0;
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
        if(e_0 < 2048U)
        {
        }
        else
        {
            break;
        }
        uint kk_0 = e_0 / 128U;
        uint pr_0 = e_0 % 128U;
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
        uint _S5 = kk_0 * 129U + pr_0;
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
        uint i_0 = e_1 / 128U;
        uint pr_1 = e_1 % 128U;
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
        (*kernelContext_3->qs_0)[i_0 * 129U + pr_1] = end_2;
        uint _S14 = 2U * pr_1;
        uint _S15 = i_0 * 257U + _S14;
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
    if(t_1 < 8U)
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
        (*kernelContext_3->qs_0)[t_1 * 129U + 128U] = end_2;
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
    thread array<uint, int(1)> ii_0;
    ii_0[0U] = t_2 / 16U;
    thread array<uint, int(1)> kv_0;
    kv_0[0U] = t_2 % 16U;
    thread array<float, int(1)> sv_0;
    sv_0[0U] = 0.0;
    thread array<float, int(1)> dp_0;
    dp_0[0U] = 0.0;
    uint p0_0 = 0U;
    for(;;)
    {
        if(p0_0 < 128U)
        {
        }
        else
        {
            break;
        }
        if(p0_0 < d2_2)
        {
            uint vw_0 = (*kernelContext_4->vs_0)[kv_0[0U] * 129U + p0_0];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + p0_0]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + p0_0]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + p0_0]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + p0_0]), sv_0[0U]));
            uint _S25 = 2U * p0_0;
            float _S26 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S25] * attnLo_0(vw_0);
            dp_0[0U] = _S26;
            dp_0[0U] = _S26 + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S25 + 1U] * attnHi_0(vw_0);
        }
        uint pr_2 = p0_0 + 1U;
        if(pr_2 < d2_2)
        {
            uint vw_1 = (*kernelContext_4->vs_0)[kv_0[0U] * 129U + pr_2];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_2]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_2]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_2]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_2]), sv_0[0U]));
            uint _S27 = 2U * pr_2;
            float _S28 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S27] * attnLo_0(vw_1);
            dp_0[0U] = _S28;
            dp_0[0U] = _S28 + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S27 + 1U] * attnHi_0(vw_1);
        }
        uint pr_3 = p0_0 + 2U;
        if(pr_3 < d2_2)
        {
            uint vw_2 = (*kernelContext_4->vs_0)[kv_0[0U] * 129U + pr_3];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_3]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_3]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_3]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_3]), sv_0[0U]));
            uint _S29 = 2U * pr_3;
            float _S30 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S29] * attnLo_0(vw_2);
            dp_0[0U] = _S30;
            dp_0[0U] = _S30 + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S29 + 1U] * attnHi_0(vw_2);
        }
        uint pr_4 = p0_0 + 3U;
        if(pr_4 < d2_2)
        {
            uint vw_3 = (*kernelContext_4->vs_0)[kv_0[0U] * 129U + pr_4];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_4]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_4]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_4]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_4]), sv_0[0U]));
            uint _S31 = 2U * pr_4;
            float _S32 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S31] * attnLo_0(vw_3);
            dp_0[0U] = _S32;
            dp_0[0U] = _S32 + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S31 + 1U] * attnHi_0(vw_3);
        }
        uint pr_5 = p0_0 + 4U;
        if(pr_5 < d2_2)
        {
            uint vw_4 = (*kernelContext_4->vs_0)[kv_0[0U] * 129U + pr_5];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_5]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_5]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_5]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_5]), sv_0[0U]));
            uint _S33 = 2U * pr_5;
            float _S34 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S33] * attnLo_0(vw_4);
            dp_0[0U] = _S34;
            dp_0[0U] = _S34 + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S33 + 1U] * attnHi_0(vw_4);
        }
        uint pr_6 = p0_0 + 5U;
        if(pr_6 < d2_2)
        {
            uint vw_5 = (*kernelContext_4->vs_0)[kv_0[0U] * 129U + pr_6];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_6]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_6]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_6]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_6]), sv_0[0U]));
            uint _S35 = 2U * pr_6;
            float _S36 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S35] * attnLo_0(vw_5);
            dp_0[0U] = _S36;
            dp_0[0U] = _S36 + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S35 + 1U] * attnHi_0(vw_5);
        }
        uint pr_7 = p0_0 + 6U;
        if(pr_7 < d2_2)
        {
            uint vw_6 = (*kernelContext_4->vs_0)[kv_0[0U] * 129U + pr_7];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_7]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_7]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_7]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_7]), sv_0[0U]));
            uint _S37 = 2U * pr_7;
            float _S38 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S37] * attnLo_0(vw_6);
            dp_0[0U] = _S38;
            dp_0[0U] = _S38 + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S37 + 1U] * attnHi_0(vw_6);
        }
        uint pr_8 = p0_0 + 7U;
        if(pr_8 < d2_2)
        {
            uint vw_7 = (*kernelContext_4->vs_0)[kv_0[0U] * 129U + pr_8];
            sv_0[0U] = fma(attnHi_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_8]), attnHi_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_8]), fma(attnLo_0((*kernelContext_4->qs_0)[ii_0[0U] * 129U + pr_8]), attnLo_0((*kernelContext_4->ks_0)[kv_0[0U] * 129U + pr_8]), sv_0[0U]));
            uint _S39 = 2U * pr_8;
            float _S40 = dp_0[0U] + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S39] * attnLo_0(vw_7);
            dp_0[0U] = _S40;
            dp_0[0U] = _S40 + (*kernelContext_4->dos_0)[ii_0[0U] * 257U + _S39 + 1U] * attnHi_0(vw_7);
        }
        p0_0 = p0_0 + 8U;
    }
    uint i_1 = ii_0[0U];
    uint kk_1 = kv_0[0U];
    bool live_0 = (k0_1 + kv_0[0U]) < (*kernelContext_4->qs_0)[ii_0[0U] * 129U + 128U];
    float pv_0;
    if(live_0)
    {
        pv_0 = attentionExp_0(sv_0[0U] * kernelContext_4->p_0->scale_0 - (*kernelContext_4->ls_0)[i_1]);
    }
    else
    {
        pv_0 = 0.0;
    }
    uint _S41 = i_1 * 16U + kk_1;
    (*kernelContext_4->ps_0)[_S41] = pv_0;
    if(live_0)
    {
        pv_0 = pv_0 * (dp_0[0U] - (*kernelContext_4->ds_0)[i_1]);
    }
    else
    {
        pv_0 = 0.0;
    }
    (*kernelContext_4->dss_0)[_S41] = pv_0;
    return;
}

float half2At_0(uint w_2, uint c_1)
{
    float _S42;
    if((c_1 & 1U) == 0U)
    {
        _S42 = attnLo_0(w_2);
    }
    else
    {
        _S42 = attnHi_0(w_2);
    }
    return _S42;
}

[[kernel]] void attn_bwd_kv_256(uint3 group_0 [[threadgroup_position_in_grid]], uint3 local_0 [[thread_position_in_threadgroup]], AttnBwdParams_0 constant* p_1 [[buffer(8)]], uint device* dD_1 [[buffer(5)]], uint device* k_2 [[buffer(1)]], uint device* v_1 [[buffer(2)]], uint device* q_1 [[buffer(0)]], float device* dO_1 [[buffer(3)]], float device* lse_1 [[buffer(4)]], float device* out0_1 [[buffer(6)]], float device* out1_1 [[buffer(7)]])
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
    threadgroup array<uint, int(2064)> ks_1;
    (&kernelContext_5)->ks_0 = &ks_1;
    threadgroup array<uint, int(2064)> vs_1;
    (&kernelContext_5)->vs_0 = &vs_1;
    threadgroup array<uint, int(1032)> qs_1;
    (&kernelContext_5)->qs_0 = &qs_1;
    threadgroup array<float, int(2056)> dos_1;
    (&kernelContext_5)->dos_0 = &dos_1;
    threadgroup array<float, int(8)> ls_1;
    (&kernelContext_5)->ls_0 = &ls_1;
    threadgroup array<float, int(8)> ds_1;
    (&kernelContext_5)->ds_0 = &ds_1;
    threadgroup array<float, int(128)> ps_1;
    (&kernelContext_5)->ps_0 = &ps_1;
    threadgroup array<float, int(128)> dss_1;
    (&kernelContext_5)->dss_0 = &dss_1;
    uint t_3 = local_0.x;
    uint kvHead_1 = group_0.y;
    uint d2_3 = p_1->headDim_0 / 2U;
    uint hpk_0 = p_1->heads_0 / p_1->kvHeads_0;
    uint rows_1 = hpk_0 * (&kernelContext_5)->p_0->queries_0;
    uint _S43 = kvHead_1 * rows_1;
    uint _S44 = (&kernelContext_5)->p_0->keys_0 - (&kernelContext_5)->p_0->queries_0;
    uint owner_0 = t_3 / 8U;
    uint _S45 = t_3 % 8U;
    thread array<float, int(32)> a0_0;
    a0_0[0U] = 0.0;
    thread array<float, int(32)> a1_0;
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
    a0_0[16U] = 0.0;
    a1_0[16U] = 0.0;
    a0_0[17U] = 0.0;
    a1_0[17U] = 0.0;
    a0_0[18U] = 0.0;
    a1_0[18U] = 0.0;
    a0_0[19U] = 0.0;
    a1_0[19U] = 0.0;
    a0_0[20U] = 0.0;
    a1_0[20U] = 0.0;
    a0_0[21U] = 0.0;
    a1_0[21U] = 0.0;
    a0_0[22U] = 0.0;
    a1_0[22U] = 0.0;
    a0_0[23U] = 0.0;
    a1_0[23U] = 0.0;
    a0_0[24U] = 0.0;
    a1_0[24U] = 0.0;
    a0_0[25U] = 0.0;
    a1_0[25U] = 0.0;
    a0_0[26U] = 0.0;
    a1_0[26U] = 0.0;
    a0_0[27U] = 0.0;
    a1_0[27U] = 0.0;
    a0_0[28U] = 0.0;
    a1_0[28U] = 0.0;
    a0_0[29U] = 0.0;
    a1_0[29U] = 0.0;
    a0_0[30U] = 0.0;
    a1_0[30U] = 0.0;
    a0_0[31U] = 0.0;
    a1_0[31U] = 0.0;
    uint k0_2 = group_0.x * 16U;
    uint _S46 = maxValidKeys_0(kvHead_1 * hpk_0, (kvHead_1 + 1U) * hpk_0 - 1U, &kernelContext_5);
    loadKeys_0(t_3, kvHead_1, k0_2, d2_3, _S46, &kernelContext_5);
    uint r0_1 = 0U;
    for(;;)
    {
        bool _S47;
        if(r0_1 < rows_1)
        {
            _S47 = k0_2 < _S46;
        }
        else
        {
            _S47 = false;
        }
        if(_S47)
        {
        }
        else
        {
            break;
        }
        uint i_2;
        if(((&kernelContext_5)->p_0->causal_0) != 0U)
        {
            uint rLast_0 = min(r0_1 + 8U, rows_1) - 1U;
            uint _S48 = r0_1 / (&kernelContext_5)->p_0->queries_0;
            uint _S49 = rLast_0 / (&kernelContext_5)->p_0->queries_0;
            if(_S48 != _S49)
            {
                i_2 = (&kernelContext_5)->p_0->queries_0 - 1U;
            }
            else
            {
                uint _S50 = rLast_0 % (&kernelContext_5)->p_0->queries_0;
                i_2 = _S50;
            }
            if((i_2 + _S44) < k0_2)
            {
                r0_1 = r0_1 + 8U;
                continue;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loadRows_0(t_3, _S43, r0_1, rows_1, d2_3, &kernelContext_5);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pairs_0(t_3, k0_2, d2_3, &kernelContext_5);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        i_2 = 0U;
        for(;;)
        {
            if(i_2 < 8U)
            {
            }
            else
            {
                break;
            }
            uint _S51 = i_2 * 16U + owner_0;
            float _S52 = (*(&kernelContext_5)->ps_0)[_S51];
            float _S53 = (*(&kernelContext_5)->dss_0)[_S51];
            uint _S54 = i_2 * 257U;
            a1_0[0U] = a1_0[0U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + _S45];
            uint _S55 = i_2 * 129U;
            a0_0[0U] = a0_0[0U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + _S45 / 2U], _S45);
            uint col_0 = _S45 + 8U;
            a1_0[1U] = a1_0[1U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_0];
            a0_0[1U] = a0_0[1U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_0 / 2U], col_0);
            uint col_1 = _S45 + 16U;
            a1_0[2U] = a1_0[2U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_1];
            a0_0[2U] = a0_0[2U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_1 / 2U], col_1);
            uint col_2 = _S45 + 24U;
            a1_0[3U] = a1_0[3U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_2];
            a0_0[3U] = a0_0[3U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_2 / 2U], col_2);
            uint col_3 = _S45 + 32U;
            a1_0[4U] = a1_0[4U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_3];
            a0_0[4U] = a0_0[4U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_3 / 2U], col_3);
            uint col_4 = _S45 + 40U;
            a1_0[5U] = a1_0[5U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_4];
            a0_0[5U] = a0_0[5U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_4 / 2U], col_4);
            uint col_5 = _S45 + 48U;
            a1_0[6U] = a1_0[6U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_5];
            a0_0[6U] = a0_0[6U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_5 / 2U], col_5);
            uint col_6 = _S45 + 56U;
            a1_0[7U] = a1_0[7U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_6];
            a0_0[7U] = a0_0[7U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_6 / 2U], col_6);
            uint col_7 = _S45 + 64U;
            a1_0[8U] = a1_0[8U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_7];
            a0_0[8U] = a0_0[8U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_7 / 2U], col_7);
            uint col_8 = _S45 + 72U;
            a1_0[9U] = a1_0[9U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_8];
            a0_0[9U] = a0_0[9U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_8 / 2U], col_8);
            uint col_9 = _S45 + 80U;
            a1_0[10U] = a1_0[10U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_9];
            a0_0[10U] = a0_0[10U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_9 / 2U], col_9);
            uint col_10 = _S45 + 88U;
            a1_0[11U] = a1_0[11U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_10];
            a0_0[11U] = a0_0[11U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_10 / 2U], col_10);
            uint col_11 = _S45 + 96U;
            a1_0[12U] = a1_0[12U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_11];
            a0_0[12U] = a0_0[12U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_11 / 2U], col_11);
            uint col_12 = _S45 + 104U;
            a1_0[13U] = a1_0[13U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_12];
            a0_0[13U] = a0_0[13U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_12 / 2U], col_12);
            uint col_13 = _S45 + 112U;
            a1_0[14U] = a1_0[14U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_13];
            a0_0[14U] = a0_0[14U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_13 / 2U], col_13);
            uint col_14 = _S45 + 120U;
            a1_0[15U] = a1_0[15U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_14];
            a0_0[15U] = a0_0[15U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_14 / 2U], col_14);
            uint col_15 = _S45 + 128U;
            a1_0[16U] = a1_0[16U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_15];
            a0_0[16U] = a0_0[16U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_15 / 2U], col_15);
            uint col_16 = _S45 + 136U;
            a1_0[17U] = a1_0[17U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_16];
            a0_0[17U] = a0_0[17U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_16 / 2U], col_16);
            uint col_17 = _S45 + 144U;
            a1_0[18U] = a1_0[18U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_17];
            a0_0[18U] = a0_0[18U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_17 / 2U], col_17);
            uint col_18 = _S45 + 152U;
            a1_0[19U] = a1_0[19U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_18];
            a0_0[19U] = a0_0[19U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_18 / 2U], col_18);
            uint col_19 = _S45 + 160U;
            a1_0[20U] = a1_0[20U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_19];
            a0_0[20U] = a0_0[20U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_19 / 2U], col_19);
            uint col_20 = _S45 + 168U;
            a1_0[21U] = a1_0[21U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_20];
            a0_0[21U] = a0_0[21U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_20 / 2U], col_20);
            uint col_21 = _S45 + 176U;
            a1_0[22U] = a1_0[22U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_21];
            a0_0[22U] = a0_0[22U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_21 / 2U], col_21);
            uint col_22 = _S45 + 184U;
            a1_0[23U] = a1_0[23U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_22];
            a0_0[23U] = a0_0[23U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_22 / 2U], col_22);
            uint col_23 = _S45 + 192U;
            a1_0[24U] = a1_0[24U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_23];
            a0_0[24U] = a0_0[24U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_23 / 2U], col_23);
            uint col_24 = _S45 + 200U;
            a1_0[25U] = a1_0[25U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_24];
            a0_0[25U] = a0_0[25U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_24 / 2U], col_24);
            uint col_25 = _S45 + 208U;
            a1_0[26U] = a1_0[26U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_25];
            a0_0[26U] = a0_0[26U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_25 / 2U], col_25);
            uint col_26 = _S45 + 216U;
            a1_0[27U] = a1_0[27U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_26];
            a0_0[27U] = a0_0[27U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_26 / 2U], col_26);
            uint col_27 = _S45 + 224U;
            a1_0[28U] = a1_0[28U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_27];
            a0_0[28U] = a0_0[28U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_27 / 2U], col_27);
            uint col_28 = _S45 + 232U;
            a1_0[29U] = a1_0[29U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_28];
            a0_0[29U] = a0_0[29U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_28 / 2U], col_28);
            uint col_29 = _S45 + 240U;
            a1_0[30U] = a1_0[30U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_29];
            a0_0[30U] = a0_0[30U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_29 / 2U], col_29);
            uint col_30 = _S45 + 248U;
            a1_0[31U] = a1_0[31U] + _S52 * (*(&kernelContext_5)->dos_0)[_S54 + col_30];
            a0_0[31U] = a0_0[31U] + _S53 * half2At_0((*(&kernelContext_5)->qs_0)[_S55 + col_30 / 2U], col_30);
            i_2 = i_2 + 1U;
        }
        r0_1 = r0_1 + 8U;
    }
    uint key_1 = k0_2 + owner_0;
    if(key_1 < ((&kernelContext_5)->p_0->keys_0))
    {
        uint _S56 = (kvHead_1 * (&kernelContext_5)->p_0->cacheKeys_0 + key_1) * p_1->headDim_0;
        float _S57;
        if(_S45 < (p_1->headDim_0))
        {
            uint _S58 = _S56 + _S45;
            float device* _S59 = (&kernelContext_5)->out0_0+_S58;
            if(key_1 < _S46)
            {
                _S57 = a0_0[0U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S59 = _S57;
            *((&kernelContext_5)->out1_0+_S58) = a1_0[0U];
        }
        uint col_31 = _S45 + 8U;
        if(col_31 < (p_1->headDim_0))
        {
            uint _S60 = _S56 + col_31;
            float device* _S61 = (&kernelContext_5)->out0_0+_S60;
            if(key_1 < _S46)
            {
                _S57 = a0_0[1U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S61 = _S57;
            *((&kernelContext_5)->out1_0+_S60) = a1_0[1U];
        }
        uint col_32 = _S45 + 16U;
        if(col_32 < (p_1->headDim_0))
        {
            uint _S62 = _S56 + col_32;
            float device* _S63 = (&kernelContext_5)->out0_0+_S62;
            if(key_1 < _S46)
            {
                _S57 = a0_0[2U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S63 = _S57;
            *((&kernelContext_5)->out1_0+_S62) = a1_0[2U];
        }
        uint col_33 = _S45 + 24U;
        if(col_33 < (p_1->headDim_0))
        {
            uint _S64 = _S56 + col_33;
            float device* _S65 = (&kernelContext_5)->out0_0+_S64;
            if(key_1 < _S46)
            {
                _S57 = a0_0[3U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S65 = _S57;
            *((&kernelContext_5)->out1_0+_S64) = a1_0[3U];
        }
        uint col_34 = _S45 + 32U;
        if(col_34 < (p_1->headDim_0))
        {
            uint _S66 = _S56 + col_34;
            float device* _S67 = (&kernelContext_5)->out0_0+_S66;
            if(key_1 < _S46)
            {
                _S57 = a0_0[4U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S67 = _S57;
            *((&kernelContext_5)->out1_0+_S66) = a1_0[4U];
        }
        uint col_35 = _S45 + 40U;
        if(col_35 < (p_1->headDim_0))
        {
            uint _S68 = _S56 + col_35;
            float device* _S69 = (&kernelContext_5)->out0_0+_S68;
            if(key_1 < _S46)
            {
                _S57 = a0_0[5U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S69 = _S57;
            *((&kernelContext_5)->out1_0+_S68) = a1_0[5U];
        }
        uint col_36 = _S45 + 48U;
        if(col_36 < (p_1->headDim_0))
        {
            uint _S70 = _S56 + col_36;
            float device* _S71 = (&kernelContext_5)->out0_0+_S70;
            if(key_1 < _S46)
            {
                _S57 = a0_0[6U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S71 = _S57;
            *((&kernelContext_5)->out1_0+_S70) = a1_0[6U];
        }
        uint col_37 = _S45 + 56U;
        if(col_37 < (p_1->headDim_0))
        {
            uint _S72 = _S56 + col_37;
            float device* _S73 = (&kernelContext_5)->out0_0+_S72;
            if(key_1 < _S46)
            {
                _S57 = a0_0[7U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S73 = _S57;
            *((&kernelContext_5)->out1_0+_S72) = a1_0[7U];
        }
        uint col_38 = _S45 + 64U;
        if(col_38 < (p_1->headDim_0))
        {
            uint _S74 = _S56 + col_38;
            float device* _S75 = (&kernelContext_5)->out0_0+_S74;
            if(key_1 < _S46)
            {
                _S57 = a0_0[8U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S75 = _S57;
            *((&kernelContext_5)->out1_0+_S74) = a1_0[8U];
        }
        uint col_39 = _S45 + 72U;
        if(col_39 < (p_1->headDim_0))
        {
            uint _S76 = _S56 + col_39;
            float device* _S77 = (&kernelContext_5)->out0_0+_S76;
            if(key_1 < _S46)
            {
                _S57 = a0_0[9U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S77 = _S57;
            *((&kernelContext_5)->out1_0+_S76) = a1_0[9U];
        }
        uint col_40 = _S45 + 80U;
        if(col_40 < (p_1->headDim_0))
        {
            uint _S78 = _S56 + col_40;
            float device* _S79 = (&kernelContext_5)->out0_0+_S78;
            if(key_1 < _S46)
            {
                _S57 = a0_0[10U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S79 = _S57;
            *((&kernelContext_5)->out1_0+_S78) = a1_0[10U];
        }
        uint col_41 = _S45 + 88U;
        if(col_41 < (p_1->headDim_0))
        {
            uint _S80 = _S56 + col_41;
            float device* _S81 = (&kernelContext_5)->out0_0+_S80;
            if(key_1 < _S46)
            {
                _S57 = a0_0[11U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S81 = _S57;
            *((&kernelContext_5)->out1_0+_S80) = a1_0[11U];
        }
        uint col_42 = _S45 + 96U;
        if(col_42 < (p_1->headDim_0))
        {
            uint _S82 = _S56 + col_42;
            float device* _S83 = (&kernelContext_5)->out0_0+_S82;
            if(key_1 < _S46)
            {
                _S57 = a0_0[12U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S83 = _S57;
            *((&kernelContext_5)->out1_0+_S82) = a1_0[12U];
        }
        uint col_43 = _S45 + 104U;
        if(col_43 < (p_1->headDim_0))
        {
            uint _S84 = _S56 + col_43;
            float device* _S85 = (&kernelContext_5)->out0_0+_S84;
            if(key_1 < _S46)
            {
                _S57 = a0_0[13U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S85 = _S57;
            *((&kernelContext_5)->out1_0+_S84) = a1_0[13U];
        }
        uint col_44 = _S45 + 112U;
        if(col_44 < (p_1->headDim_0))
        {
            uint _S86 = _S56 + col_44;
            float device* _S87 = (&kernelContext_5)->out0_0+_S86;
            if(key_1 < _S46)
            {
                _S57 = a0_0[14U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S87 = _S57;
            *((&kernelContext_5)->out1_0+_S86) = a1_0[14U];
        }
        uint col_45 = _S45 + 120U;
        if(col_45 < (p_1->headDim_0))
        {
            uint _S88 = _S56 + col_45;
            float device* _S89 = (&kernelContext_5)->out0_0+_S88;
            if(key_1 < _S46)
            {
                _S57 = a0_0[15U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S89 = _S57;
            *((&kernelContext_5)->out1_0+_S88) = a1_0[15U];
        }
        uint col_46 = _S45 + 128U;
        if(col_46 < (p_1->headDim_0))
        {
            uint _S90 = _S56 + col_46;
            float device* _S91 = (&kernelContext_5)->out0_0+_S90;
            if(key_1 < _S46)
            {
                _S57 = a0_0[16U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S91 = _S57;
            *((&kernelContext_5)->out1_0+_S90) = a1_0[16U];
        }
        uint col_47 = _S45 + 136U;
        if(col_47 < (p_1->headDim_0))
        {
            uint _S92 = _S56 + col_47;
            float device* _S93 = (&kernelContext_5)->out0_0+_S92;
            if(key_1 < _S46)
            {
                _S57 = a0_0[17U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S93 = _S57;
            *((&kernelContext_5)->out1_0+_S92) = a1_0[17U];
        }
        uint col_48 = _S45 + 144U;
        if(col_48 < (p_1->headDim_0))
        {
            uint _S94 = _S56 + col_48;
            float device* _S95 = (&kernelContext_5)->out0_0+_S94;
            if(key_1 < _S46)
            {
                _S57 = a0_0[18U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S95 = _S57;
            *((&kernelContext_5)->out1_0+_S94) = a1_0[18U];
        }
        uint col_49 = _S45 + 152U;
        if(col_49 < (p_1->headDim_0))
        {
            uint _S96 = _S56 + col_49;
            float device* _S97 = (&kernelContext_5)->out0_0+_S96;
            if(key_1 < _S46)
            {
                _S57 = a0_0[19U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S97 = _S57;
            *((&kernelContext_5)->out1_0+_S96) = a1_0[19U];
        }
        uint col_50 = _S45 + 160U;
        if(col_50 < (p_1->headDim_0))
        {
            uint _S98 = _S56 + col_50;
            float device* _S99 = (&kernelContext_5)->out0_0+_S98;
            if(key_1 < _S46)
            {
                _S57 = a0_0[20U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S99 = _S57;
            *((&kernelContext_5)->out1_0+_S98) = a1_0[20U];
        }
        uint col_51 = _S45 + 168U;
        if(col_51 < (p_1->headDim_0))
        {
            uint _S100 = _S56 + col_51;
            float device* _S101 = (&kernelContext_5)->out0_0+_S100;
            if(key_1 < _S46)
            {
                _S57 = a0_0[21U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S101 = _S57;
            *((&kernelContext_5)->out1_0+_S100) = a1_0[21U];
        }
        uint col_52 = _S45 + 176U;
        if(col_52 < (p_1->headDim_0))
        {
            uint _S102 = _S56 + col_52;
            float device* _S103 = (&kernelContext_5)->out0_0+_S102;
            if(key_1 < _S46)
            {
                _S57 = a0_0[22U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S103 = _S57;
            *((&kernelContext_5)->out1_0+_S102) = a1_0[22U];
        }
        uint col_53 = _S45 + 184U;
        if(col_53 < (p_1->headDim_0))
        {
            uint _S104 = _S56 + col_53;
            float device* _S105 = (&kernelContext_5)->out0_0+_S104;
            if(key_1 < _S46)
            {
                _S57 = a0_0[23U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S105 = _S57;
            *((&kernelContext_5)->out1_0+_S104) = a1_0[23U];
        }
        uint col_54 = _S45 + 192U;
        if(col_54 < (p_1->headDim_0))
        {
            uint _S106 = _S56 + col_54;
            float device* _S107 = (&kernelContext_5)->out0_0+_S106;
            if(key_1 < _S46)
            {
                _S57 = a0_0[24U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S107 = _S57;
            *((&kernelContext_5)->out1_0+_S106) = a1_0[24U];
        }
        uint col_55 = _S45 + 200U;
        if(col_55 < (p_1->headDim_0))
        {
            uint _S108 = _S56 + col_55;
            float device* _S109 = (&kernelContext_5)->out0_0+_S108;
            if(key_1 < _S46)
            {
                _S57 = a0_0[25U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S109 = _S57;
            *((&kernelContext_5)->out1_0+_S108) = a1_0[25U];
        }
        uint col_56 = _S45 + 208U;
        if(col_56 < (p_1->headDim_0))
        {
            uint _S110 = _S56 + col_56;
            float device* _S111 = (&kernelContext_5)->out0_0+_S110;
            if(key_1 < _S46)
            {
                _S57 = a0_0[26U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S111 = _S57;
            *((&kernelContext_5)->out1_0+_S110) = a1_0[26U];
        }
        uint col_57 = _S45 + 216U;
        if(col_57 < (p_1->headDim_0))
        {
            uint _S112 = _S56 + col_57;
            float device* _S113 = (&kernelContext_5)->out0_0+_S112;
            if(key_1 < _S46)
            {
                _S57 = a0_0[27U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S113 = _S57;
            *((&kernelContext_5)->out1_0+_S112) = a1_0[27U];
        }
        uint col_58 = _S45 + 224U;
        if(col_58 < (p_1->headDim_0))
        {
            uint _S114 = _S56 + col_58;
            float device* _S115 = (&kernelContext_5)->out0_0+_S114;
            if(key_1 < _S46)
            {
                _S57 = a0_0[28U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S115 = _S57;
            *((&kernelContext_5)->out1_0+_S114) = a1_0[28U];
        }
        uint col_59 = _S45 + 232U;
        if(col_59 < (p_1->headDim_0))
        {
            uint _S116 = _S56 + col_59;
            float device* _S117 = (&kernelContext_5)->out0_0+_S116;
            if(key_1 < _S46)
            {
                _S57 = a0_0[29U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S117 = _S57;
            *((&kernelContext_5)->out1_0+_S116) = a1_0[29U];
        }
        uint col_60 = _S45 + 240U;
        if(col_60 < (p_1->headDim_0))
        {
            uint _S118 = _S56 + col_60;
            float device* _S119 = (&kernelContext_5)->out0_0+_S118;
            if(key_1 < _S46)
            {
                _S57 = a0_0[30U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S119 = _S57;
            *((&kernelContext_5)->out1_0+_S118) = a1_0[30U];
        }
        uint col_61 = _S45 + 248U;
        if(col_61 < (p_1->headDim_0))
        {
            uint _S120 = _S56 + col_61;
            float device* _S121 = (&kernelContext_5)->out0_0+_S120;
            if(key_1 < _S46)
            {
                _S57 = a0_0[31U] * (&kernelContext_5)->p_0->scale_0;
            }
            else
            {
                _S57 = 0.0;
            }
            *_S121 = _S57;
            *((&kernelContext_5)->out1_0+_S120) = a1_0[31U];
        }
    }
    return;
}


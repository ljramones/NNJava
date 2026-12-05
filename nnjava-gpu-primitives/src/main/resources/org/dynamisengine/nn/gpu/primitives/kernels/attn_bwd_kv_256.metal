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
    uint device* q_0;
    float device* lse_0;
    uint device* v_0;
    float device* dO_0;
    float device* out0_0;
    float device* out1_0;
    array<uint, int(2064)> threadgroup* ks_0;
    array<uint, int(1032)> threadgroup* qs_0;
    array<uint, int(8)> threadgroup* outputGradientRow_0;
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
        uint _S5;
        if(ok_0)
        {
            _S5 = *(kernelContext_1->k_0+at_0);
        }
        else
        {
            _S5 = 0U;
        }
        (*kernelContext_1->ks_0)[kk_0 * 129U + pr_0] = _S5;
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
    uint _S6 = kernelContext_2->p_0->heads_0 * kernelContext_2->p_0->queries_0;
    uint _S7 = row_0 / kernelContext_2->p_0->queries_0;
    uint _S8 = _S7 / kernelContext_2->p_0->lengthGroup_0;
    return *(kernelContext_2->dD_0+(_S6 + _S8));
}

void loadRows_0(uint t_1, uint base_0, uint r0_0, uint rows_0, uint d2_1, KernelContext_0 thread* kernelContext_3)
{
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
        bool _S9;
        if(r_0 < rows_0)
        {
            _S9 = pr_1 < d2_1;
        }
        else
        {
            _S9 = false;
        }
        bool ok_1;
        if(_S9)
        {
            uint _S10 = validKeys_0(base_0 + r_0, kernelContext_3);
            ok_1 = _S10 != 0U;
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
        e_1 = e_1 + 128U;
    }
    if(t_1 < 8U)
    {
        uint r_1 = r0_0 + t_1;
        if(r_1 < rows_0)
        {
            uint _S11 = validKeys_0(base_0 + r_1, kernelContext_3);
            end_2 = _S11;
        }
        else
        {
            end_2 = 0U;
        }
        if(end_2 != 0U)
        {
            e_1 = base_0 + r_1;
        }
        else
        {
            e_1 = 4294967295U;
        }
        (*kernelContext_3->outputGradientRow_0)[t_1] = e_1;
        if((kernelContext_3->p_0->causal_0) != 0U)
        {
            uint _S12 = r_1 % kernelContext_3->p_0->queries_0;
            end_2 = min(end_2, _S12 + (kernelContext_3->p_0->keys_0 - kernelContext_3->p_0->queries_0) + 1U);
        }
        (*kernelContext_3->qs_0)[t_1 * 129U + 128U] = end_2;
        bool _S13 = end_2 != 0U;
        float _S14;
        if(_S13)
        {
            _S14 = *(kernelContext_3->lse_0+(base_0 + r_1));
        }
        else
        {
            _S14 = 0.0;
        }
        (*kernelContext_3->ls_0)[t_1] = _S14;
        if(_S13)
        {
            _S14 = (as_type<float>((*(kernelContext_3->dD_0+(base_0 + r_1)))));
        }
        else
        {
            _S14 = 0.0;
        }
        (*kernelContext_3->ds_0)[t_1] = _S14;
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

void pairs_0(uint t_2, uint kvHead_1, uint k0_1, uint d2_2, uint keyEnd_0, KernelContext_0 thread* kernelContext_5)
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
        uint vw_0;
        if(p0_0 < d2_2)
        {
            uint qw_0 = (*kernelContext_5->qs_0)[ii_0[0U] * 129U + p0_0];
            uint kw_0 = (*kernelContext_5->ks_0)[kv_0[0U] * 129U + p0_0];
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
            uint _S17 = 2U * p0_0;
            float _S18 = outputGradient_0(ii_0[0U], _S17, kernelContext_5);
            float _S19 = dp_0[0U] + _S18 * attnLo_0(vw_0);
            float _S20 = outputGradient_0(ii_0[0U], _S17 + 1U, kernelContext_5);
            dp_0[0U] = _S19 + _S20 * attnHi_0(vw_0);
        }
        uint pr_2 = p0_0 + 1U;
        if(pr_2 < d2_2)
        {
            uint qw_1 = (*kernelContext_5->qs_0)[ii_0[0U] * 129U + pr_2];
            uint kw_1 = (*kernelContext_5->ks_0)[kv_0[0U] * 129U + pr_2];
            uint key_2 = k0_1 + kv_0[0U];
            if(key_2 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_2) * d2_2 + pr_2));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_1), attnHi_0(kw_1), fma(attnLo_0(qw_1), attnLo_0(kw_1), sv_0[0U]));
            uint _S21 = 2U * pr_2;
            float _S22 = outputGradient_0(ii_0[0U], _S21, kernelContext_5);
            float _S23 = dp_0[0U] + _S22 * attnLo_0(vw_0);
            float _S24 = outputGradient_0(ii_0[0U], _S21 + 1U, kernelContext_5);
            dp_0[0U] = _S23 + _S24 * attnHi_0(vw_0);
        }
        uint pr_3 = p0_0 + 2U;
        if(pr_3 < d2_2)
        {
            uint qw_2 = (*kernelContext_5->qs_0)[ii_0[0U] * 129U + pr_3];
            uint kw_2 = (*kernelContext_5->ks_0)[kv_0[0U] * 129U + pr_3];
            uint key_3 = k0_1 + kv_0[0U];
            if(key_3 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_3) * d2_2 + pr_3));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_2), attnHi_0(kw_2), fma(attnLo_0(qw_2), attnLo_0(kw_2), sv_0[0U]));
            uint _S25 = 2U * pr_3;
            float _S26 = outputGradient_0(ii_0[0U], _S25, kernelContext_5);
            float _S27 = dp_0[0U] + _S26 * attnLo_0(vw_0);
            float _S28 = outputGradient_0(ii_0[0U], _S25 + 1U, kernelContext_5);
            dp_0[0U] = _S27 + _S28 * attnHi_0(vw_0);
        }
        uint pr_4 = p0_0 + 3U;
        if(pr_4 < d2_2)
        {
            uint qw_3 = (*kernelContext_5->qs_0)[ii_0[0U] * 129U + pr_4];
            uint kw_3 = (*kernelContext_5->ks_0)[kv_0[0U] * 129U + pr_4];
            uint key_4 = k0_1 + kv_0[0U];
            if(key_4 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_4) * d2_2 + pr_4));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_3), attnHi_0(kw_3), fma(attnLo_0(qw_3), attnLo_0(kw_3), sv_0[0U]));
            uint _S29 = 2U * pr_4;
            float _S30 = outputGradient_0(ii_0[0U], _S29, kernelContext_5);
            float _S31 = dp_0[0U] + _S30 * attnLo_0(vw_0);
            float _S32 = outputGradient_0(ii_0[0U], _S29 + 1U, kernelContext_5);
            dp_0[0U] = _S31 + _S32 * attnHi_0(vw_0);
        }
        uint pr_5 = p0_0 + 4U;
        if(pr_5 < d2_2)
        {
            uint qw_4 = (*kernelContext_5->qs_0)[ii_0[0U] * 129U + pr_5];
            uint kw_4 = (*kernelContext_5->ks_0)[kv_0[0U] * 129U + pr_5];
            uint key_5 = k0_1 + kv_0[0U];
            if(key_5 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_5) * d2_2 + pr_5));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_4), attnHi_0(kw_4), fma(attnLo_0(qw_4), attnLo_0(kw_4), sv_0[0U]));
            uint _S33 = 2U * pr_5;
            float _S34 = outputGradient_0(ii_0[0U], _S33, kernelContext_5);
            float _S35 = dp_0[0U] + _S34 * attnLo_0(vw_0);
            float _S36 = outputGradient_0(ii_0[0U], _S33 + 1U, kernelContext_5);
            dp_0[0U] = _S35 + _S36 * attnHi_0(vw_0);
        }
        uint pr_6 = p0_0 + 5U;
        if(pr_6 < d2_2)
        {
            uint qw_5 = (*kernelContext_5->qs_0)[ii_0[0U] * 129U + pr_6];
            uint kw_5 = (*kernelContext_5->ks_0)[kv_0[0U] * 129U + pr_6];
            uint key_6 = k0_1 + kv_0[0U];
            if(key_6 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_6) * d2_2 + pr_6));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_5), attnHi_0(kw_5), fma(attnLo_0(qw_5), attnLo_0(kw_5), sv_0[0U]));
            uint _S37 = 2U * pr_6;
            float _S38 = outputGradient_0(ii_0[0U], _S37, kernelContext_5);
            float _S39 = dp_0[0U] + _S38 * attnLo_0(vw_0);
            float _S40 = outputGradient_0(ii_0[0U], _S37 + 1U, kernelContext_5);
            dp_0[0U] = _S39 + _S40 * attnHi_0(vw_0);
        }
        uint pr_7 = p0_0 + 6U;
        if(pr_7 < d2_2)
        {
            uint qw_6 = (*kernelContext_5->qs_0)[ii_0[0U] * 129U + pr_7];
            uint kw_6 = (*kernelContext_5->ks_0)[kv_0[0U] * 129U + pr_7];
            uint key_7 = k0_1 + kv_0[0U];
            if(key_7 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_7) * d2_2 + pr_7));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_6), attnHi_0(kw_6), fma(attnLo_0(qw_6), attnLo_0(kw_6), sv_0[0U]));
            uint _S41 = 2U * pr_7;
            float _S42 = outputGradient_0(ii_0[0U], _S41, kernelContext_5);
            float _S43 = dp_0[0U] + _S42 * attnLo_0(vw_0);
            float _S44 = outputGradient_0(ii_0[0U], _S41 + 1U, kernelContext_5);
            dp_0[0U] = _S43 + _S44 * attnHi_0(vw_0);
        }
        uint pr_8 = p0_0 + 7U;
        if(pr_8 < d2_2)
        {
            uint qw_7 = (*kernelContext_5->qs_0)[ii_0[0U] * 129U + pr_8];
            uint kw_7 = (*kernelContext_5->ks_0)[kv_0[0U] * 129U + pr_8];
            uint key_8 = k0_1 + kv_0[0U];
            if(key_8 < keyEnd_0)
            {
                vw_0 = *(kernelContext_5->v_0+((kvHead_1 * kernelContext_5->p_0->cacheKeys_0 + key_8) * d2_2 + pr_8));
            }
            else
            {
                vw_0 = 0U;
            }
            sv_0[0U] = fma(attnHi_0(qw_7), attnHi_0(kw_7), fma(attnLo_0(qw_7), attnLo_0(kw_7), sv_0[0U]));
            uint _S45 = 2U * pr_8;
            float _S46 = outputGradient_0(ii_0[0U], _S45, kernelContext_5);
            float _S47 = dp_0[0U] + _S46 * attnLo_0(vw_0);
            float _S48 = outputGradient_0(ii_0[0U], _S45 + 1U, kernelContext_5);
            dp_0[0U] = _S47 + _S48 * attnHi_0(vw_0);
        }
        p0_0 = p0_0 + 8U;
    }
    uint i_1 = ii_0[0U];
    uint kk_1 = kv_0[0U];
    bool live_0 = (k0_1 + kv_0[0U]) < (*kernelContext_5->qs_0)[ii_0[0U] * 129U + 128U];
    float pv_0;
    if(live_0)
    {
        pv_0 = exp(sv_0[0U] * kernelContext_5->p_0->scale_0 - (*kernelContext_5->ls_0)[i_1]);
    }
    else
    {
        pv_0 = 0.0;
    }
    uint _S49 = i_1 * 16U + kk_1;
    (*kernelContext_5->ps_0)[_S49] = pv_0;
    if(live_0)
    {
        pv_0 = pv_0 * (dp_0[0U] - (*kernelContext_5->ds_0)[i_1]);
    }
    else
    {
        pv_0 = 0.0;
    }
    (*kernelContext_5->dss_0)[_S49] = pv_0;
    return;
}

float half2At_0(uint w_2, uint c_0)
{
    float _S50;
    if((c_0 & 1U) == 0U)
    {
        _S50 = attnLo_0(w_2);
    }
    else
    {
        _S50 = attnHi_0(w_2);
    }
    return _S50;
}

[[kernel]] void attn_bwd_kv_256(uint3 group_0 [[threadgroup_position_in_grid]], uint3 local_0 [[thread_position_in_threadgroup]], AttnBwdParams_0 constant* p_1 [[buffer(8)]], uint device* dD_1 [[buffer(5)]], uint device* k_1 [[buffer(1)]], uint device* q_1 [[buffer(0)]], float device* lse_1 [[buffer(4)]], uint device* v_1 [[buffer(2)]], float device* dO_1 [[buffer(3)]], float device* out0_1 [[buffer(6)]], float device* out1_1 [[buffer(7)]])
{
    thread KernelContext_0 kernelContext_6;
    (&kernelContext_6)->p_0 = p_1;
    (&kernelContext_6)->dD_0 = dD_1;
    (&kernelContext_6)->k_0 = k_1;
    (&kernelContext_6)->q_0 = q_1;
    (&kernelContext_6)->lse_0 = lse_1;
    (&kernelContext_6)->v_0 = v_1;
    (&kernelContext_6)->dO_0 = dO_1;
    (&kernelContext_6)->out0_0 = out0_1;
    (&kernelContext_6)->out1_0 = out1_1;
    threadgroup array<uint, int(2064)> ks_1;
    (&kernelContext_6)->ks_0 = &ks_1;
    threadgroup array<uint, int(1032)> qs_1;
    (&kernelContext_6)->qs_0 = &qs_1;
    threadgroup array<uint, int(8)> outputGradientRow_1;
    (&kernelContext_6)->outputGradientRow_0 = &outputGradientRow_1;
    threadgroup array<float, int(8)> ls_1;
    (&kernelContext_6)->ls_0 = &ls_1;
    threadgroup array<float, int(8)> ds_1;
    (&kernelContext_6)->ds_0 = &ds_1;
    threadgroup array<float, int(128)> ps_1;
    (&kernelContext_6)->ps_0 = &ps_1;
    threadgroup array<float, int(128)> dss_1;
    (&kernelContext_6)->dss_0 = &dss_1;
    uint t_3 = local_0.x;
    uint kvHead_2 = group_0.y;
    uint d2_3 = p_1->headDim_0 / 2U;
    uint hpk_0 = p_1->heads_0 / p_1->kvHeads_0;
    uint rows_1 = hpk_0 * (&kernelContext_6)->p_0->queries_0;
    uint _S51 = kvHead_2 * rows_1;
    uint _S52 = (&kernelContext_6)->p_0->keys_0 - (&kernelContext_6)->p_0->queries_0;
    uint owner_0 = t_3 / 8U;
    uint _S53 = t_3 % 8U;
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
    uint _S54 = maxValidKeys_0(kvHead_2 * hpk_0, (kvHead_2 + 1U) * hpk_0 - 1U, &kernelContext_6);
    loadKeys_0(t_3, kvHead_2, k0_2, d2_3, _S54, &kernelContext_6);
    uint r0_1 = 0U;
    for(;;)
    {
        bool _S55;
        if(r0_1 < rows_1)
        {
            _S55 = k0_2 < _S54;
        }
        else
        {
            _S55 = false;
        }
        if(_S55)
        {
        }
        else
        {
            break;
        }
        uint i_2;
        if(((&kernelContext_6)->p_0->causal_0) != 0U)
        {
            uint rLast_0 = min(r0_1 + 8U, rows_1) - 1U;
            uint _S56 = r0_1 / (&kernelContext_6)->p_0->queries_0;
            uint _S57 = rLast_0 / (&kernelContext_6)->p_0->queries_0;
            if(_S56 != _S57)
            {
                i_2 = (&kernelContext_6)->p_0->queries_0 - 1U;
            }
            else
            {
                uint _S58 = rLast_0 % (&kernelContext_6)->p_0->queries_0;
                i_2 = _S58;
            }
            if((i_2 + _S52) < k0_2)
            {
                r0_1 = r0_1 + 8U;
                continue;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loadRows_0(t_3, _S51, r0_1, rows_1, d2_3, &kernelContext_6);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pairs_0(t_3, kvHead_2, k0_2, d2_3, _S54, &kernelContext_6);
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
            uint _S59 = i_2 * 16U + owner_0;
            float _S60 = (*(&kernelContext_6)->ps_0)[_S59];
            float _S61 = (*(&kernelContext_6)->dss_0)[_S59];
            float _S62 = outputGradient_0(i_2, _S53, &kernelContext_6);
            a1_0[0U] = a1_0[0U] + _S60 * _S62;
            uint _S63 = i_2 * 129U;
            a0_0[0U] = a0_0[0U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + _S53 / 2U], _S53);
            uint col_1 = _S53 + 8U;
            float _S64 = outputGradient_0(i_2, col_1, &kernelContext_6);
            a1_0[1U] = a1_0[1U] + _S60 * _S64;
            a0_0[1U] = a0_0[1U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_1 / 2U], col_1);
            uint col_2 = _S53 + 16U;
            float _S65 = outputGradient_0(i_2, col_2, &kernelContext_6);
            a1_0[2U] = a1_0[2U] + _S60 * _S65;
            a0_0[2U] = a0_0[2U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_2 / 2U], col_2);
            uint col_3 = _S53 + 24U;
            float _S66 = outputGradient_0(i_2, col_3, &kernelContext_6);
            a1_0[3U] = a1_0[3U] + _S60 * _S66;
            a0_0[3U] = a0_0[3U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_3 / 2U], col_3);
            uint col_4 = _S53 + 32U;
            float _S67 = outputGradient_0(i_2, col_4, &kernelContext_6);
            a1_0[4U] = a1_0[4U] + _S60 * _S67;
            a0_0[4U] = a0_0[4U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_4 / 2U], col_4);
            uint col_5 = _S53 + 40U;
            float _S68 = outputGradient_0(i_2, col_5, &kernelContext_6);
            a1_0[5U] = a1_0[5U] + _S60 * _S68;
            a0_0[5U] = a0_0[5U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_5 / 2U], col_5);
            uint col_6 = _S53 + 48U;
            float _S69 = outputGradient_0(i_2, col_6, &kernelContext_6);
            a1_0[6U] = a1_0[6U] + _S60 * _S69;
            a0_0[6U] = a0_0[6U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_6 / 2U], col_6);
            uint col_7 = _S53 + 56U;
            float _S70 = outputGradient_0(i_2, col_7, &kernelContext_6);
            a1_0[7U] = a1_0[7U] + _S60 * _S70;
            a0_0[7U] = a0_0[7U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_7 / 2U], col_7);
            uint col_8 = _S53 + 64U;
            float _S71 = outputGradient_0(i_2, col_8, &kernelContext_6);
            a1_0[8U] = a1_0[8U] + _S60 * _S71;
            a0_0[8U] = a0_0[8U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_8 / 2U], col_8);
            uint col_9 = _S53 + 72U;
            float _S72 = outputGradient_0(i_2, col_9, &kernelContext_6);
            a1_0[9U] = a1_0[9U] + _S60 * _S72;
            a0_0[9U] = a0_0[9U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_9 / 2U], col_9);
            uint col_10 = _S53 + 80U;
            float _S73 = outputGradient_0(i_2, col_10, &kernelContext_6);
            a1_0[10U] = a1_0[10U] + _S60 * _S73;
            a0_0[10U] = a0_0[10U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_10 / 2U], col_10);
            uint col_11 = _S53 + 88U;
            float _S74 = outputGradient_0(i_2, col_11, &kernelContext_6);
            a1_0[11U] = a1_0[11U] + _S60 * _S74;
            a0_0[11U] = a0_0[11U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_11 / 2U], col_11);
            uint col_12 = _S53 + 96U;
            float _S75 = outputGradient_0(i_2, col_12, &kernelContext_6);
            a1_0[12U] = a1_0[12U] + _S60 * _S75;
            a0_0[12U] = a0_0[12U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_12 / 2U], col_12);
            uint col_13 = _S53 + 104U;
            float _S76 = outputGradient_0(i_2, col_13, &kernelContext_6);
            a1_0[13U] = a1_0[13U] + _S60 * _S76;
            a0_0[13U] = a0_0[13U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_13 / 2U], col_13);
            uint col_14 = _S53 + 112U;
            float _S77 = outputGradient_0(i_2, col_14, &kernelContext_6);
            a1_0[14U] = a1_0[14U] + _S60 * _S77;
            a0_0[14U] = a0_0[14U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_14 / 2U], col_14);
            uint col_15 = _S53 + 120U;
            float _S78 = outputGradient_0(i_2, col_15, &kernelContext_6);
            a1_0[15U] = a1_0[15U] + _S60 * _S78;
            a0_0[15U] = a0_0[15U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_15 / 2U], col_15);
            uint col_16 = _S53 + 128U;
            float _S79 = outputGradient_0(i_2, col_16, &kernelContext_6);
            a1_0[16U] = a1_0[16U] + _S60 * _S79;
            a0_0[16U] = a0_0[16U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_16 / 2U], col_16);
            uint col_17 = _S53 + 136U;
            float _S80 = outputGradient_0(i_2, col_17, &kernelContext_6);
            a1_0[17U] = a1_0[17U] + _S60 * _S80;
            a0_0[17U] = a0_0[17U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_17 / 2U], col_17);
            uint col_18 = _S53 + 144U;
            float _S81 = outputGradient_0(i_2, col_18, &kernelContext_6);
            a1_0[18U] = a1_0[18U] + _S60 * _S81;
            a0_0[18U] = a0_0[18U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_18 / 2U], col_18);
            uint col_19 = _S53 + 152U;
            float _S82 = outputGradient_0(i_2, col_19, &kernelContext_6);
            a1_0[19U] = a1_0[19U] + _S60 * _S82;
            a0_0[19U] = a0_0[19U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_19 / 2U], col_19);
            uint col_20 = _S53 + 160U;
            float _S83 = outputGradient_0(i_2, col_20, &kernelContext_6);
            a1_0[20U] = a1_0[20U] + _S60 * _S83;
            a0_0[20U] = a0_0[20U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_20 / 2U], col_20);
            uint col_21 = _S53 + 168U;
            float _S84 = outputGradient_0(i_2, col_21, &kernelContext_6);
            a1_0[21U] = a1_0[21U] + _S60 * _S84;
            a0_0[21U] = a0_0[21U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_21 / 2U], col_21);
            uint col_22 = _S53 + 176U;
            float _S85 = outputGradient_0(i_2, col_22, &kernelContext_6);
            a1_0[22U] = a1_0[22U] + _S60 * _S85;
            a0_0[22U] = a0_0[22U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_22 / 2U], col_22);
            uint col_23 = _S53 + 184U;
            float _S86 = outputGradient_0(i_2, col_23, &kernelContext_6);
            a1_0[23U] = a1_0[23U] + _S60 * _S86;
            a0_0[23U] = a0_0[23U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_23 / 2U], col_23);
            uint col_24 = _S53 + 192U;
            float _S87 = outputGradient_0(i_2, col_24, &kernelContext_6);
            a1_0[24U] = a1_0[24U] + _S60 * _S87;
            a0_0[24U] = a0_0[24U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_24 / 2U], col_24);
            uint col_25 = _S53 + 200U;
            float _S88 = outputGradient_0(i_2, col_25, &kernelContext_6);
            a1_0[25U] = a1_0[25U] + _S60 * _S88;
            a0_0[25U] = a0_0[25U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_25 / 2U], col_25);
            uint col_26 = _S53 + 208U;
            float _S89 = outputGradient_0(i_2, col_26, &kernelContext_6);
            a1_0[26U] = a1_0[26U] + _S60 * _S89;
            a0_0[26U] = a0_0[26U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_26 / 2U], col_26);
            uint col_27 = _S53 + 216U;
            float _S90 = outputGradient_0(i_2, col_27, &kernelContext_6);
            a1_0[27U] = a1_0[27U] + _S60 * _S90;
            a0_0[27U] = a0_0[27U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_27 / 2U], col_27);
            uint col_28 = _S53 + 224U;
            float _S91 = outputGradient_0(i_2, col_28, &kernelContext_6);
            a1_0[28U] = a1_0[28U] + _S60 * _S91;
            a0_0[28U] = a0_0[28U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_28 / 2U], col_28);
            uint col_29 = _S53 + 232U;
            float _S92 = outputGradient_0(i_2, col_29, &kernelContext_6);
            a1_0[29U] = a1_0[29U] + _S60 * _S92;
            a0_0[29U] = a0_0[29U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_29 / 2U], col_29);
            uint col_30 = _S53 + 240U;
            float _S93 = outputGradient_0(i_2, col_30, &kernelContext_6);
            a1_0[30U] = a1_0[30U] + _S60 * _S93;
            a0_0[30U] = a0_0[30U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_30 / 2U], col_30);
            uint col_31 = _S53 + 248U;
            float _S94 = outputGradient_0(i_2, col_31, &kernelContext_6);
            a1_0[31U] = a1_0[31U] + _S60 * _S94;
            a0_0[31U] = a0_0[31U] + _S61 * half2At_0((*(&kernelContext_6)->qs_0)[_S63 + col_31 / 2U], col_31);
            i_2 = i_2 + 1U;
        }
        r0_1 = r0_1 + 8U;
    }
    uint key_9 = k0_2 + owner_0;
    if(key_9 < ((&kernelContext_6)->p_0->keys_0))
    {
        uint _S95 = (kvHead_2 * (&kernelContext_6)->p_0->cacheKeys_0 + key_9) * p_1->headDim_0;
        float _S96;
        if(_S53 < (p_1->headDim_0))
        {
            uint _S97 = _S95 + _S53;
            float device* _S98 = (&kernelContext_6)->out0_0+_S97;
            if(key_9 < _S54)
            {
                _S96 = a0_0[0U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S98 = _S96;
            *((&kernelContext_6)->out1_0+_S97) = a1_0[0U];
        }
        uint col_32 = _S53 + 8U;
        if(col_32 < (p_1->headDim_0))
        {
            uint _S99 = _S95 + col_32;
            float device* _S100 = (&kernelContext_6)->out0_0+_S99;
            if(key_9 < _S54)
            {
                _S96 = a0_0[1U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S100 = _S96;
            *((&kernelContext_6)->out1_0+_S99) = a1_0[1U];
        }
        uint col_33 = _S53 + 16U;
        if(col_33 < (p_1->headDim_0))
        {
            uint _S101 = _S95 + col_33;
            float device* _S102 = (&kernelContext_6)->out0_0+_S101;
            if(key_9 < _S54)
            {
                _S96 = a0_0[2U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S102 = _S96;
            *((&kernelContext_6)->out1_0+_S101) = a1_0[2U];
        }
        uint col_34 = _S53 + 24U;
        if(col_34 < (p_1->headDim_0))
        {
            uint _S103 = _S95 + col_34;
            float device* _S104 = (&kernelContext_6)->out0_0+_S103;
            if(key_9 < _S54)
            {
                _S96 = a0_0[3U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S104 = _S96;
            *((&kernelContext_6)->out1_0+_S103) = a1_0[3U];
        }
        uint col_35 = _S53 + 32U;
        if(col_35 < (p_1->headDim_0))
        {
            uint _S105 = _S95 + col_35;
            float device* _S106 = (&kernelContext_6)->out0_0+_S105;
            if(key_9 < _S54)
            {
                _S96 = a0_0[4U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S106 = _S96;
            *((&kernelContext_6)->out1_0+_S105) = a1_0[4U];
        }
        uint col_36 = _S53 + 40U;
        if(col_36 < (p_1->headDim_0))
        {
            uint _S107 = _S95 + col_36;
            float device* _S108 = (&kernelContext_6)->out0_0+_S107;
            if(key_9 < _S54)
            {
                _S96 = a0_0[5U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S108 = _S96;
            *((&kernelContext_6)->out1_0+_S107) = a1_0[5U];
        }
        uint col_37 = _S53 + 48U;
        if(col_37 < (p_1->headDim_0))
        {
            uint _S109 = _S95 + col_37;
            float device* _S110 = (&kernelContext_6)->out0_0+_S109;
            if(key_9 < _S54)
            {
                _S96 = a0_0[6U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S110 = _S96;
            *((&kernelContext_6)->out1_0+_S109) = a1_0[6U];
        }
        uint col_38 = _S53 + 56U;
        if(col_38 < (p_1->headDim_0))
        {
            uint _S111 = _S95 + col_38;
            float device* _S112 = (&kernelContext_6)->out0_0+_S111;
            if(key_9 < _S54)
            {
                _S96 = a0_0[7U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S112 = _S96;
            *((&kernelContext_6)->out1_0+_S111) = a1_0[7U];
        }
        uint col_39 = _S53 + 64U;
        if(col_39 < (p_1->headDim_0))
        {
            uint _S113 = _S95 + col_39;
            float device* _S114 = (&kernelContext_6)->out0_0+_S113;
            if(key_9 < _S54)
            {
                _S96 = a0_0[8U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S114 = _S96;
            *((&kernelContext_6)->out1_0+_S113) = a1_0[8U];
        }
        uint col_40 = _S53 + 72U;
        if(col_40 < (p_1->headDim_0))
        {
            uint _S115 = _S95 + col_40;
            float device* _S116 = (&kernelContext_6)->out0_0+_S115;
            if(key_9 < _S54)
            {
                _S96 = a0_0[9U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S116 = _S96;
            *((&kernelContext_6)->out1_0+_S115) = a1_0[9U];
        }
        uint col_41 = _S53 + 80U;
        if(col_41 < (p_1->headDim_0))
        {
            uint _S117 = _S95 + col_41;
            float device* _S118 = (&kernelContext_6)->out0_0+_S117;
            if(key_9 < _S54)
            {
                _S96 = a0_0[10U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S118 = _S96;
            *((&kernelContext_6)->out1_0+_S117) = a1_0[10U];
        }
        uint col_42 = _S53 + 88U;
        if(col_42 < (p_1->headDim_0))
        {
            uint _S119 = _S95 + col_42;
            float device* _S120 = (&kernelContext_6)->out0_0+_S119;
            if(key_9 < _S54)
            {
                _S96 = a0_0[11U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S120 = _S96;
            *((&kernelContext_6)->out1_0+_S119) = a1_0[11U];
        }
        uint col_43 = _S53 + 96U;
        if(col_43 < (p_1->headDim_0))
        {
            uint _S121 = _S95 + col_43;
            float device* _S122 = (&kernelContext_6)->out0_0+_S121;
            if(key_9 < _S54)
            {
                _S96 = a0_0[12U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S122 = _S96;
            *((&kernelContext_6)->out1_0+_S121) = a1_0[12U];
        }
        uint col_44 = _S53 + 104U;
        if(col_44 < (p_1->headDim_0))
        {
            uint _S123 = _S95 + col_44;
            float device* _S124 = (&kernelContext_6)->out0_0+_S123;
            if(key_9 < _S54)
            {
                _S96 = a0_0[13U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S124 = _S96;
            *((&kernelContext_6)->out1_0+_S123) = a1_0[13U];
        }
        uint col_45 = _S53 + 112U;
        if(col_45 < (p_1->headDim_0))
        {
            uint _S125 = _S95 + col_45;
            float device* _S126 = (&kernelContext_6)->out0_0+_S125;
            if(key_9 < _S54)
            {
                _S96 = a0_0[14U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S126 = _S96;
            *((&kernelContext_6)->out1_0+_S125) = a1_0[14U];
        }
        uint col_46 = _S53 + 120U;
        if(col_46 < (p_1->headDim_0))
        {
            uint _S127 = _S95 + col_46;
            float device* _S128 = (&kernelContext_6)->out0_0+_S127;
            if(key_9 < _S54)
            {
                _S96 = a0_0[15U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S128 = _S96;
            *((&kernelContext_6)->out1_0+_S127) = a1_0[15U];
        }
        uint col_47 = _S53 + 128U;
        if(col_47 < (p_1->headDim_0))
        {
            uint _S129 = _S95 + col_47;
            float device* _S130 = (&kernelContext_6)->out0_0+_S129;
            if(key_9 < _S54)
            {
                _S96 = a0_0[16U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S130 = _S96;
            *((&kernelContext_6)->out1_0+_S129) = a1_0[16U];
        }
        uint col_48 = _S53 + 136U;
        if(col_48 < (p_1->headDim_0))
        {
            uint _S131 = _S95 + col_48;
            float device* _S132 = (&kernelContext_6)->out0_0+_S131;
            if(key_9 < _S54)
            {
                _S96 = a0_0[17U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S132 = _S96;
            *((&kernelContext_6)->out1_0+_S131) = a1_0[17U];
        }
        uint col_49 = _S53 + 144U;
        if(col_49 < (p_1->headDim_0))
        {
            uint _S133 = _S95 + col_49;
            float device* _S134 = (&kernelContext_6)->out0_0+_S133;
            if(key_9 < _S54)
            {
                _S96 = a0_0[18U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S134 = _S96;
            *((&kernelContext_6)->out1_0+_S133) = a1_0[18U];
        }
        uint col_50 = _S53 + 152U;
        if(col_50 < (p_1->headDim_0))
        {
            uint _S135 = _S95 + col_50;
            float device* _S136 = (&kernelContext_6)->out0_0+_S135;
            if(key_9 < _S54)
            {
                _S96 = a0_0[19U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S136 = _S96;
            *((&kernelContext_6)->out1_0+_S135) = a1_0[19U];
        }
        uint col_51 = _S53 + 160U;
        if(col_51 < (p_1->headDim_0))
        {
            uint _S137 = _S95 + col_51;
            float device* _S138 = (&kernelContext_6)->out0_0+_S137;
            if(key_9 < _S54)
            {
                _S96 = a0_0[20U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S138 = _S96;
            *((&kernelContext_6)->out1_0+_S137) = a1_0[20U];
        }
        uint col_52 = _S53 + 168U;
        if(col_52 < (p_1->headDim_0))
        {
            uint _S139 = _S95 + col_52;
            float device* _S140 = (&kernelContext_6)->out0_0+_S139;
            if(key_9 < _S54)
            {
                _S96 = a0_0[21U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S140 = _S96;
            *((&kernelContext_6)->out1_0+_S139) = a1_0[21U];
        }
        uint col_53 = _S53 + 176U;
        if(col_53 < (p_1->headDim_0))
        {
            uint _S141 = _S95 + col_53;
            float device* _S142 = (&kernelContext_6)->out0_0+_S141;
            if(key_9 < _S54)
            {
                _S96 = a0_0[22U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S142 = _S96;
            *((&kernelContext_6)->out1_0+_S141) = a1_0[22U];
        }
        uint col_54 = _S53 + 184U;
        if(col_54 < (p_1->headDim_0))
        {
            uint _S143 = _S95 + col_54;
            float device* _S144 = (&kernelContext_6)->out0_0+_S143;
            if(key_9 < _S54)
            {
                _S96 = a0_0[23U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S144 = _S96;
            *((&kernelContext_6)->out1_0+_S143) = a1_0[23U];
        }
        uint col_55 = _S53 + 192U;
        if(col_55 < (p_1->headDim_0))
        {
            uint _S145 = _S95 + col_55;
            float device* _S146 = (&kernelContext_6)->out0_0+_S145;
            if(key_9 < _S54)
            {
                _S96 = a0_0[24U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S146 = _S96;
            *((&kernelContext_6)->out1_0+_S145) = a1_0[24U];
        }
        uint col_56 = _S53 + 200U;
        if(col_56 < (p_1->headDim_0))
        {
            uint _S147 = _S95 + col_56;
            float device* _S148 = (&kernelContext_6)->out0_0+_S147;
            if(key_9 < _S54)
            {
                _S96 = a0_0[25U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S148 = _S96;
            *((&kernelContext_6)->out1_0+_S147) = a1_0[25U];
        }
        uint col_57 = _S53 + 208U;
        if(col_57 < (p_1->headDim_0))
        {
            uint _S149 = _S95 + col_57;
            float device* _S150 = (&kernelContext_6)->out0_0+_S149;
            if(key_9 < _S54)
            {
                _S96 = a0_0[26U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S150 = _S96;
            *((&kernelContext_6)->out1_0+_S149) = a1_0[26U];
        }
        uint col_58 = _S53 + 216U;
        if(col_58 < (p_1->headDim_0))
        {
            uint _S151 = _S95 + col_58;
            float device* _S152 = (&kernelContext_6)->out0_0+_S151;
            if(key_9 < _S54)
            {
                _S96 = a0_0[27U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S152 = _S96;
            *((&kernelContext_6)->out1_0+_S151) = a1_0[27U];
        }
        uint col_59 = _S53 + 224U;
        if(col_59 < (p_1->headDim_0))
        {
            uint _S153 = _S95 + col_59;
            float device* _S154 = (&kernelContext_6)->out0_0+_S153;
            if(key_9 < _S54)
            {
                _S96 = a0_0[28U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S154 = _S96;
            *((&kernelContext_6)->out1_0+_S153) = a1_0[28U];
        }
        uint col_60 = _S53 + 232U;
        if(col_60 < (p_1->headDim_0))
        {
            uint _S155 = _S95 + col_60;
            float device* _S156 = (&kernelContext_6)->out0_0+_S155;
            if(key_9 < _S54)
            {
                _S96 = a0_0[29U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S156 = _S96;
            *((&kernelContext_6)->out1_0+_S155) = a1_0[29U];
        }
        uint col_61 = _S53 + 240U;
        if(col_61 < (p_1->headDim_0))
        {
            uint _S157 = _S95 + col_61;
            float device* _S158 = (&kernelContext_6)->out0_0+_S157;
            if(key_9 < _S54)
            {
                _S96 = a0_0[30U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S158 = _S96;
            *((&kernelContext_6)->out1_0+_S157) = a1_0[30U];
        }
        uint col_62 = _S53 + 248U;
        if(col_62 < (p_1->headDim_0))
        {
            uint _S159 = _S95 + col_62;
            float device* _S160 = (&kernelContext_6)->out0_0+_S159;
            if(key_9 < _S54)
            {
                _S96 = a0_0[31U] * (&kernelContext_6)->p_0->scale_0;
            }
            else
            {
                _S96 = 0.0;
            }
            *_S160 = _S96;
            *((&kernelContext_6)->out1_0+_S159) = a1_0[31U];
        }
    }
    return;
}


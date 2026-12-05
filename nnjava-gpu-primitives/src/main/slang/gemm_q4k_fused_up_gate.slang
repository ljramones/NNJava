// One real-checkpoint decode row. Each set of 32 lanes computes one up/gate pair with the
// original SKINNY unit assignment and addition tree. Both components use the same FP16 inputs.
#include "quant_common.slang"

[[vk::binding(0, 0)]] StructuredBuffer<uint4> activations;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> upWeights;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> gateWeights;
[[vk::binding(3, 0)]] RWStructuredBuffer<half> result;

static const uint K = 4096;
static const uint N = 14336;
static const uint PARAM_VECTORS = N * K / 32;  // 32 nibble codes per uint4
static const uint LANES = 32;
static const uint THREADS = 256;
groupshared float2 partial[THREADS];

// The same two six-bit scale codes as kScale(QF_Q4K), taken from one aligned
// 16-byte parameter record (one per 256 weights, eight 32-weight sub-blocks).
float2 subblockScale(uint4 p, uint subblock)
{
    uint shift = 8 * (subblock & 3);
    uint a = p.y >> shift, b = p.z >> shift, c = p.w >> shift;
    uint sc = subblock < 4 ? a & 63 : (c & 15) | (((a >> 6) & 3) << 4);
    uint mn = subblock < 4 ? b & 63 : ((c >> 4) & 15) | (((b >> 6) & 3) << 4);
    return float2(qF16ToF32(p.x) * float(sc), qF16ToF32(p.x >> 16) * float(mn));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gemm_q4k_fused_up_gate(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    // A fixed projection has one row of workgroups. Every lane takes this guard together.
    if (group.y != 0 || group.z != 0 || group.x >= N / (THREADS / LANES)) return;
    uint lid = local.x, lane = lid % LANES;
    uint column = group.x * (THREADS / LANES) + lid / LANES;
    float2 acc = 0.0f;
    for (uint unit = lane; unit < K / 32; unit += LANES)
    {
        uint address = column * (K / 32) + unit;
        uint4 upCodes = upWeights[address], gateCodes = gateWeights[address];
        uint params = PARAM_VECTORS + address / 8;
        float2 upScale = subblockScale(upWeights[params], unit % 8);
        float2 gateScale = subblockScale(gateWeights[params], unit % 8);
        float2 dotPair = 0.0f;
        float sumA = 0.0f;
        [ForceUnroll]
        for (uint chunk = 0; chunk < 4; chunk++)
        {
            uint4 av = activations[unit * 4 + chunk];
            uint2 codes = uint2(upCodes[chunk], gateCodes[chunk]);
            [ForceUnroll]
            for (uint i = 0; i < 8; i++)
            {
                float value = qF16ToF32(av[i / 2] >> (16 * (i % 2)));
                sumA = sumA + value;
                dotPair = fma(float2(value), float2((codes >> (4 * i)) & 15), dotPair);
            }
        }
        float2 scaled = float2(upScale.x, gateScale.x) * dotPair;
        float2 correction = float2(upScale.y, gateScale.y) * sumA;
        acc = acc + (scaled - correction);
    }
    partial[lid] = acc;
    for (uint w = LANES / 2; w > 0; w /= 2)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane < w) partial[lid] = partial[lid] + partial[lid + w];
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0)
    {
        float2 sums = partial[lid];
        // The separate up projection stores a half before the SiLU epilogue reads it.
        float roundedUp = float(half(sums.x));
        float gate = sums.y / (1.0f + exp(-sums.y));
        result[column] = half(gate * roundedUp);
    }
}

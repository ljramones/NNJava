#define FORMAT 6
#define ROWS 4
#define ENTRY step16_down_q6_r4
// Single packed FFN down row with K=14336 inputs and N=4096 outputs.
// A whole 32-value unit is assigned to the same lane as stock SKINNY.
// downVariant contains literal FORMAT, ROWS, ENTRY and fixed row arms emitted by build.py.
[[vk::binding(0,0)]] StructuredBuffer<uint4> activations;
[[vk::binding(1,0)]] StructuredBuffer<uint4> packedVectors;
[[vk::binding(2,0)]] ByteAddressBuffer weights;
[[vk::binding(3,0)]] StructuredBuffer<half> residual;
[[vk::binding(4,0)]] RWStructuredBuffer<half> output;

static const uint K = 14336, N = 4096, UNITS = K / 32;
static const uint LOW_BYTES = N * K / 2;
static const uint PARAM_BYTES_AT = LOW_BYTES + (FORMAT == 6 ? N * K / 4 : 0);
static const uint SIMD_WIDTH = 32, GROUP_THREADS = 64;

float readHalf(uint x) { return f16tof32(x & 65535); }

float activationSum8(uint4 av, float sum) {
    [ForceUnroll]
    for (uint pair=0; pair<4; ++pair) {
        sum = sum + readHalf(av[pair]);
        sum = sum + readHalf(av[pair] >> 16);
    }
    return sum;
}
float dot8(uint4 av, uint low, uint high, float sum) {
    [ForceUnroll]
    for (uint t=0; t<8; ++t) {
        uint code = (low >> (4*t)) & 15;
        float value = readHalf(av[t >> 1] >> (16*(t & 1)));
#if FORMAT == 6
        int q = int(code | (((high >> (2*t)) & 3) << 4)) - 32;
#else
        int q = int(code);
#endif
        sum = fma(value, float(q), sum);
    }
    return sum;
}

float contribute(uint row, uint unit, uint4 a0, uint4 a1, uint4 a2, uint4 a3, float sumA, float acc) {
    uint address = row*UNITS + unit;
    uint4 low = packedVectors[address];
    uint block = address / 8;
    uint sub = unit & 7;
#if FORMAT == 6
    uint2 high = weights.Load2(LOW_BYTES + 8*address);
    uint base = PARAM_BYTES_AT + 20*block;
    uint scales = weights.Load(base + 4 + (sub/2)*4) >> ((sub & 1)*16);
    int scale0 = int(scales << 24) >> 24;
    int scale1 = int(scales << 16) >> 24;
    float d = readHalf(weights.Load(base));
    float s0 = dot8(a0, low.x, high.x, 0.0f);
    s0 = dot8(a1, low.y, high.x >> 16, s0);
    float s1 = dot8(a2, low.z, high.y, 0.0f);
    s1 = dot8(a3, low.w, high.y >> 16, s1);
    float first = (d * float(scale0)) * s0;
    float second = (d * float(scale1)) * s1;
    return (acc + first) + second;
#else
    uint4 param = packedVectors[PARAM_BYTES_AT / 16 + block];
    uint shift = 8*(sub & 3);
    uint s = (param.y >> shift) & 255, m = (param.z >> shift) & 255, sm = (param.w >> shift) & 255;
    uint sc = sub < 4 ? (s & 63) : (sm & 15) | ((s >> 6) << 4);
    uint mn = sub < 4 ? (m & 63) : (sm >> 4) | ((m >> 6) << 4);
    float d = readHalf(param.x) * float(sc);
    float minimum = readHalf(param.x >> 16) * float(mn);
    float s0 = dot8(a0, low.x, 0, 0.0f);
    s0 = dot8(a1, low.y, 0, s0);
    s0 = dot8(a2, low.z, 0, s0);
    s0 = dot8(a3, low.w, 0, s0);
    return acc + ((d * s0) - (minimum * sumA));
#endif
}

[shader("compute")]
[numthreads(64,1,1)]
void ENTRY(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID) {
    uint lane = thread.x & 31;
    uint firstRow = (group.x * (GROUP_THREADS/SIMD_WIDTH) + thread.x/SIMD_WIDTH) * ROWS;
    float arow0 = 0.0f;
    float arow1 = 0.0f;
    float arow2 = 0.0f;
    float arow3 = 0.0f;
    for (uint unit=lane; unit<UNITS; unit+=SIMD_WIDTH) {
        uint4 a0 = activations[4*unit], a1 = activations[4*unit+1], a2 = activations[4*unit+2], a3 = activations[4*unit+3];
        float sumA = 0.0f;
#if FORMAT == 4
        sumA = activationSum8(a0, sumA);
        sumA = activationSum8(a1, sumA);
        sumA = activationSum8(a2, sumA);
        sumA = activationSum8(a3, sumA);
#endif
        arow0 = contribute(firstRow + 0, unit, a0, a1, a2, a3, sumA, arow0);
        arow1 = contribute(firstRow + 1, unit, a0, a1, a2, a3, sumA, arow1);
        arow2 = contribute(firstRow + 2, unit, a0, a1, a2, a3, sumA, arow2);
        arow3 = contribute(firstRow + 3, unit, a0, a1, a2, a3, sumA, arow3);
    }
    arow0 = arow0 + WaveReadLaneAt(arow0, (lane + 16) & 31);
    arow1 = arow1 + WaveReadLaneAt(arow1, (lane + 16) & 31);
    arow2 = arow2 + WaveReadLaneAt(arow2, (lane + 16) & 31);
    arow3 = arow3 + WaveReadLaneAt(arow3, (lane + 16) & 31);
    arow0 = arow0 + WaveReadLaneAt(arow0, (lane + 8) & 31);
    arow1 = arow1 + WaveReadLaneAt(arow1, (lane + 8) & 31);
    arow2 = arow2 + WaveReadLaneAt(arow2, (lane + 8) & 31);
    arow3 = arow3 + WaveReadLaneAt(arow3, (lane + 8) & 31);
    arow0 = arow0 + WaveReadLaneAt(arow0, (lane + 4) & 31);
    arow1 = arow1 + WaveReadLaneAt(arow1, (lane + 4) & 31);
    arow2 = arow2 + WaveReadLaneAt(arow2, (lane + 4) & 31);
    arow3 = arow3 + WaveReadLaneAt(arow3, (lane + 4) & 31);
    arow0 = arow0 + WaveReadLaneAt(arow0, (lane + 2) & 31);
    arow1 = arow1 + WaveReadLaneAt(arow1, (lane + 2) & 31);
    arow2 = arow2 + WaveReadLaneAt(arow2, (lane + 2) & 31);
    arow3 = arow3 + WaveReadLaneAt(arow3, (lane + 2) & 31);
    arow0 = arow0 + WaveReadLaneAt(arow0, (lane + 1) & 31);
    arow1 = arow1 + WaveReadLaneAt(arow1, (lane + 1) & 31);
    arow2 = arow2 + WaveReadLaneAt(arow2, (lane + 1) & 31);
    arow3 = arow3 + WaveReadLaneAt(arow3, (lane + 1) & 31);
    if (lane == 0) {
        output[firstRow+0] = half(arow0 + float(residual[firstRow+0]));
        output[firstRow+1] = half(arow1 + float(residual[firstRow+1]));
        output[firstRow+2] = half(arow2 + float(residual[firstRow+2]));
        output[firstRow+3] = half(arow3 + float(residual[firstRow+3]));
    }
}

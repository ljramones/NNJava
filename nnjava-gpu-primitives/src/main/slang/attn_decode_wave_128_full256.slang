#define WAVE_ROWS 1
#define DMAX 128
#define OUT_F32 0
#define SPECIALIZE_FULL_256 1
#define ENTRY attn_decode_wave_128_full256
#include "attn_decode_body.slang"

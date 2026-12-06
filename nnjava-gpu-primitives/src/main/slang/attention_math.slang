#pragma once
#include "dynamis/reproducible.slang"

// Specialization keeps software transcendentals out of the throughput pipeline.
[vk::constant_id(2)] const uint REPRODUCIBLE_MATH = 0;
float attentionExp(float x) { return REPRODUCIBLE_MATH != 0 ? reproducibleExp(x) : exp(x); }
float attentionLog(float x) { return REPRODUCIBLE_MATH != 0 ? reproducibleLog(x) : log(x); }

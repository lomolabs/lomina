// Q6_K x Q8_K's integer lanes in the pinned ggml AVX2 dot (3cf03257f).
// Kept host-callable so the unpacking and the -32 offset can be tested without CUDA.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define LAMINA_Q6_INLINE __host__ __device__ __forceinline__
#else
#define LAMINA_Q6_INLINE inline
#endif

namespace lamina::kernels {

// Lane l is AVX2 int32 lane l, not a contiguous 32-value slice.  In particular the
// -32 correction is assigned by bsums/scales lane; distributing it by q position
// preserves the integer total but changes the later FP32 accumulator's rounding.
LAMINA_Q6_INLINE int32_t q6_k_q8_k_lane_sum(const uint8_t* ql, const uint8_t* qh, const int8_t* scales,
                                          const int8_t* qs, const int16_t* bsums, int l) {
    int32_t sum = 0;
    for (int j = 0; j < 2; ++j) {
        for (int g = 0; g < 4; ++g) {
            int32_t dot = 0;
            for (int p = 0; p < 4; ++p) {
                const int qi = 4 * l + p;
                const int low = (ql[j * 64 + (g & 1) * 32 + qi] >> (g >= 2 ? 4 : 0)) & 15;
                const int high = ((qh[j * 32 + qi] >> (2 * g)) & 3) << 4;
                dot += (low | high) * (int32_t) qs[j * 128 + g * 32 + qi];
            }
            sum += (int32_t) scales[j * 8 + 2 * g + l / 4] * dot;
        }
    }
    return sum - 32 * ((int32_t) scales[2 * l] * bsums[2 * l] +
                       (int32_t) scales[2 * l + 1] * bsums[2 * l + 1]);
}

}  // namespace lamina::kernels

#undef LAMINA_Q6_INLINE

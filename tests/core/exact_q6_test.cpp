// Public CPU check for Exact's Q6_K lane mapping, using ggml's independent dequantizer.
// On x86 also check the FP32 accumulation/reduction bitwise against the compiled ggml dot.
#include "lamina/kernels/exact_q6.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    ggml_cpu_init();
    std::mt19937 rng(6248);
    const auto* dq = ggml_get_type_traits(GGML_TYPE_Q6_K);
    const auto* dot = ggml_get_type_traits_cpu(GGML_TYPE_Q6_K);
    int bad = 0, dots = 0, different = 0;
    for (int nb : {1, 2, 10}) {
        for (int trial = 0; trial < 128; ++trial) {
            std::vector<block_q6_K> w((size_t) nb);
            std::vector<block_q8_K> a((size_t) nb);
            float accum[8] = {};
            for (int b = 0; b < nb; ++b) {
                for (auto& v : w[b].ql) v = (uint8_t) rng();
                for (auto& v : w[b].qh) v = (uint8_t) rng();
                for (auto& v : w[b].scales) v = (int8_t) rng();
                for (auto& v : a[b].qs) v = (int8_t) rng();
                for (int s = 0; s < 16; ++s) {
                    int sum = 0;
                    for (int i = 0; i < 16; ++i) sum += a[b].qs[s * 16 + i];
                    a[b].bsums[s] = (int16_t) sum;
                }
                // Binary scales make the independent dequantized reference exact in double.
                w[b].d = ggml_fp32_to_fp16(1.0f / 128);
                a[b].d = 1.0f / 256;
                float q[256];
                dq->to_float(&w[b], q, 256);
                double reference = 0;
                for (int i = 0; i < 256; ++i) reference += (double) q[i] * 128 * a[b].qs[i];
                int64_t total = 0;
                for (int l = 0; l < 8; ++l)
                    total += lamina::kernels::q6_k_q8_k_lane_sum(w[b].ql, w[b].qh, w[b].scales,
                                                               a[b].qs, a[b].bsums, l);
                if ((double) total != reference) ++bad;
                // Non-binary scales and several superblocks exercise the FP32 order too.
                w[b].d = ggml_fp32_to_fp16(0.003f + (rng() % 300) * 0.00001f);
                a[b].d = 0.002f + (rng() % 300) * 0.00001f;
                const float d = a[b].d * ggml_fp16_to_fp32(w[b].d);
                for (int l = 0; l < 8; ++l) {
                    const int32_t si = lamina::kernels::q6_k_q8_k_lane_sum(w[b].ql, w[b].qh, w[b].scales,
                                                                         a[b].qs, a[b].bsums, l);
                    accum[l] = std::fma(d, (float) si, accum[l]);
                }
            }
            const float r0 = accum[0] + accum[4], r1 = accum[1] + accum[5];
            const float r2 = accum[2] + accum[6], r3 = accum[3] + accum[7];
            const float got = (r0 + r2) + (r1 + r3);
            float want = 0;
            dot->vec_dot(nb * 256, &want, 0, w.data(), 0, a.data(), 0, 1);
            different += std::memcmp(&got, &want, sizeof got) != 0;
            ++dots;
            // Other CPU backends have another reduction order; still require numerical agreement.
            if (!std::isfinite(got) || !std::isfinite(want) || std::fabs(got - want) > 2e-5f * (1 + std::fabs(want))) ++bad;
        }
    }
#if LAMINA_X86
    // This test accompanies the pinned AVX2 Exact contract; a different ggml build must not silently pass it.
    bad += different;
#endif
    std::printf("Q6_K: %d integer/reference failures; %d/%d dots differ bitwise from this CPU's ggml (%s)\n",
                bad, different, dots, LAMINA_X86 ? "x86: bitwise required" : "other backend: numerical check");
    return bad ? 1 : 0;
}

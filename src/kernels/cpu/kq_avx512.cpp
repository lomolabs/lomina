// src/kernels/cpu/kq_avx512.cpp - the K-quant expert rows (Q4_K / Q5_K / Q6_K against Q8_K) on AVX-512BW, several
// tokens at once, BIT-EXACT against ggml-cpu's own dot products (the __AVX2__ branches of ggml-cpu/arch/x86/quants.c:
// ggml_vec_dot_q4_K_q8_K, ggml_vec_dot_q5_K_q8_K, ggml_vec_dot_q6_K_q8_K; at the pinned commit none of the three has an
// AVX-512 branch, so a -march=native ggml on an AVX-512 CPU runs those too).
//
// Why: iq_avx512.cpp, the engine's AVX-512 expert kernel, needs VNNI and VBMI (cpu_avx512_ok), so a Skylake-SP or
// Cascade Lake Xeon (AVX-512 F/BW/DQ/VL, no VBMI) computes every expert row with ggml's 256-bit dots, one token at a
// time.  Unsloth's UD-Q4_K_XL Qwen4 experts are Q4_K / Q5_K gate/up and Q5_K / Q6_K down.
//
// How it stays exact.  ggml's chain per 256-value block is integer up to one 8-lane vector `sumi` (lane k holds the
// scaled products of bytes 4k..4k+3 of every 32-byte group), then one FMA into an 8-lane float accumulator, and a
// horizontal sum at the end.  Here:
//   * the integer chain runs on two 32-byte groups at once: a zmm holds the weights of two sub-blocks against one
//     64-byte load of the activation, with the two sub-blocks' scales, so lanes 0-7 and 8-15 are ggml's p16l and p16h;
//     adding the two halves gives ggml's `sumi`, lane for lane (integer sums: the grouping cannot change them; the
//     maddubs pairs are the same byte pairs as ggml's, so even a saturating pair would saturate alike);
//   * every float step is ggml's, at ggml's width and in ggml's order: d = y.d * x.d, the 256-bit FMA per block, the
//     128-bit FMA of Q4_K's mins, hsum_float_8;
//   * Q5_K's `summs += dmin * total` is C in ggml, so its compiler decides whether it is one FMA: the caller passes
//     ggml_q5_K_mins_rounding()'s answer, and this file is compiled with -ffp-contract=off so the other form stays
//     a product and a sum.
// The weight side (the nibbles, the high bits, the 6-bit scales) is decoded once per block for all tokens; the
// result for every token is ggml's to the bit, whatever the number of tokens (kq512_parity checks it on random blocks
// and on a model's own expert rows).
//
// Two widths, both exact: 512 (zmm integer chain) and 256 (the same chain in ymm with the AVX-512VL forms: masked
// adds for Q5_K's fifth bit, 32 vector registers).  On Skylake-SP a 512-bit multiply drops the core to its AVX-512
// frequency licence; the 256-bit form stays at the AVX2 one.  native_expert.cpp picks the width (LAMINA_KQ512_WIDTH).
//
// Compiled with -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c (no VNNI, no VBMI) and reached only behind
// cpu_avx512bw_ok().  No static initialisers: the tables are constexpr.
#include "lamina/kernels/cpu/kq_avx512.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace lamina::kernels::cpu {
namespace {

constexpr int MAXT = 8;   // tokens per group (the pool's MAXT)

inline float h2f(uint16_t u) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u))); }
// the fp16 pair a block starts with ({d, dmin} for Q4_K / Q5_K)
inline float half_at(const void* p, int i) {
    uint16_t h;
    std::memcpy(&h, (const uint8_t*) p + 2 * i, 2);
    return h2f(h);
}
inline void prefetch_ahead(const void* block, size_t bytes, size_t pf) {
    if (pf == 0) return;
    const char* a = (const char*) block + pf;
    for (size_t o = 0; o < bytes; o += 64) _mm_prefetch(a + o, _MM_HINT_T0);
}

// ggml's hsum_float_8 (ggml-cpu/arch/x86/quants.c), verbatim
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
// lanes 0-7 + lanes 8-15 of a 16-lane integer sum: ggml's 8-lane `sumi`
inline __m256i fold(const __m512i s) { return _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1)); }

// ---- the tables (constexpr: no constructor runs on a CPU without AVX-512)
struct Tables {
    alignas(64) uint8_t sc4_512[4][64];   // Q4_K / Q5_K, zmm j: int16 scale 2j in bytes 0-31, scale 2j+1 in 32-63
    alignas(64) uint8_t hb5_512[4][64];   // Q5_K, zmm j: the qh bit of sub-block 2j (bytes 0-31), 2j+1 (32-63)
    alignas(32) uint8_t sc4_256[8][32];   // ggml's k_shuffle (get_scale_shuffle_k4): int16 scale i everywhere
    alignas(32) uint8_t sc6_512[4][32];   // Q6_K, q: int8 scales 4q, 4q+1, 4q+2, 4q+3, eight bytes each
    alignas(16) uint8_t sc6_256[8][16];   // ggml's k_shuffle6 (get_scale_shuffle): 2i x8, 2i+1 x8
    constexpr Tables() : sc4_512{}, hb5_512{}, sc4_256{}, sc6_512{}, sc6_256{} {
        for (int j = 0; j < 4; ++j)
            for (int b = 0; b < 64; ++b) {
                const int s = b < 32 ? 2 * j : 2 * j + 1;
                sc4_512[j][b] = (uint8_t) (2 * s + (b & 1));
                hb5_512[j][b] = (uint8_t) (1u << s);
            }
        for (int i = 0; i < 8; ++i)
            for (int b = 0; b < 32; ++b) sc4_256[i][b] = (uint8_t) (2 * i + (b & 1));
        for (int q = 0; q < 4; ++q)
            for (int b = 0; b < 32; ++b) sc6_512[q][b] = (uint8_t) (4 * q + b / 8);
        for (int i = 0; i < 8; ++i)
            for (int b = 0; b < 16; ++b) sc6_256[i][b] = (uint8_t) (2 * i + b / 8);
    }
};
constexpr Tables kT{};
static_assert(kT.sc4_512[1][33] == 7 && kT.hb5_512[3][40] == 0x80 && kT.sc6_512[2][17] == 10 && kT.sc6_256[3][9] == 7,
              "kq_avx512 tables");

// Q4_K / Q5_K: the 12 bytes of 6-bit scales and mins as ggml unpacks them (mins_and_scales: 8 scales, then 8 mins)
inline __m256i unpack_scales_mins(const uint8_t* s12) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    uint32_t utmp[4];
    std::memcpy(utmp, s12, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    return _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
}

// ggml's mins term for Q4_K / Q5_K: 4 int32 lanes, mins x (pairs of bsums)
inline __m128i mins_prod(const __m128i mins, const block_q8_K* y) {
    const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
    const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
    return _mm_madd_epi16(mins, q8s);
}

// The four 64-value groups of a Q4_K / Q5_K block's nibbles, sub-blocks (2j, 2j+1) in zmm j's halves.
inline void nibbles_512(const uint8_t* qs, __m512i w[4]) {
    const __m512i m4 = _mm512_set1_epi8(0xF);
    const __m512i a = _mm512_loadu_si512((const void*) qs), b = _mm512_loadu_si512((const void*) (qs + 64));
    const __m512i la = _mm512_and_si512(a, m4), ha = _mm512_and_si512(_mm512_srli_epi16(a, 4), m4);
    const __m512i lb = _mm512_and_si512(b, m4), hb = _mm512_and_si512(_mm512_srli_epi16(b, 4), m4);
    // la's 128-bit lanes are sub-block 0 (two lanes) and sub-block 2, ha's sub-blocks 1 and 3
    w[0] = _mm512_shuffle_i64x2(la, ha, 0x44);
    w[1] = _mm512_shuffle_i64x2(la, ha, 0xEE);
    w[2] = _mm512_shuffle_i64x2(lb, hb, 0x44);
    w[3] = _mm512_shuffle_i64x2(lb, hb, 0xEE);
}

// ======================================================================== Q4_K
template <int W, int NT>
void q4k_dot(const uint8_t* row, int nb, const void* const* act, float* res, size_t pf) {
    const block_q4_K* x = (const block_q4_K*) row;
    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        prefetch_ahead(&x[i], sizeof(block_q4_K), pf);
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        const __m256i mins_and_scales = unpack_scales_mins(x[i].scales);
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
        if constexpr (W == 512) {
            const __m512i sc4 = _mm512_broadcast_i32x4(sc128);
            __m512i w[4], sc[4];
            nibbles_512(x[i].qs, w);
            for (int j = 0; j < 4; ++j) sc[j] = _mm512_shuffle_epi8(sc4, _mm512_load_si512((const void*) kT.sc4_512[j]));
            for (int t = 0; t < NT; ++t) {
                const block_q8_K* y = (const block_q8_K*) act[t] + i;
                const float d = y->d * xd;
                const float dmin = -y->d * xdmin;
                acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(mins_prod(mins, y)), acc_m[t]);
                __m512i s = _mm512_setzero_si512();
                for (int j = 0; j < 4; ++j) {
                    const __m512i q8 = _mm512_loadu_si512((const void*) (y->qs + 64 * j));
                    s = _mm512_add_epi32(s, _mm512_madd_epi16(sc[j], _mm512_maddubs_epi16(w[j], q8)));
                }
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(fold(s)), acc[t]);
            }
        } else {
            const __m256i m4 = _mm256_set1_epi8(0xF);
            const __m256i scales = _mm256_broadcastsi128_si256(sc128);
            __m256i scale_l[4], scale_h[4], q4l[4], q4h[4];
            for (int j = 0; j < 4; ++j) {
                scale_l[j] = _mm256_shuffle_epi8(scales, _mm256_load_si256((const __m256i*) kT.sc4_256[2 * j]));
                scale_h[j] = _mm256_shuffle_epi8(scales, _mm256_load_si256((const __m256i*) kT.sc4_256[2 * j + 1]));
                const __m256i q4bits = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32 * j));
                q4l[j] = _mm256_and_si256(q4bits, m4);
                q4h[j] = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            }
            for (int t = 0; t < NT; ++t) {
                const block_q8_K* y = (const block_q8_K*) act[t] + i;
                const float d = y->d * xd;
                const float dmin = -y->d * xdmin;
                acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(mins_prod(mins, y)), acc_m[t]);
                __m256i sumi = _mm256_setzero_si256();
                for (int j = 0; j < 4; ++j) {
                    const __m256i q8l = _mm256_loadu_si256((const __m256i*) (y->qs + 64 * j));
                    const __m256i q8h = _mm256_loadu_si256((const __m256i*) (y->qs + 64 * j + 32));
                    const __m256i p16l = _mm256_madd_epi16(scale_l[j], _mm256_maddubs_epi16(q4l[j], q8l));
                    const __m256i p16h = _mm256_madd_epi16(scale_h[j], _mm256_maddubs_epi16(q4h[j], q8h));
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
                }
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = acc_m[t];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(m);
    }
}

// ======================================================================== Q5_K
// FMA: ggml's `summs += dmin * total` as one FMA (true) or a product then a sum (false), per ggml_q5_K_mins_rounding
template <int W, int NT, bool FMA>
void q5k_dot(const uint8_t* row, int nb, const void* const* act, float* res, size_t pf) {
    const block_q5_K* x = (const block_q5_K*) row;
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.f; }
    const __m128i mzero = _mm_setzero_si128();
    for (int i = 0; i < nb; ++i) {
        prefetch_ahead(&x[i], sizeof(block_q5_K), pf);
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        const __m256i mins_and_scales = unpack_scales_mins(x[i].scales);
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);
        const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].qh);
        [[maybe_unused]] __m512i wz[4], scz[4];   // the 512-bit form's
        [[maybe_unused]] __m256i wy[8], scy[8];   // the 256-bit form's
        if constexpr (W == 512) {
            const __m512i sc4 = _mm512_broadcast_i32x4(sc128);
            const __m512i hb = _mm512_broadcast_i64x4(hbits);
            const __m512i sixteen = _mm512_set1_epi8(16);
            nibbles_512(x[i].qs, wz);
            for (int j = 0; j < 4; ++j) {
                scz[j] = _mm512_shuffle_epi8(sc4, _mm512_load_si512((const void*) kT.sc4_512[j]));
                // ggml's q5h: 16 where the sub-block's bit of qh is set (its slli(srli(and(...), bit), 4))
                const __mmask64 k = _mm512_test_epi8_mask(hb, _mm512_load_si512((const void*) kT.hb5_512[j]));
                wz[j] = _mm512_mask_add_epi8(wz[j], k, wz[j], sixteen);
            }
        } else {
            const __m256i m4 = _mm256_set1_epi8(0xF), sixteen = _mm256_set1_epi8(16);
            const __m256i scales = _mm256_broadcastsi128_si256(sc128);
            for (int j = 0; j < 4; ++j) {
                const __m256i q5bits = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32 * j));
                const __m256i l0 = _mm256_and_si256(q5bits, m4);
                const __m256i l1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
                const __mmask32 k0 = _mm256_test_epi8_mask(hbits, _mm256_set1_epi8((char) (1u << (2 * j))));
                const __mmask32 k1 = _mm256_test_epi8_mask(hbits, _mm256_set1_epi8((char) (1u << (2 * j + 1))));
                wy[2 * j] = _mm256_mask_add_epi8(l0, k0, l0, sixteen);
                wy[2 * j + 1] = _mm256_mask_add_epi8(l1, k1, l1, sixteen);
                scy[2 * j] = _mm256_shuffle_epi8(scales, _mm256_load_si256((const __m256i*) kT.sc4_256[2 * j]));
                scy[2 * j + 1] = _mm256_shuffle_epi8(scales, _mm256_load_si256((const __m256i*) kT.sc4_256[2 * j + 1]));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * xd;
            const float dmin = -y->d * xdmin;
            const __m128i prod = mins_prod(mins, y);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            const float total = (float) _mm_extract_epi32(hsum, 0);
            if constexpr (FMA) {
                summs[t] = std::fma(dmin, total, summs[t]);
            } else {
                const float p = dmin * total;   // -ffp-contract=off: not fused
                summs[t] = summs[t] + p;
            }
            __m256i sumi;
            if constexpr (W == 512) {
                __m512i s = _mm512_setzero_si512();
                for (int j = 0; j < 4; ++j) {
                    const __m512i q8 = _mm512_loadu_si512((const void*) (y->qs + 64 * j));
                    s = _mm512_add_epi32(s, _mm512_madd_epi16(scz[j], _mm512_maddubs_epi16(wz[j], q8)));
                }
                sumi = fold(s);
            } else {
                sumi = _mm256_setzero_si256();
                for (int j = 0; j < 4; ++j) {
                    const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) (y->qs + 64 * j));
                    const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) (y->qs + 64 * j + 32));
                    const __m256i p16_0 = _mm256_madd_epi16(scy[2 * j], _mm256_maddubs_epi16(wy[2 * j], q8_0));
                    const __m256i p16_1 = _mm256_madd_epi16(scy[2 * j + 1], _mm256_maddubs_epi16(wy[2 * j + 1], q8_1));
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
                }
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ======================================================================== Q6_K
template <int W, int NT>
void q6k_dot(const uint8_t* row, int nb, const void* const* act, float* res, size_t pf) {
    const block_q6_K* x = (const block_q6_K*) row;
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        prefetch_ahead(&x[i], sizeof(block_q6_K), pf);
        const float xd = h2f(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        // 512: w[2j] = [q4_0 | q4_1] against q8[128j .. +63], w[2j+1] = [q4_2 | q4_3] against q8[128j+64 .. +127]
        // (ggml's names), scales 8j..8j+3 and 8j+4..8j+7, sixteen values each.  256: ggml's eight vectors.
        [[maybe_unused]] __m512i wz[4], scz[4];   // the 512-bit form's
        [[maybe_unused]] __m256i wy[8], scy[8];   // the 256-bit form's
        if constexpr (W == 512) {
            const __m512i m15 = _mm512_set1_epi8(15), m48 = _mm512_set1_epi8(48);
            const __m256i scb = _mm256_broadcastsi128_si256(scales);
            for (int q = 0; q < 4; ++q)
                scz[q] = _mm512_cvtepi8_epi16(_mm256_shuffle_epi8(scb, _mm256_load_si256((const __m256i*) kT.sc6_512[q])));
            for (int j = 0; j < 2; ++j) {
                const __m512i l = _mm512_loadu_si512((const void*) (x[i].ql + 64 * j));
                const __m256i h = _mm256_loadu_si256((const __m256i*) (x[i].qh + 32 * j));
                // bits 4-5 of each byte: (h & 3) << 4 | (h & 12) << 2, and h & 48 | (h & 192) >> 2
                const __m512i h01 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(h, 4)), _mm256_slli_epi16(h, 2), 1);
                const __m512i h23 = _mm512_inserti64x4(_mm512_castsi256_si512(h), _mm256_srli_epi16(h, 2), 1);
                wz[2 * j] = _mm512_or_si512(_mm512_and_si512(l, m15), _mm512_and_si512(h01, m48));
                wz[2 * j + 1] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(l, 4), m15), _mm512_and_si512(h23, m48));
            }
        } else {
            const __m256i m3 = _mm256_set1_epi8(3), m15 = _mm256_set1_epi8(15);
            for (int j = 0; j < 2; ++j) {
                const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 64 * j));
                const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*) (x[i].ql + 64 * j + 32));
                const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*) (x[i].qh + 32 * j));
                const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
                const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
                const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
                const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);
                wy[4 * j + 0] = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
                wy[4 * j + 1] = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
                wy[4 * j + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
                wy[4 * j + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);
                for (int k = 0; k < 4; ++k)
                    scy[4 * j + k] = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_load_si128((const __m128i*) kT.sc6_256[4 * j + k])));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * xd;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
            __m256i sumi;
            if constexpr (W == 512) {
                __m512i s = _mm512_setzero_si512();
                for (int q = 0; q < 4; ++q) {
                    const __m512i q8 = _mm512_loadu_si512((const void*) (y->qs + 64 * q));
                    s = _mm512_add_epi32(s, _mm512_madd_epi16(scz[q], _mm512_maddubs_epi16(wz[q], q8)));
                }
                sumi = fold(s);
            } else {
                sumi = _mm256_setzero_si256();
                for (int j = 0; j < 2; ++j) {
                    const int8_t* q8 = y->qs + 128 * j;
                    const __m256i p16_0 = _mm256_madd_epi16(scy[4 * j + 0], _mm256_maddubs_epi16(wy[4 * j + 0], _mm256_loadu_si256((const __m256i*) (q8 + 0))));
                    const __m256i p16_1 = _mm256_madd_epi16(scy[4 * j + 1], _mm256_maddubs_epi16(wy[4 * j + 1], _mm256_loadu_si256((const __m256i*) (q8 + 32))));
                    const __m256i p16_2 = _mm256_madd_epi16(scy[4 * j + 2], _mm256_maddubs_epi16(wy[4 * j + 2], _mm256_loadu_si256((const __m256i*) (q8 + 64))));
                    const __m256i p16_3 = _mm256_madd_epi16(scy[4 * j + 3], _mm256_maddubs_epi16(wy[4 * j + 3], _mm256_loadu_si256((const __m256i*) (q8 + 96))));
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
                }
            }
            sumi = _mm256_sub_epi32(sumi, q8sclsub);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// ======================================================================== rows
template <int W, int NT>
inline void dot_row(int type, int q5k_fma, const uint8_t* row, int nb, const void* const* act, float* res, size_t pf) {
    switch (type) {
        case 12: q4k_dot<W, NT>(row, nb, act, res, pf); break;
        case 13:
            if (q5k_fma) q5k_dot<W, NT, true>(row, nb, act, res, pf);
            else q5k_dot<W, NT, false>(row, nb, act, res, pf);
            break;
        case 14: q6k_dot<W, NT>(row, nb, act, res, pf); break;
        default: break;
    }
}

template <int W, int NT>
void rows_nt(int type, const Kq512Mode& m, const uint8_t* w, size_t row_bytes, int nb, const void* const* act,
             float* const* out, int r0, int r1) {
    float s[NT];
    for (int r = r0; r < r1; ++r) {
        dot_row<W, NT>(type, m.q5k_fma, w + (size_t) r * row_bytes, nb, act, s, m.prefetch);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

template <int W, int NT>
void gu_nt(int type, const Kq512Mode& m, const uint8_t* blob, size_t gu_row, size_t up_off, int nb,
           const void* const* act, float* const* ff, int r0, int r1) {
    const bool exact = native_exact_swiglu();
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        dot_row<W, NT>(type, m.q5k_fma, blob + (size_t) r * gu_row, nb, act, g, m.prefetch);
        dot_row<W, NT>(type, m.q5k_fma, blob + up_off + (size_t) r * gu_row, nb, act, u, m.prefetch);
        // native_gu_rows' own SwiGLU, the same expression (no product-sum here for -ffp-contract to differ on)
        for (int t = 0; t < NT; ++t)
            ff[t][r] = exact ? native_swiglu_exact(g[t], u[t]) : (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template <int W>
void rows_w(int type, const Kq512Mode& m, const uint8_t* w, size_t row_bytes, int nb, const void* const* act, int nt,
            float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int k = nt - t0 < MAXT ? nt - t0 : MAXT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: rows_nt<W, 1>(type, m, w, row_bytes, nb, a, o, r0, r1); break;
            case 2: rows_nt<W, 2>(type, m, w, row_bytes, nb, a, o, r0, r1); break;
            case 3: rows_nt<W, 3>(type, m, w, row_bytes, nb, a, o, r0, r1); break;
            case 4: rows_nt<W, 4>(type, m, w, row_bytes, nb, a, o, r0, r1); break;
            case 5: rows_nt<W, 5>(type, m, w, row_bytes, nb, a, o, r0, r1); break;
            case 6: rows_nt<W, 6>(type, m, w, row_bytes, nb, a, o, r0, r1); break;
            case 7: rows_nt<W, 7>(type, m, w, row_bytes, nb, a, o, r0, r1); break;
            default: rows_nt<W, 8>(type, m, w, row_bytes, nb, a, o, r0, r1); break;
        }
    }
}

template <int W>
void gu_w(int type, const Kq512Mode& m, const uint8_t* blob, size_t gu_row, size_t up_off, int nb,
          const void* const* act, int nt, float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int k = nt - t0 < MAXT ? nt - t0 : MAXT;
        const void* const* a = act + t0;
        float* const* f = ff + t0;
        switch (k) {
            case 1: gu_nt<W, 1>(type, m, blob, gu_row, up_off, nb, a, f, r0, r1); break;
            case 2: gu_nt<W, 2>(type, m, blob, gu_row, up_off, nb, a, f, r0, r1); break;
            case 3: gu_nt<W, 3>(type, m, blob, gu_row, up_off, nb, a, f, r0, r1); break;
            case 4: gu_nt<W, 4>(type, m, blob, gu_row, up_off, nb, a, f, r0, r1); break;
            case 5: gu_nt<W, 5>(type, m, blob, gu_row, up_off, nb, a, f, r0, r1); break;
            case 6: gu_nt<W, 6>(type, m, blob, gu_row, up_off, nb, a, f, r0, r1); break;
            case 7: gu_nt<W, 7>(type, m, blob, gu_row, up_off, nb, a, f, r0, r1); break;
            default: gu_nt<W, 8>(type, m, blob, gu_row, up_off, nb, a, f, r0, r1); break;
        }
    }
}

}  // namespace

void kq512_gu_rows(int type, const Kq512Mode& m, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                   const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (m.width == 256) gu_w<256>(type, m, blob, gu_row, up_off, n / QK_K, act, nt, ff, r0, r1);
    else gu_w<512>(type, m, blob, gu_row, up_off, n / QK_K, act, nt, ff, r0, r1);
}

void kq512_rows(int type, const Kq512Mode& m, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                int nt, float* const* out, int r0, int r1) {
    if (m.width == 256) rows_w<256>(type, m, w, row_bytes, n / QK_K, act, nt, out, r0, r1);
    else rows_w<512>(type, m, w, row_bytes, n / QK_K, act, nt, out, r0, r1);
}

}  // namespace lamina::kernels::cpu

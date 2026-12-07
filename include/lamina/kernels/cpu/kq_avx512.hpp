// include/lamina/kernels/cpu/kq_avx512.hpp - AVX-512BW multi-token dot products for the K-quant expert rows (Q4_K,
// Q5_K and Q6_K against Q8_K activations), bit-exact against ggml-cpu's AVX2 vec_dot for every token and any group
// size.  For CPUs with AVX-512 F/BW/DQ/VL; VNNI and VBMI not needed (Skylake-SP has neither): cpu_avx512bw_ok().
// See src/kernels/cpu/kq_avx512.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace lamina::kernels::cpu {

/// The GGML types these kernels compute: Q4_K (12), Q5_K (13), Q6_K (14).  Answered in native_expert.cpp (a
/// baseline file), not next to the kernels (#795).
bool kq512_supported(int ggml_type) noexcept;

/// How a call runs: `width` 512 (the integer chain in zmm) or 256 (ymm, AVX-512VL forms: no 512-bit frequency
/// licence); `q5k_fma` how this build's ggml rounds Q5_K's `summs += dmin * total` (ggml_q5_K_mins_rounding: 1 one
/// FMA, 0 a product then a sum; Q5_K is not called with -1); `prefetch` bytes ahead (0: none).
struct Kq512Mode {
    int width = 512;
    int q5k_fma = 1;
    size_t prefetch = 0;
};

/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
/// native_gu_rows' SwiGLU (native_exact_swiglu() picks the exact one).
void kq512_gu_rows(int ggml_type, const Kq512Mode& m, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                   const void* const* act, int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1).
void kq512_rows(int ggml_type, const Kq512Mode& m, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                int nt, float* const* out, int r0, int r1);

}  // namespace lamina::kernels::cpu

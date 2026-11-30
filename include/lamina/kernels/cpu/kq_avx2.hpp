// include/lamina/kernels/cpu/kq_avx2.hpp - AVX-2 multi-token dot products for Unsloth's UD expert formats (Q4_K and
// Q6_K gate/up against Q8_K activations; Q5_1 against Q8_1, Q8_0 against Q8_0), bit-exact against ggml-cpu's AVX2
// vec_dot for every token, optionally prefetching the weight rows ahead (LAMINA_KQ_PREFETCH=1).  See
// src/kernels/cpu/kq_avx2.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace lamina::kernels::cpu {

/// The GGML types these kernels compute: Q6_K (14), Q4_K (12), Q5_1 (7), Q8_0 (8).
bool kq256_supported(int ggml_type);
/// How far ahead (bytes) the kernels prefetch the weight rows: with LAMINA_KQ_PREFETCH=1, LAMINA_KQ_PREFETCH_BYTES
/// (64..65536, rounded down to a cache line) or else 4096; without it 0 (none).  Read on first use.
size_t kq256_prefetch();
/// That rule for the two variables' values (nullptr: unset): what kq256_prefetch returns for them.
size_t kq256_prefetch_from(const char* prefetch, const char* bytes);
/// Tests only: set that distance (0: none).  Not thread-safe against running kernels.
void kq256_set_prefetch(size_t bytes);
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
void kq256_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1).
void kq256_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

}  // namespace lamina::kernels::cpu

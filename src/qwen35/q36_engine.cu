// src/qwen35/q36_engine.cu - lamina-q36: the engine path for Qwen3.6-35B-A3B (GGUF architecture qwen35moe) and
// Qwen3.8-27B (qwen35: the same layers with a dense FFN in place of the experts),
// NEW-MODELS-PLAN.md T1.  A driver of its own beside Flash-Next's (generate/verify/prefill stay untouched, so the
// Flash-Next identity gate cannot move), built from Lamina's kernels:
//
//   * weights straight from the GGUF: dense Q8_0 / K-quant matrices in their blocks (native MMVQ), the 1-D tensors and
//     the F32 projections (ssm_alpha/beta, the router, the shared-expert gate) as f32, the routed experts repacked at
//     load into native expert blobs [gate | up | down] per (layer, expert) for `native_expert_grouped`;
//   * the plain pre-norm residual layer driver: x += mixer(rms(x) * attn_norm); x += moe(rms(x) * post_attention_norm);
//   * GDN: fused conv + L2 and the fused step with the SiLU-gated norm (per token, the state carried);
//   * attention without an indexer: dense, 16 query heads over 2 KV heads, causal; a prompt chunk as FP16 GEMMs, a
//     decode window as flash-decoding over 256-cell chunks (a KV head's query heads and the window's rows read each
//     K / V tile once) with a log-sum-exp merge;
//   * MoE: the native router (256 / top-8), the experts grouped per expert on the device (one weight read per expert
//     for the whole batch), the shared expert with its sigmoid gate, the native combine;
//   * the prompt read in chunks of --chunk tokens through the same driver (batched matmuls, ncols <= 8 per launch);
//   * decode one token at a time from a captured graph (positions on the device), or with --no-graph eagerly.
//
// Modes: --serve (lamina-server's engine protocol: READY / GEN / T / DONE / STOP / PP), --tokens IDS or --tokens-file F
// [--n N] [--force IDS] [--dump-full-logits F] (tools/qwen35/kl.py's reference interface), --bench-pp N / --bench-tg N.
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/expert_cache.hpp"   // the STRP profile reader / writer
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/family_layout.hpp"
#include "lamina/core/vmm.hpp"        // the staging loan
#include "lamina/kernels/fused_gdn.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/native_moe.hpp"
#include "lamina/kernels/native_router.hpp"
#include "lamina/kernels/warp.cuh"
#include "lamina/prefill/gemm.hpp"
#include "lamina/prefill/moe_mmq.hpp"
#include "lamina/qwen35/engine.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/spec/suffix_drafter.hpp"   // prompt-lookup drafts
#include "q36_attn.cuh"
#include "q36_kernels.cuh"
#include "q4x_kernels.cuh"
#if defined(LAMINA_Q36_CPU_POOL)
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

using lamina::program::serve_print;   // the --serve protocol's replies (serve_io.hpp)

namespace {

namespace K = lamina::kernels;
namespace MMQ = lamina::prefill::mmq;

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "lamina: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            throw Fatal{1};                                                                                            \
        }                                                                                                              \
    } while (0)

/// The run's end on an error (CK's, a missing tensor's ...): its message is printed, run() returns `code`.  The engine may
/// run in the server's process (lamina-server), which an exit would end.
struct Fatal {
    int code;
};

/// What a run allocates, freed when it ends (the server starts the engine again in its process after an unload): device,
/// pinned and heap memory, streams, events, graphs and cuBLAS handles, each recorded by the helpers below.  One run at a
/// time per process.
struct Owned {
    std::mutex mu;
    std::vector<void*> dev, pinned, heap;
    std::vector<cudaStream_t> streams;
    std::vector<cudaEvent_t> events;
    std::vector<cudaGraphExec_t> graphs;
    std::vector<cublasHandle_t> blas;
    // the anonymous expert arena (LAMINA_ARENA_HUGEPAGES / LAMINA_ARENA_NUMA_SPLIT): its page-locked layers, unregistered
    // before the mapping goes
    std::vector<void*> registered;
    std::vector<std::pair<void*, size_t>> maps;
    ~Owned() {
        cudaDeviceSynchronize();
        for (cudaGraphExec_t g : graphs) cudaGraphExecDestroy(g);
        for (cublasHandle_t h : blas) cublasDestroy(h);
        for (cudaEvent_t e : events) cudaEventDestroy(e);
        for (cudaStream_t st : streams) cudaStreamDestroy(st);
        for (void* d : dev) cudaFree(d);
        for (void* h : pinned) cudaFreeHost(h);
        for (void* h : heap) std::free(h);
        for (void* r : registered) cudaHostUnregister(r);
#if !defined(_WIN32)
        for (const auto& mp : maps) munmap(mp.first, mp.second);
#endif
        (void) cudaGetLastError();
    }
};
Owned* g_owned = nullptr;
template <class V, class T> void own(std::vector<V> Owned::*list, T v) {
    if (g_owned == nullptr) return;
    std::lock_guard<std::mutex> lk(g_owned->mu);
    (g_owned->*list).push_back((V) v);
}
template <class T> cudaError_t dmalloc(T** p, size_t n) {
    const cudaError_t e = cudaMalloc((void**) p, n);
    if (e == cudaSuccess) own(&Owned::dev, (void*) *p);
    return e;
}
template <class T> cudaError_t hmalloc(T** p, size_t n, unsigned flags) {
    const cudaError_t e = cudaHostAlloc((void**) p, n, flags);
    if (e == cudaSuccess) own(&Owned::pinned, (void*) *p);
    return e;
}
cudaError_t dfree(void* p) {
    if (g_owned != nullptr) {
        std::lock_guard<std::mutex> lk(g_owned->mu);
        auto& d = g_owned->dev;
        d.erase(std::remove(d.begin(), d.end(), p), d.end());
    }
    return cudaFree(p);
}
cudaError_t stream_new(cudaStream_t* st, unsigned flags) {
    const cudaError_t e = cudaStreamCreateWithFlags(st, flags);
    if (e == cudaSuccess) own(&Owned::streams, *st);
    return e;
}
cudaError_t event_new(cudaEvent_t* ev, unsigned flags) {
    const cudaError_t e = cudaEventCreateWithFlags(ev, flags);
    if (e == cudaSuccess) own(&Owned::events, *ev);
    return e;
}
cudaError_t graph_new(cudaGraphExec_t* gx, cudaGraph_t graph) {
    const cudaError_t e = cudaGraphInstantiate(gx, graph, 0);
    if (e == cudaSuccess) own(&Owned::graphs, *gx);
    return e;
}
cublasStatus_t blas_new(cublasHandle_t* h) {
    const cublasStatus_t e = cublasCreate(h);
    if (e == CUBLAS_STATUS_SUCCESS) own(&Owned::blas, *h);
    return e;
}
void* heap_new(size_t n) {
    void* h = std::malloc(n);
    if (h != nullptr) own(&Owned::heap, h);
    return h;
}

using Clock = std::chrono::steady_clock;
using lamina::core::ms_since;
using lamina::kernels::block128_sum;
using lamina::kernels::warp_max;
using lamina::kernels::warp_sum;

constexpr int kThreads = 256;
constexpr int kChunkCells = 256;   // attention split-K chunk
constexpr int kConvTile = 16;     // tokens per block of the prompt conv (k_conv_seq tile mode)

// ------------------------------------------------------------------------------------------------ small kernels
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.f ? v : log1pf(expf(v)); }

__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

/// y[r] = rms(x[r]) * w, one block per row of n.
__global__ void k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
/// x[r] += y[r]; h[r] = rms(x[r]) * w (one block per row of n): the residual add and the next norm in one launch.
/// out[r * ld_out + i] = rms(x[r * ldx + ..]) * w (one block per row of n): a norm into a slice of a wider row.
__global__ void k_rms_ld(const float* x, int ldx, const float* w, float* out, int ld_out, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = out + (size_t) blockIdx.x * ld_out;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
__global__ void k_add_rms(float* x, const float* y, const float* w, float* h, int n, float eps) {
    __shared__ float sh[kThreads];
    float* xr = x + (size_t) blockIdx.x * n;
    const float* yr = y + (size_t) blockIdx.x * n;
    float* hr = h + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s += v * v;
    }
    if (w == nullptr) return;   // the add alone
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] = xr[i] * r * w[i];
}
/// The MoE block's end for one token row (block per row): x += sum_k w_k part_k (in pick order, FMA after the first
/// product, as native_moe_combine) + sigmoid(sgate) * shared; then, with `wn`, h = rms(x) * wn (the next layer's
/// attention norm).  Replaces combine + gate + add + rms.
__global__ void k_moe_out(float* x, const float* parts, const int32_t* prow, const float* wts, int K_,
                          const float* shared, const float* sgate, int sg_stride, const float* wn, float* h, int n,
                          float eps) {
    __shared__ float sh[kThreads];
    __shared__ const float* pk[16];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    if (threadIdx.x < K_)   // pick k's row: t * K + k, or its sorted row (`prow`, the prompt's MMQ order)
        pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigm(sgate[(size_t) t * sg_stride]);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc += gs * shared[(size_t) t * n + i];
        const float v = xr[i] + acc;
        xr[i] = v;
        s += v * v;
    }
    if (wn == nullptr) return;
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[(size_t) t * n + i] = xr[i] * r * wn[i];
}
/// GDN alpha and beta for T <= 8 rows in one launch, their epilogues applied: rows [0, HV) of the output are
/// softplus(alpha . x + dt) * ssm_a, rows [HV, 2 HV) sigmoid(beta . x).  Warp per row (grid (ceil(2 HV / 8), T)).
__global__ void k_gdn_ab(const float* Wa, const float* Wb, const float* x, const float* dt, const float* ssm_a,
                         float* alpha, float* beta, int n_in, int HV) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= 2 * HV) return;
    const bool isb = o >= HV;
    const int r = isb ? o - HV : o;
    const float4* wr = (const float4*) ((isb ? Wb : Wa) + (size_t) r * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane != 0) return;
    if (isb) beta[(size_t) blockIdx.y * HV + r] = sigm(acc);
    else alpha[(size_t) blockIdx.y * HV + r] = softplus(acc + dt[r]) * ssm_a[r];
}
__global__ void k_swiglu(const float* g, const float* u, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}
/// y[t][o] = W[o] . x[t] for f32 W [n_out][n_in], n_in a multiple of 128: one warp per row, float4 loads, 8 rows per
/// block (grid (ceil(n_out / 8), T)).
__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const float4* wr = (const float4*) (W + (size_t) o * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
/// k_gemv_f32 for 16-bit W (BF16, else F16): each weight widened exactly (both formats are subsets of f32), then
/// the same loads per lane (4 weights a step), the same expression and the same reduction: the same sums as k_gemv_f32
/// on the widened matrix, from half the weight bytes.
template <bool BF>
__device__ __forceinline__ float h16_f32(uint32_t u) {
    if constexpr (BF) return __uint_as_float(u << 16);
    else return __half2float(__ushort_as_half((unsigned short) u));
}
template <bool BF>
__global__ void k_gemv_h16(const uint16_t* W, const float* x, float* y, int n_in, int n_out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const uint2* wr = (const uint2*) (W + (size_t) o * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const uint2 w = wr[i];
        const float4 a = make_float4(h16_f32<BF>(w.x & 0xffffu), h16_f32<BF>(w.x >> 16), h16_f32<BF>(w.y & 0xffffu),
                                     h16_f32<BF>(w.y >> 16)), b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
/// 16-bit W widened to f32 (n elements), for a prompt chunk's cuBLAS product
template <bool BF>
__global__ void k_widen_h16(const uint16_t* W, float* out, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = h16_f32<BF>(W[i]);
}
unsigned rows8(int n) { return (unsigned) ((n + 7) / 8); }
/// GDN gate / beta in place for T rows of HV: alpha -> softplus(alpha + dt) * ssm_a, beta -> sigmoid(beta).
__global__ void k_gdn_gb(float* alpha, const float* dt, const float* ssm_a, float* beta, int HV, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HV * T) return;
    const int h = i % HV;
    alpha[i] = softplus(alpha[i] + dt[h]) * ssm_a[h];
    beta[i] = sigm(beta[i]);
}

/// Batch rows (several sessions decoded in one window, one token each): row t reads and writes the cache of session
/// slot[t] at cell[t]; its rotary position is cell[t] + delta[t].  cell / slot / delta null: one session, the rows are
/// its consecutive cells *pos0 + t (the prompt, a verify window, a decode step).  The cache is the layer's pool (shared
/// by the sessions, q36a::kPageCells-cell pages): a session's cells through its page table - pg (one session), or pgs
/// (batch rows: each session's, by slot[t]).
struct RowSel {
    const int32_t* cell = nullptr;   // device [T]
    const int32_t* slot = nullptr;   // device [T]
    const int32_t* delta = nullptr;  // device [T]
    const int32_t* pg = nullptr;               // device [ctx / page]: the session's page table (logical page -> physical)
    const int32_t* const* pgs = nullptr;       // device [n_sessions]: every session's page table (batch rows)
    // Qwen4's QSA selection (q4x_kernels.cuh k_idx_select): bit c of sel[row * sel_words + c / 32] set when the row
    // attends to cell c; null: every cell up to the row's position
    const uint32_t* sel = nullptr;
    int sel_words = 0;
    // LAMINA_Q4X_ATT_PLIST: the decode attention's page list (q4x::k_sel_pages), one for the window's rows (cell
    // null) or one a row: pages plist[li * plist_stride + i], i < pcount[li]; null: every page up to the position
    const int32_t* plist = nullptr;
    const int32_t* pcount = nullptr;
    int plist_stride = 0;
};
/// Row t's page table
__device__ __forceinline__ const int32_t* row_pages(const RowSel& rs, int t) { return rs.pgs ? rs.pgs[rs.slot[t]] : rs.pg; }
static_assert(kChunkCells == q36a::kPageCells, "a decode attention chunk is one page of the pooled cache");

/// Whole pages of a pool from one session's pages to another's (copy_session): grid (pages, heads), 256 threads; page p
/// of head h is the bytes [h * head_bytes + page * page_bytes, + page_bytes), page from[p] copied to page to[p].
__global__ void k_copy_pages(uint8_t* base, size_t head_bytes, size_t page_bytes, const int32_t* from, const int32_t* to) {
    const size_t h = blockIdx.y * head_bytes;
    const uint4* s = reinterpret_cast<const uint4*>(base + h + (size_t) from[blockIdx.x] * page_bytes);
    uint4* d = reinterpret_cast<uint4*>(base + h + (size_t) to[blockIdx.x] * page_bytes);
    for (size_t i = threadIdx.x; i < page_bytes / 16; i += blockDim.x) d[i] = s[i];
}

/// K and V in q8_0 (--kv q8_0): a KV head's cell is a row of its 256 values in int8, then its eight 32-value blocks'
/// scales in FP16 (llama.cpp's q8_0 rounding: d = amax / 127, q = round(x / d)), 272 bytes against FP16's 512.
constexpr int kKvQ8Row = 256 + 8 * 2;
static_assert(kKvQ8Row == q36a::kQ8Row, "the prompt attention reads the same rows");
/// Value i of a q8_0 row, from the lanes of i's warp (each warp a 32-value block)
__device__ __forceinline__ void q8_put(uint8_t* row, int i, float v) {
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    row[i] = (uint8_t) (int8_t) roundf(v * id);
    if ((i & 31) == 0) reinterpret_cast<__half*>(row + 256)[i >> 5] = __float2half(d);
}
/// The attention layer's per-token preparation for T rows at positions *pos0 + t: q (from the [q | gate] pairs) and k
/// RMS-normed per head with their weights, NEOX RoPE over the first n_rot dims, k / v into the cache (FP16, or q8_0
/// rows with `q8`), the gate kept.
/// Rotary position of a cell: the cell itself (text) plus *rdelta (what the pictures before a text run did not use
/// of their cells, see mrope), or, with `mtab` (a request's prompt cells, device int32 [cell][3] = t, h, w), the
/// interleaved M-RoPE position (llama.cpp's IMROPE with sections 11 / 11 / 10: pair p takes stream p % 3).
/// kc / vc: the layer's pools ([HKV][stride][row]); the row's cell at its physical cell (its session's page table).
/// grid (H + HKV, T), block 256 (HD <= 256; 256 with `q8`).
__global__ void k_attn_prep(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                            float* q, float* gate, __half* kc, __half* vc, int H, int HKV, int HD, int n_rot,
                            const int32_t* pos0, int stride, float base, float eps, const int32_t* rdelta,
                            const int32_t* mtab, RowSel rs, bool q8) {
    __shared__ float sh[kThreads];
    __shared__ float buf[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    __syncthreads();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? __ldg(mtab + (size_t) pos * 3 + p % 3) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else {
        const int kh = head - H;
        const float vv = vx[((size_t) t * HKV + kh) * HD + i];
        const size_t at = (size_t) kh * stride + q36a::page_cell(row_pages(rs, t), pos);   // the cell's row in the pool
        if (q8) {
            q8_put(reinterpret_cast<uint8_t*>(kc) + at * kKvQ8Row, i, v);
            q8_put(reinterpret_cast<uint8_t*>(vc) + at * kKvQ8Row, i, vv);
        } else {
            kc[at * HD + i] = __float2half(v);
            vc[at * HD + i] = __float2half(vv);
        }
    }
}

/// Decode attention (flash-decoding) over 256-cell chunks, the query heads of a KV head together: one block per (chunk,
/// KV head, row group), its G = blockDim.x / 32 warps the KV head's query heads, each warp the group's NR rows.  The
/// chunk's K and V (FP16, or q8_0 rows with Q8) are read once, kAttnTile cells at a time, into shared memory as FP32: a warp's lanes score a tile's cells
/// (each lane its cell, the dims in an order rotated by the lane, so no two lanes read one bank), then hold 8 dims each
/// of the rows' accumulators.  Row t sees the cells [0, *pos0 + t] (rows_mode: rs.cell[t] of its session's K / V, one
/// row a block).  Writes the chunk's partial accumulator, max and sum per query row t * H + h (t from t0), which
/// k_attn_merge combines; a chunk past a row's cells writes nothing for it (the merge stops before it).  kc / vc: the
/// layer's pools ([HKV][stride][row]); a chunk is one page of the session's (its page table: rs).
/// grid (n_chunk, HKV, rows_mode ? rows : 1), block 32 * G, dynamic shared attn_dec_smem(G, NR), HD == 256.
constexpr int kAttnTile = 32;
constexpr size_t attn_dec_smem(int G, int NR) { return (size_t) (G * NR + kAttnTile) * 256 * sizeof(float); }
template <int NR, bool Q8>
__global__ void __launch_bounds__(256) k_attn_dec(const float* q, const __half* kc, const __half* vc, const int32_t* pos0,
                                                  int t0, int H, int stride, float scale, int n_chunk, float* pacc,
                                                  float* pm, float* pl, RowSel rs) {
    constexpr int HD = 256;
    extern __shared__ float smem[];
    const int G = (int) blockDim.x / 32, w = (int) threadIdx.x / 32, lane = (int) threadIdx.x % 32;
    const int r0 = t0 + (int) blockIdx.z;   // the block's first row (rows_mode: its only one)
    // with a page list (rs.plist) block x takes the list's x-th page, its partials at slot x; past the count it returns
    const int li = rs.cell ? r0 : 0;
    if (rs.plist && (int) blockIdx.x >= rs.pcount[li]) return;
    const int c = rs.plist ? rs.plist[(size_t) li * rs.plist_stride + blockIdx.x] : (int) blockIdx.x;
    const int kvh = blockIdx.y, h = kvh * G + w;
    int pos[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) pos[r] = rs.cell ? rs.cell[r0 + r] : *pos0 + r0 + r;
    const int p0 = c * kChunkCells;
    const int end = min(p0 + kChunkCells, pos[NR - 1] + 1);   // a later row sees more cells
    if (p0 >= end) return;
    // the chunk's (logical) cells p0 .. are the physical cells pc0 .. of the pool (the chunk is one page)
    const size_t pc0 = (size_t) row_pages(rs, r0)[p0 >> q36a::kPageShift] * kChunkCells;
    float* qs = smem + w * NR * HD;   // this warp's rows' queries
    float* tile = smem + G * NR * HD;
#pragma unroll
    for (int r = 0; r < NR; ++r)
        for (int d = lane; d < HD; d += 32) qs[r * HD + d] = q[((size_t) (r0 + r) * H + h) * HD + d];
    // FP16: 8 halves (16 bytes) a load, widened into two float4; q8_0: 16 values a load, times their block's scale
    const size_t row = Q8 ? kKvQ8Row : HD * sizeof(__half);
    const uint8_t* kb = reinterpret_cast<const uint8_t*>(kc) + (size_t) kvh * stride * row;
    const uint8_t* vb = reinterpret_cast<const uint8_t*>(vc) + (size_t) kvh * stride * row;
    float4* tile4 = reinterpret_cast<float4*>(tile);
    auto widen = [&](const uint8_t* src, size_t base, int n) {   // base: a physical cell
        if constexpr (Q8) {
            for (int i = threadIdx.x; i < n * HD / 16; i += blockDim.x) {
                const uint8_t* r = src + (size_t) (base + i / (HD / 16)) * kKvQ8Row;
                const int part = i % (HD / 16);
                const uint4 u = *reinterpret_cast<const uint4*>(r + part * 16);
                const float d = __half2float(reinterpret_cast<const __half*>(r + HD)[part >> 1]);
                const int8_t* b = reinterpret_cast<const int8_t*>(&u);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    tile4[4 * i + k] = make_float4(b[4 * k] * d, b[4 * k + 1] * d, b[4 * k + 2] * d, b[4 * k + 3] * d);
            }
        } else {
            const uint4* s4 = reinterpret_cast<const uint4*>(src);
            for (int i = threadIdx.x; i < n * HD / 8; i += blockDim.x) {
                const uint4 u = s4[(size_t) base * (HD / 8) + i];
                const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                const float2 c2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
                const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
                tile4[2 * i] = make_float4(a.x, a.y, b.x, b.y);
                tile4[2 * i + 1] = make_float4(c2.x, c2.y, d.x, d.y);
            }
        }
    };
    float m[NR], l[NR], acc[NR][8];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        m[r] = -INFINITY;
        l[r] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[r][k] = 0.f;
    }
    for (int base = p0; base < end; base += kAttnTile) {
        const int n = min(kAttnTile, end - base);
        uint32_t selw[NR];   // QSA: the rows' selected cells of this tile (kAttnTile == 32, tiles 32-aligned)
        if (rs.sel) {
            uint32_t any = 0u;
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                selw[r] = rs.sel[(size_t) (r0 + r) * rs.sel_words + (base >> 5)];
                any |= selw[r];
            }
            if (any == 0u) continue;   // no row attends to these cells: skip their K / V
        }
        __syncthreads();   // the last tile's V is read (and the queries written)
        widen(kb, pc0 + (size_t) (base - p0), n);
        __syncthreads();
        float s[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) s[r] = 0.f;
        if (lane < n) {
            const float* kt = tile + lane * HD;
            for (int i = 0; i < HD; ++i) {
                const int d = (i + lane) & (HD - 1);
                const float kv = kt[d];
#pragma unroll
                for (int r = 0; r < NR; ++r) s[r] += qs[r * HD + d] * kv;
            }
        }
        // the tile's scores into each row's running max, sum and accumulator (online softmax)
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const bool on = !rs.sel || ((selw[r] >> lane) & 1u);
            const float sv = lane < n && base + lane <= pos[r] && on ? s[r] * scale : -INFINITY;
            const float mn = fmaxf(m[r], warp_max(sv));
            const float alpha = mn == -INFINITY ? 1.f : expf(m[r] - mn);
            const float p = sv == -INFINITY ? 0.f : expf(sv - mn);
            l[r] = l[r] * alpha + warp_sum(p);
            m[r] = mn;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[r][k] *= alpha;
            s[r] = p;
        }
        __syncthreads();   // every warp has scored the K tile
        widen(vb, pc0 + (size_t) (base - p0), n);
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            const float4 v0 = tile4[j * (HD / 4) + lane * 2], v1 = tile4[j * (HD / 4) + lane * 2 + 1];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const float p = __shfl_sync(0xffffffffu, s[r], j);
                acc[r][0] += p * v0.x;
                acc[r][1] += p * v0.y;
                acc[r][2] += p * v0.z;
                acc[r][3] += p * v0.w;
                acc[r][4] += p * v1.x;
                acc[r][5] += p * v1.y;
                acc[r][6] += p * v1.z;
                acc[r][7] += p * v1.w;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (p0 > pos[r]) continue;
        const size_t o = (size_t) ((r0 - t0 + r) * H + h) * n_chunk + blockIdx.x;   // (no list: blockIdx.x == c)
        float4* dst = reinterpret_cast<float4*>(pacc + o * HD) + lane * 2;
        dst[0] = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
        dst[1] = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
        if (lane == 0) {
            pm[o] = m[r];
            pl[o] = l[r];
        }
    }
}
using AttnDec = void (*)(const float*, const __half*, const __half*, const int32_t*, int, int, int, float, int, float*,
                        float*, float*, RowSel);
// [q8_0 K / V][rows - 1]
constexpr AttnDec kAttnDec[2][8] = {
    {k_attn_dec<1, false>, k_attn_dec<2, false>, k_attn_dec<3, false>, k_attn_dec<4, false>, k_attn_dec<5, false>,
     k_attn_dec<6, false>, k_attn_dec<7, false>, k_attn_dec<8, false>},
    {k_attn_dec<1, true>, k_attn_dec<2, true>, k_attn_dec<3, true>, k_attn_dec<4, true>, k_attn_dec<5, true>,
     k_attn_dec<6, true>, k_attn_dec<7, true>, k_attn_dec<8, true>}};
using FaPrompt = void (*)(const float*, const __half*, const __half*, const float*, float*, int, int, int, int, float,
                         const int32_t*, const uint32_t*, int, bool);
// [q8_0 K / V][query heads a KV head - 1]
constexpr FaPrompt kFaPrompt[2][8] = {
    {q36a::k_fa_prompt<1, false>, q36a::k_fa_prompt<2, false>, q36a::k_fa_prompt<3, false>, q36a::k_fa_prompt<4, false>,
     q36a::k_fa_prompt<5, false>, q36a::k_fa_prompt<6, false>, q36a::k_fa_prompt<7, false>, q36a::k_fa_prompt<8, false>},
    {q36a::k_fa_prompt<1, true>, q36a::k_fa_prompt<2, true>, q36a::k_fa_prompt<3, true>, q36a::k_fa_prompt<4, true>,
     q36a::k_fa_prompt<5, true>, q36a::k_fa_prompt<6, true>, q36a::k_fa_prompt<7, true>, q36a::k_fa_prompt<8, true>}};
/// The chunks merged, times sigmoid(gate): grid (n_rows), block HD.
__global__ void k_attn_merge(const float* pacc, const float* pm, const float* pl, const float* gate,
                             const int32_t* pos0, int t0, int H, int n_chunk, float* out, RowSel rs) {
    constexpr int HD = 256;
    const int row = blockIdx.x, t = t0 + row / H, h = row % H, d = threadIdx.x;
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    const int nc = (npos + kChunkCells - 1) / kChunkCells;
    if (rs.plist) {   // the listed pages (slot j: page lst[j]), ascending, those before the row's end
        // A page between them (no row of the window selects a cell there) had m = -inf, l = 0, acc = +0: weight
        // expf(-inf - M) = +0, so in the loop below it added +0 to num and den - a no-op except that it turns a -0 into +0.
        // That +0 is added once for each gap (twice or more is the same), so the sums keep their bits.
        const int li = rs.cell ? t : 0, n = rs.pcount[li];
        const int32_t* lst = rs.plist + (size_t) li * rs.plist_stride;
        float M = -INFINITY;
        for (int j = 0; j < n && lst[j] < nc; ++j) M = fmaxf(M, pm[(size_t) row * n_chunk + j]);
        float num = 0.f, den = 0.f;
        int prev = -1;
        for (int j = 0; j < n; ++j) {
            const int c = lst[j];
            if (c >= nc) break;
            if (c > prev + 1) {
                num = __fadd_rn(num, 0.f);
                den = __fadd_rn(den, 0.f);
            }
            const size_t o = (size_t) row * n_chunk + j;
            const float w = expf(pm[o] - M);
            num += w * pacc[o * HD + d];
            den += w * pl[o];
            prev = c;
        }
        if (prev < nc - 1) {
            num = __fadd_rn(num, 0.f);
            den = __fadd_rn(den, 0.f);
        }
        const size_t gi = ((size_t) t * H + h) * HD + d;
        out[gi] = num / den * sigm(gate[gi]);
        return;
    }
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, pm[(size_t) row * n_chunk + c]);
    float num = 0.f, den = 0.f;
    for (int c = 0; c < nc; ++c) {
        const size_t o = (size_t) row * n_chunk + c;
        const float w = expf(pm[o] - M);
        num += w * pacc[o * HD + d];
        den += w * pl[o];
    }
    const size_t gi = ((size_t) t * H + h) * HD + d;
    out[gi] = num / den * sigm(gate[gi]);
}

/// The routed entries (T tokens x K picks, entry e = t * K + k) grouped per expert, on the device: one group per
/// expert used (ascending id), its blob address, its entries in entry order.  One block.
__global__ void k_group(const int32_t* ids, int n_ent, int K_, int n_expert, const uint8_t* blobs, unsigned long long blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                        int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) x * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// k_group for the hybrid mode: only the entries whose expert has a VRAM slot (slot_of[x] >= 0) are grouped, each
/// group's blob at blobs + slot * blob; the others are the CPU pool's (their rows come from k_merge_cpu).  One block.
__global__ void k_group_hy(const int32_t* ids, int n_ent, int K_, int n_expert, const int32_t* slot_of,
                           const uint8_t* blobs, unsigned long long blob, unsigned long long* grp_ptr, int32_t* grp_start,
                           int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x)
        if (slot_of[ids[e]] >= 0) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) slot_of[x] * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            if (slot_of[ids[e]] < 0) continue;
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// The CPU pool's expert rows into the entries' rows: parts[e] = cpu[e] where miss[e].  grid (n_ent), block 256.
__global__ void k_merge_cpu(float* parts, const float* cpu, const int32_t* miss, int n) {
    const int e = blockIdx.x;
    if (!miss[e]) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) parts[(size_t) e * n + i] = cpu[(size_t) e * n + i];
}

/// Picture rows over the embeddings of a chunk: x[r] = img[map[r]] for the rows with map[r] >= 0 (the rows of a picture's
/// <|image_pad|> cells).  grid (T), block 256.
/// *p = v (a position for the stream's next kernels, without the pinned staging a later chunk would reuse)
__global__ void k_set_i32(int32_t* p, int32_t v) { *p = v; }
/// p[i] = v0 + i * step for i < n (a prompt group's chunk positions), one block
__global__ void k_set_seq(int32_t* p, int32_t v0, int32_t step, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) p[i] = v0 + i * step;
}
__global__ void k_put_rows(float* x, const float* img, const int32_t* map, int n) {
    const int r = blockIdx.x;
    const int m = map[r];
    if (m < 0) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[(size_t) r * n + i] = img[(size_t) m * n + i];
}

/// The prompt's routed entries sorted by expert for MMQ: bounds[x] .. bounds[x + 1] are expert x's rows; sorted row r
/// holds entry dst[r] (= t * K + k, the row of the per-slot outputs) of token src[r].  The order inside an expert is the
/// atomics' (no output depends on it: every row's products are its own).  cnt / cur: n_expert ints of scratch.
__global__ void k_route_count(const int32_t* ids, int n_ent, int32_t* cnt) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_ent) atomicAdd(&cnt[ids[e]], 1);
}
__global__ void k_route_scan(const int32_t* cnt, int n_expert, int32_t* bounds, int32_t* cur, int32_t* max_rows) {
    if (threadIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int x = 0; x < n_expert; ++x) {
        bounds[x] = pos;
        cur[x] = pos;
        pos += cnt[x];
        mx = max(mx, cnt[x]);
    }
    bounds[n_expert] = pos;
    *max_rows = mx;
}
__global__ void k_route_scatter(const int32_t* ids, int n_ent, int K_, int32_t* cur, int32_t* dst, int32_t* src,
                                int32_t* inv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_ent) return;
    const int r = atomicAdd(&cur[ids[e]], 1);
    dst[r] = e;
    src[r] = e / K_;
    inv[e] = r;   // entry e's sorted row: where its down product lands
}

/// The probability of the largest of n logits under their softmax, 1 / sum(exp(l - max)): one block (blockDim a
/// multiple of 32, up to 1024)
__global__ void k_pmax(const float* lg, int n, float* out) {
    __shared__ float sm[32], ss[32];
    auto merge = [](float& m, float& s, float m2, float s2) {   // two (max, sum of exp(l - max)) into one
        const float mn = fmaxf(m, m2);
        s = (m == -INFINITY ? 0.f : s * expf(m - mn)) + (m2 == -INFINITY ? 0.f : s2 * expf(m2 - mn));
        m = mn;
    };
    float m = -INFINITY, s = 0.f;
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) merge(m, s, lg[i], 1.f);
    for (int o = 16; o > 0; o >>= 1) merge(m, s, __shfl_xor_sync(0xffffffffu, m, o), __shfl_xor_sync(0xffffffffu, s, o));
    const int w = (int) threadIdx.x / 32, l = (int) threadIdx.x % 32;
    if (l == 0) {
        sm[w] = m;
        ss[w] = s;
    }
    __syncthreads();
    if (w != 0) return;
    m = l < (int) blockDim.x / 32 ? sm[l] : -INFINITY;
    s = l < (int) blockDim.x / 32 ? ss[l] : 0.f;
    for (int o = 16; o > 0; o >>= 1) merge(m, s, __shfl_xor_sync(0xffffffffu, m, o), __shfl_xor_sync(0xffffffffu, s, o));
    if (l == 0) *out = s > 0.f ? 1.f / s : 0.f;
}

/// The greedy pick of one logits row: out = argmax (lowest id on ties).  Stage 1: `gridDim.x` blocks each write the
/// best of their stride into (pv, pi); stage 2 (one block, n = the stage-1 block count) reads those.
__global__ void k_argmax(const float* x, int n, int32_t* out, float* pv, int32_t* pi, bool stage2) {
    __shared__ float bv[kThreads];
    __shared__ int bi[kThreads];
    // row blockIdx.y: its logits (stage 1, n = the vocabulary) and its kArgBlocks partials
    x += (size_t) blockIdx.y * (stage2 ? 0 : n);
    pv += (size_t) blockIdx.y * 128;
    pi += (size_t) blockIdx.y * 128;
    out += blockIdx.y;
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (stage2) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (pv[i] > v || (pv[i] == v && pi[i] < id)) { v = pv[i]; id = pi[i]; }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            if (x[i] > v) { v = x[i]; id = i; }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = id;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (stage2) *out = bi[0] == 0x7fffffff ? -1 : bi[0];   // -1: no finite logit (a NaN row)
        else { pv[blockIdx.x] = bv[0]; pi[blockIdx.x] = bi[0]; }
    }
}
constexpr int kArgBlocks = 128;   // (the row stride of k_argmax's partials)

unsigned grid1(int64_t n, int b = kThreads) { return (unsigned) ((n + b - 1) / b); }

/// out[t][o] = W[o] . x[t] in FP32 for a prompt chunk's small F32 projections (the router, the GDN alpha / beta,
/// the shared expert's gate: n_out <= 256): a (16 TM) x 64 output tile per block, K in steps of 16 through shared
/// memory, TM x 4 outputs per thread (TM = 4 for the router, 1 for the 32-wide alpha / beta: more blocks).  hipBLAS
/// picked 8 x 8 / 16 x 16 tiles for these shapes (~10% of a prompt).  K % 4 == 0.
template <int TM>
__global__ void __launch_bounds__(256) k_sgemm_nt(const float* __restrict__ W, const float* __restrict__ x,
                                                  float* __restrict__ out, int K, int n_out, int T, int ldo, int kz) {
    constexpr int BM = 16 * TM, BN = 64, BK = 16;
    const int kb = blockIdx.z * kz, ke = min(K, kb + kz);   // split-K: this block's K range, its own partial
    out += (size_t) blockIdx.z * T * ldo;
    __shared__ float As[BK][BM + 4], Bs[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tm = (tid / 16) * TM, tn = (tid % 16) * 4;
    const int lr = tid / 4, lk = (tid % 4) * 4;   // this thread's loads: row lr of each tile, k lk .. lk + 3
    float acc[TM][4] = {};
    for (int k0 = kb; k0 < ke; k0 += BK) {
        if (lr < BM) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + lr < T && k0 + lk < ke) a = *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr) * K + k0 + lk);
            As[lk][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        }
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n0 + lr < n_out && k0 + lk < ke) b = *reinterpret_cast<const float4*>(W + (size_t) (n0 + lr) * K + k0 + lk);
        Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ar[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = As[k][tm + i];
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tn]);
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (m0 + tm + i < T && n0 + tn + j < n_out) out[(size_t) (m0 + tm + i) * ldo + n0 + tn + j] = acc[i][j];
}

/// out[i] = the sum of the split-K partials part[z][i] in order (deterministic), n values each.
__global__ void k_sum_splits(const float* part, float* out, int64_t n, int splits) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.f;
    for (int z = 0; z < splits; ++z) a += part[(size_t) z * n + i];
    out[i] = a;
}

/// x f32 -> FP16 bits (the prompt GEMMs' activations).
__global__ void k_to_f16(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

/// The GDN conv for T tokens in ONE launch (the prompt): one block per 128-channel head, thread = channel, the
/// 3-entry history carried in registers across the tokens and written back at the end; SiLU, then the L2 norm of the
/// q/k heads (block < qk_heads) per token - fused_gdn_conv_l2's arithmetic, token after token.  History [channel][3].
__global__ void __launch_bounds__(128) k_conv_seq(float* hist, const float* qkv, const float* w, float* h, int C,
                                                  int qk_heads, float eps, int T, bool write,
                                                  float* const* hist_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                  const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    __shared__ float part[4];
    if (hist_tab) {   // batch rows, grid y = group: group g's history is session slot_rows[g]'s; its rows are
                      // grow0[g] .. + gcnt[g] - 1 (one row at row g when there are no group arrays)
        const int g = blockIdx.y, r0 = grow0 ? grow0[g] : g;
        hist = hist_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        qkv += (size_t) r0 * C;
        h += (size_t) r0 * C;
    }
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    // TILE mode (a prompt chunk: grid y > 1, no batch tables): the tiles of kConvTile tokens run side by side.  A tile's history
    // is the three inputs before its first token (exactly the values the sequential loop carries); tile 0 reads the old history,
    // and, as the only writer, stores the new one: the last three of (old history, inputs).  The arithmetic per token is the same.
    int t_first = 0, t_end = T;
    const bool tiled = hist_tab == nullptr && gridDim.y > 1;
    if (tiled) {
        t_first = (int) blockIdx.y * kConvTile;
        t_end = min(T, t_first + kConvTile);
        if (t_first == 0 && write) {
            const float o0 = v0, o1 = v1, o2 = v2;
            const float old3[3] = {o0, o1, o2};
            for (int k = 0; k < 3; ++k) {
                const int idx = T - 3 + k;
                hist[c * 3 + k] = idx >= 0 ? qkv[(size_t) idx * C + c] : old3[idx + 3];
            }
        }
        if (t_first > 0) {
            v0 = qkv[(size_t) (t_first - 3) * C + c];
            v1 = qkv[(size_t) (t_first - 2) * C + c];
            v2 = qkv[(size_t) (t_first - 1) * C + c];
        }
        if (t_first >= T) return;
    }
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = (int) blockIdx.x < qk_heads;
    for (int t = t_first; t < t_end; ++t) {
        const float x = qkv[(size_t) t * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = sum / (1.0f + __expf(-sum));
        if (qk) {
            y *= rsqrtf(block128_sum(y * y, part) + eps);
            __syncthreads();   // every thread has read `part` before the next token writes it
        }
        h[(size_t) t * C + c] = y;
    }
    if (!write || tiled) return;   // a verify window: the history is commit()'s to move; tiles: tile 0 stored it
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

/// The GDN output gate: SiLU (Qwen3.6, Qwen3.8-27B) or, for Qwen4 (q4x), sigmoid ("the one numerical difference from
/// Qwen3.5's GDN" in llama.cpp's qwen4exp.cpp).  Set per device by Engine::init.
__device__ int g_gdn_sig = 0;
__device__ __forceinline__ float q4x_zgate(float zz) {
    return g_gdn_sig ? 1.0f / (1.0f + __expf(-zz)) : zz / (1.0f + __expf(-zz));
}

/// The gated delta rule + SiLU-gated norm for T tokens in ONE launch (the prompt): fused_gdn_step_norm's kernel
/// (block = one V head, 128 columns x 4 row groups, state [row][head][col]) with its 32 state rows per thread kept in
/// registers across the tokens.  h (T, C) = q | k | v, gate / beta (T, HV), z / y (T, ZV).
__global__ void __launch_bounds__(512) k_gdn_seq(float* state, const float* h, int C, const float* gate,
                                                 const float* beta, const float* z, const float* gamma, float eps,
                                                 float* y, int h_k, int h_v, int T, bool write,
                                                 float* const* state_tab = nullptr, const int32_t* slot_rows = nullptr,
                                                 const int32_t* grow0 = nullptr, const int32_t* gcnt = nullptr) {
    constexpr int S = 128, RG = 4, RPG = 32;
    if (state_tab) {   // batch rows, grid y = group (see k_conv_seq)
        const int g = blockIdx.y, r = grow0 ? grow0[g] : g;
        state = state_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        h += (size_t) r * C;
        gate += (size_t) r * h_v;
        beta += (size_t) r * h_v;
        z += (size_t) r * h_v * S;
        if (y) y += (size_t) r * h_v * S;
    }
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { sk[tid] = ht[h_k * S + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0 && y != nullptr) {   // (the commit runs without outputs)
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * ZV + head * S + col];
            y[(size_t) t * ZV + head * S + col] = oc * scale * gamma[col] * q4x_zgate(zz);
        }
        __syncthreads();   // sk / sq / the reductions are rewritten by the next token
    }
    if (!write) return;   // a verify window: the state is commit()'s to write
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

/// The prompt's gated delta rule with more parallelism: a state column's update needs only that column (kv, delta and
/// the output o all reduce over the rows), so a V head splits into kGdnColGroups blocks of 128 / kGdnColGroups columns,
/// each with 16 row groups of 8 rows (512 threads, 8 state values per thread in registers).  Writes the raw outputs
/// o (T, HV * 128); k_gdn_norm applies the SiLU-gated RMS norm.  grid (HV, kGdnColGroups), block (32, 16).
constexpr int kGdnColGroups = 4;
__global__ void __launch_bounds__(512) k_gdn_seq_cols(float* state, const float* h, int C, const float* gate,
                                                      const float* beta, float* o_raw, int h_k, int h_v, int T) {
    constexpr int S = 128, NC = S / kGdnColGroups, RG = 16, RPG = S / RG;
    // two barriers per token (was three): sk / sq are double-buffered, and the output sum of token t is done after token t + 1's first
    // barrier, off the chain of the recurrence (red_o is read between that barrier and the next one, written after it)
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][NC];
    __shared__ float red_o[RG][NC];
    const int head = blockIdx.x, cl = threadIdx.x, rg = threadIdx.y, tid = rg * NC + cl;
    const int col = blockIdx.y * NC + cl;
    const int qh = head % h_k;
    float sv[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) sv[r] = base[r * row_stride];
    // the next token's inputs are loaded while this one is computed (the loads were the head of every iteration)
    float nsk = 0.0f, nsq = 0.0f, nvv = 0.0f, ngate = 0.0f, nbeta = 0.0f;
    auto load = [&](int t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { nsk = ht[h_k * S + qh * S + tid]; nsq = ht[qh * S + tid]; }
        nvv = ht[2 * h_k * S + head * S + col];
        ngate = gate[(size_t) t * h_v + head];
        nbeta = beta[(size_t) t * h_v + head];
    };
    if (T > 0) load(0);
    for (int t = 0; t < T; ++t) {
        const int par = t & 1;
        if (tid < S) { sk[par][tid] = nsk; sq[par][tid] = nsq; }
        const float vcur = nvv, gcur = ngate, bcur = nbeta;
        if (t + 1 < T) load(t + 1);
        __syncthreads();
        if (t > 0 && rg == 0) {   // token t - 1's output
            float oc = 0.0f;
#pragma unroll
            for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
            o_raw[(size_t) (t - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
        }
        const float g = __expf(gcur);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(sv[r], sk[par][rg * RPG + r], kv);
        red_kv[rg][cl] = kv;
        __syncthreads();
        float kv_col = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) kv_col += red_kv[i][cl];
        const float delta = (vcur - g * kv_col) * bcur;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            sv[r] = fmaf(g, sv[r], sk[par][rg * RPG + r] * delta);
            o = fmaf(sv[r], sq[par][rg * RPG + r], o);
        }
        red_o[rg][cl] = o;
    }
    __syncthreads();
    if (T > 0 && rg == 0) {   // the last token's output
        float oc = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
        o_raw[(size_t) (T - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = sv[r];
}
/// y = rms(o) * gamma * SiLU(z) per (token, V head): grid (HV, T), block 128.
__global__ void __launch_bounds__(128) k_gdn_norm(const float* o_raw, const float* z, const float* gamma, float eps,
                                                  float* y, int h_v) {
    __shared__ float part[4];
    const size_t i = ((size_t) blockIdx.y * h_v + blockIdx.x) * 128 + threadIdx.x;
    const float oc = o_raw[i];
    const float scale = rsqrtf(block128_sum(oc * oc, part) / 128.0f + eps);
    const float zz = z[i];
    y[i] = oc * scale * gamma[threadIdx.x] * q4x_zgate(zz);
}

// ------------------------------------------------------------------------------------------------ the model
struct Mat {
    const uint8_t* d = nullptr;   // device, GGUF blocks
    int type = -1;
    int n_in = 0, n_out = 0;
};

struct Layer {
    bool attn = false;
    const float *attn_norm = nullptr, *post_norm = nullptr;
    // GDN
    Mat qkv, zg, ssm_out;
    const float *alpha = nullptr, *beta = nullptr, *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *ssm_norm = nullptr;
    // attention
    Mat wq, wk, wv, wo;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // MoE
    const float* router = nullptr;   // [n_expert][N] f32
    float* router_ext = nullptr;     // the same with the shared expert's gate row appended: [n_expert + 1][N]
    Mat sh_gate, sh_up, sh_down;
    const float* sh_gate_inp = nullptr;   // [N]
    Mat ffn_gate, ffn_up, ffn_down;       // the dense FFN of a qwen35 layer (no router, no experts)
    K::NativeExpertLayout L;
    uint8_t* blobs = nullptr;   // n_expert blobs, `stride` bytes apart (L.bytes rounded up to whole blocks of every
    size_t stride = 0;          // part's type, so MMQ can step over them by blocks), then kMmqTail zero bytes
                                // (hybrid mode: n_slots slots, see place_experts)
    // the GGUF's expert tensors in the mapped file, until place_experts has built the blobs from them
    const uint8_t *src_g = nullptr, *src_u = nullptr, *src_d = nullptr;
    size_t src_gsz = 0, src_dsz = 0;
    uint8_t* hblobs = nullptr;  // hybrid mode: every expert's blob in host memory, `stride` apart
    int n_slots = 0;            // hybrid mode: the experts resident in VRAM
    // Qwen4 (Model::q4x): the hyper-connection mixers before the mixer and before the MoE (norm gammas [kHc][N]; the
    // down + inject rows as one matrix [hc_lr + kHc rows]; up [hc_dim rows]), and the PLE module on its layer
    const float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;
    Mat hc_attn_di, hc_attn_up, hc_ffn_di, hc_ffn_up;
    bool ple = false;
    const float *ple_key = nullptr, *ple_value = nullptr;   // f32 [hc_dim][N], [N][N] (the file's BF16, widened)
    const float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr, *ple_conv = nullptr;   // [kHc][N] x3, [hc_dim][4]
    // Qwen4 QSA indexer (attention layers): projections widened to f32 ([heads * 128][N], [128][N]) and norms [128]
    const float *idx_q = nullptr, *idx_k = nullptr, *idx_qn = nullptr, *idx_kn = nullptr;
    // LAMINA_Q4X_IDX16=1 (opt-in): the projections as the file stores them when it stores them in 16 bits
    // (BF16 or F16; idx_q / idx_k then stay null), read by k_gemv_h16, which widens each weight exactly as upload_f32
    // did and sums in k_gemv_f32's order
    const uint16_t *idx_q16 = nullptr, *idx_k16 = nullptr;
    bool idx16_bf = true;   // idx_q16 / idx_k16: BF16 (else F16)
    bool has_idx() const { return idx_q != nullptr || idx_q16 != nullptr; }
};

struct Model {
    lamina::core::ModelGeometry g;
    bool moe = true;                           // qwen35moe: the routed and shared experts; qwen35: a dense FFN
    std::shared_ptr<lamina::GgufModel> file;   // mapped until the experts are placed (after the engine's buffers)
    bool hybrid = false;                       // not every expert fits in VRAM: slots + the CPU pool
    bool kv_q8 = false;                        // --kv q8_0: K and V in q8_0 rows (kKvQ8Row), else FP16
    /// A KV head's cell of K or V, in bytes
    size_t kv_row() const { return kv_q8 ? (size_t) kKvQ8Row : (size_t) g.head_dim * sizeof(__half); }
    // the GGUF-native MTP block (blk.<n_layers>, loaded with --mtp): eh_proj over [enorm(e) | hnorm(h)], then an
    // attention + MoE layer, shared_head_norm, the main head
    bool has_mtp = false;
    Layer mtp;
    Mat eh_proj;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_shnorm = nullptr;
    int64_t top_k = 8;
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64;
    std::vector<Layer> layers;
    const float* out_norm = nullptr;
    // Qwen4-35B-A3B (qwen4exp at 2048 wide, NOT the Flash-Next path's compiled shape): hyper-connections on every layer,
    // the head's mixer in place of output_norm, the PLE n-gram table (in host memory, mapped for the device)
    bool q4x = false;
    int hc_lr = 0;                              // hyper_connection.low_rank
    const float* hc_head_norm = nullptr;        // output_hc_norm [kHc][N]
    Mat hc_head_down, hc_head_up;               // output_hc_down [hc_lr rows], output_hc_up [hc_dim rows]
    int ple_layer = -1;
    q4x::PleHash ple_hash{};
    uint8_t* ple_tab = nullptr;                 // the engram rows, pinned and mapped (cudaHostAllocMapped | Portable)
    size_t ple_tab_bytes = 0;
    int64_t res_width() const { return q4x ? (int64_t) q4x::kHc * g.n_embd : g.n_embd; }   // a residual row's floats
    // Qwen4 QSA: on when the context exceeds what dense attention computes exactly (top_k + block - 1 cells)
    bool qsa = false;
    int idx_blk = 4, idx_ntop = 512, idx_heads = 4;
    const float* mtp_hc_head_norm = nullptr;   // Qwen4's MTP block: its hyper-connection head
    Mat mtp_hc_head_down, mtp_hc_head_up;
    Mat head;
    const uint8_t* embd = nullptr;
    const uint8_t* embd_mtp = nullptr;   // the MTP block's: embd, or its copy on the last stage's GPU
    int embd_type = -1;
    size_t embd_row = 0;
    int64_t embd_rows = 0;
    // the layer split (--second-gpu): stage s runs the layers below stage_end[s] (from stage_end[s - 1]) on GPU
    // stage_dev[s]; the embedding is on the first stage's GPU, the output norm, the head and the MTP block on the last's
    std::vector<int> stage_dev;
    std::vector<size_t> stage_end;
    int dev_of(int64_t l) const {
        for (size_t i = 0; i < stage_end.size(); ++i)
            if ((size_t) l < stage_end[i]) return stage_dev[i];
        return stage_dev.back();   // the MTP block (index n_layers)
    }
};

constexpr size_t kMmqTail = 4096;
size_t gcd_sz(size_t a, size_t b) { return b ? gcd_sz(b, a % b) : a; }
size_t lcm_sz(size_t a, size_t b) { return a / gcd_sz(a, b) * b; }
size_t block_bytes(int type) {
    int be = 0, bb = 0;
    return lamina::block_geometry((uint32_t) type, be, bb) ? (size_t) bb : 1;
}   // zeroed bytes after the last expert (MMQ reads a little past a matrix)

size_t row_bytes(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!lamina::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE binary16 -> f32 by hand. __ushort_as_half is a __device__ intrinsic and
// upload_f32 runs on the host, so a CUDA toolkit older than 12.5 refuses the
// call; widen the bits here instead, the way bf16_to_f32 does.
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t exponent = (h >> 10) & 0x1f;
    const uint32_t mantissa = h & 0x3ff;
    uint32_t u;
    if (exponent == 0) {
        if (mantissa == 0) {
            u = sign;                                               // +-0
        } else {
            uint32_t m = mantissa, shift = 0;                        // subnormal: normalize it
            while ((m & 0x400) == 0) {
                m <<= 1;
                ++shift;
            }
            u = sign | ((uint32_t) (127 - 14 - shift) << 23) | ((m & 0x3ff) << 13);
        }
    } else if (exponent == 0x1f) {
        u = sign | 0x7f800000u | (mantissa << 13);                   // inf / nan
    } else {
        u = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// A tensor as f32 on the device (F32 as it is, BF16 / F16 widened).
float* upload_f32(const lamina::TensorInfo& t, const uint8_t* src) {
    std::vector<float> h((size_t) t.elements());
    if (t.type == 0) std::memcpy(h.data(), src, h.size() * 4);
    else if (t.type == 30)
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 1)   // F16
        for (size_t i = 0; i < h.size(); ++i)
            h[i] = f16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 8 && h.size() % 32 == 0) {
        // Q8_0 (the Q8_0 file stores ssm_alpha / ssm_beta so): blocks of an fp16 scale and 32 int8, widened here
        for (size_t b = 0; b < h.size() / 32; ++b) {
            const uint8_t* q = src + b * 34;
            const float d = f16_to_f32((uint16_t) (q[0] | (q[1] << 8)));
            for (int j = 0; j < 32; ++j) h[b * 32 + j] = d * (float) (int8_t) q[2 + j];
        }
    } else {
        std::fprintf(stderr, "lamina: %s is %s, expected F32, BF16, F16 or Q8_0\n", t.name.c_str(), t.type_name());
        throw Fatal{1};
    }
    float* d = nullptr;
    CK(dmalloc(&d, h.size() * 4));
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

/// About the bytes Engine::init's buffers take per row of a prompt chunk.
uint64_t buffer_bytes_per_row(const Model& m) {
    const auto& g = m.g;
    const uint64_t N = g.n_embd, C = g.ssm_conv_channels, VD = g.ssm_value_dim, HQ = g.n_head * g.head_dim;
    const uint64_t FW = m.moe ? g.n_ff_shexp : g.n_ff, Kp = m.moe ? m.top_k : 1;
    const uint64_t max_in = std::max<uint64_t>({2 * N, VD, HQ, FW});
    const uint64_t floats = 6 * N + 2 * C + 2 * VD + 2 * g.n_head_kv * g.head_dim + 5 * HQ + 3 * FW + (Kp + 2) * N +
                            (g.n_expert + 1);
    uint64_t bytes = 4 * floats + 2 * max_in + 3 * max_in;   // + the FP16 and q8_1 images of a projection's input
    if (m.moe) bytes += Kp * (12 * (uint64_t) g.n_ff + 2 * N + 2 * g.n_ff);   // the prompt experts' MMQ buffers
    if (m.q4x) {   // the wide residual, the mixers' buffers, the PLE buffers, and the wider projection inputs (hc_dim)
        const uint64_t HW = (uint64_t) q4x::kHc * N, LR = (uint64_t) m.hc_lr;
        bytes += 4 * ((HW - N) + 2 * HW + 2 * LR + 2 * q4x::kHc + 2 * N + 3 * HW) + 5 * HW;
    }
    return bytes;
}

/// The layer split: one stage on the current GPU without --second-gpu; with `split`, its layer counts; else the fewest
/// of `devs`, in order, that hold the model: the layers in order, each stage taking what its GPU holds (its free VRAM
/// less the engine's buffers at a `chunk`-token prompt chunk and 1.5 GiB: a layer's tensors, the attention layers'
/// K / V at `ctx` cells; the first stage's the embedding, the last's the head and the MTP block) but a layer for each
/// later stage, and the last the rest. A model with experts that no split holds runs on the first GPU alone (hybrid).
bool plan_stages(Model& m, const lamina::GgufModel& gm, const std::vector<int>& devs, const std::vector<int>& split,
                 int ctx, int chunk, std::string& err) {
    const auto& g = m.g;
    const size_t nl = (size_t) g.n_layers;
    m.stage_dev = devs;
    m.stage_end.clear();
    if (devs.size() == 1) {
        m.stage_end.push_back(nl);
        return true;
    }
    if (!split.empty()) {
        if (split.size() != devs.size()) {
            err = "--layer-split takes a layer count for every GPU (" + std::to_string(devs.size()) + ")";
            return false;
        }
        size_t end = 0;
        for (const int c : split) {
            if (c < 1) {
                err = "--layer-split: every GPU takes at least one layer";
                return false;
            }
            end += (size_t) c;
            m.stage_end.push_back(end);
        }
        if (end != nl) {
            err = "--layer-split: the counts add up to " + std::to_string(end) + " layers, the model has " + std::to_string(nl);
            return false;
        }
        return true;
    }
    std::vector<uint64_t> cost(nl + 1, 0);   // per layer (the MTP block at nl); the rest: the embedding, the head
    uint64_t embd = 0, tail = 0;
    for (size_t si = 0; si < gm.size(); ++si)
        for (const lamina::TensorInfo& t : gm.shard(si).tensors()) {
            const uint64_t b = lamina::tensor_payload_bytes(t);
            if (t.name.rfind("blk.", 0) == 0) {
                const size_t l = (size_t) std::strtoull(t.name.c_str() + 4, nullptr, 10);
                if (l <= nl) cost[l] += b;
            } else if (t.name == "per_layer_token_embd.weight") {
                // the PLE n-gram table: host memory (Qwen4)
            } else if (t.name == "token_embd.weight") {
                embd += b;
            } else {
                tail += b;
            }
        }
    const uint64_t kv = (uint64_t) g.n_head_kv * m.kv_row() * 2 * (uint64_t) ctx;
    for (size_t l = 0; l <= nl; ++l)
        if (l == nl ? m.has_mtp : lamina::core::is_qsa_layer(g, (int64_t) l))
            cost[l] += kv + (m.qsa && l < nl ? (uint64_t) ctx * q4x::kIdxDim * 2 * 5 / 4 : 0);   // + QSA's key caches
    if (m.has_mtp) tail += cost[nl];
    const uint64_t overhead = ((uint64_t) 3 << 29) + (uint64_t) chunk * buffer_bytes_per_row(m);
    std::vector<uint64_t> room(devs.size());
    for (size_t i = 0; i < devs.size(); ++i) {
        size_t fr = 0, tot = 0;
        CK(cudaSetDevice(devs[i]));
        CK(cudaMemGetInfo(&fr, &tot));
        room[i] = fr > overhead ? fr - overhead : 0;
    }
    CK(cudaSetDevice(devs[0]));
    const auto take = [&](size_t n, const std::vector<size_t>& ends) {
        m.stage_dev.assign(devs.begin(), devs.begin() + (std::ptrdiff_t) n);
        m.stage_end = ends;
        for (size_t i = n; i < devs.size(); ++i) {   // the GPUs left out: the context the query made goes
            CK(cudaSetDevice(devs[i]));
            CK(cudaDeviceReset());
        }
        CK(cudaSetDevice(devs[0]));
    };
    for (size_t n = 1; n <= devs.size(); ++n) {
        std::vector<size_t> ends;
        size_t l = 0;
        bool stuck = false;   // a GPU before the last holds no layer: more GPUs do not help
        for (size_t i = 0; i < n; ++i) {
            const uint64_t fixed = (i == 0 ? embd : 0) + (i + 1 == n ? tail : 0);
            const uint64_t r = room[i] > fixed ? room[i] - fixed : 0;
            const size_t first = l;
            if (i + 1 == n) {
                uint64_t need = 0;
                for (; l < nl; ++l) need += cost[l];
                if (need > r) {
                    err = "the GPUs do not hold the model at a context of " + std::to_string(ctx) + ", the last needing " +
                          std::to_string(need >> 20) + " MiB of its " + std::to_string(r >> 20) + " MiB of room";
                    break;
                }
            } else {
                for (uint64_t used = 0; l + (n - 1 - i) < nl && used + cost[l] <= r; ++l) used += cost[l];
                if (l == first) {
                    err = "GPU " + std::to_string(devs[i]) + " holds no layer";
                    stuck = true;
                    break;
                }
            }
            ends.push_back(l);
        }
        if (ends.size() == n) {
            take(n, ends);
            if (n == 1) std::fprintf(stderr, "lamina: GPU %d holds the model: no layer split\n", devs[0]);
            return true;
        }
        if (stuck) break;
    }
    if (m.moe) {   // the split needs every expert in VRAM; one GPU runs the rest of them on the CPU
        take(1, {nl});
        std::fprintf(stderr, "lamina: no layer split, %s: GPU %d runs alone, the CPU computing the experts it lacks\n",
                     err.c_str(), devs[0]);
        return true;
    }
    err += "; a shorter --max-context, --layer-split or another GPU";
    return false;
}

bool load(const std::string& path, Model& m, std::string& err, bool want_mtp, const std::vector<int>& devs,
          const std::vector<int>& split, int ctx, int chunk) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<lamina::GgufModel>(lamina::GgufModel::open(path));
    const lamina::GgufModel& gm = *m.file;
    if (!lamina::core::geometry_from_gguf(gm.meta(), m.g, m.top_k, err)) return false;
    // Qwen4-35B-A3B: a qwen4exp file of another shape than the Flash-Next path's compiled one (2048 wide, 40 layers)
    m.q4x = m.g.family == lamina::ModelFamily::Qwen4Exp && !lamina::core::compiled_geometry_mismatch(m.g).empty();
    if (m.g.family != lamina::ModelFamily::Qwen35Moe && m.g.family != lamina::ModelFamily::Qwen35 && !m.q4x) {
        err = "this path runs Qwen3.6-35B-A3B (qwen35moe), Qwen3.8-27B (qwen35) and Qwen4-35B-A3B (qwen4exp) files";
        return false;
    }
    m.moe = m.g.family == lamina::ModelFamily::Qwen35Moe || m.q4x;
    size_t checked = 0;
    if (m.q4x) {   // its fused tensors (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject) are not in the layout tables
        if (m.g.hc != q4x::kHc || m.g.hc_lr <= 0 || m.g.n_mtp_layers > 1 || m.g.n_embd % 256 != 0) {
            err = "a Qwen4 shape this driver does not take (4 hyper-connection streams, at most one MTP block)";
            return false;
        }
        m.hc_lr = (int) m.g.hc_lr;
    } else if (!lamina::core::check_gguf_layout(gm, m.g, err, &checked)) {
        return false;
    }
    const auto& g = m.g;
    if (g.head_dim != 256 || g.ssm_state_size != 128 || g.ssm_d_conv != 4 || (m.moe && (g.n_expert > 512 || m.top_k > 15)) ||
        g.n_head_kv < 1 || g.n_head % g.n_head_kv != 0 || g.n_head / g.n_head_kv > 8) {
        err = "a geometry this driver's kernels do not take (head 256, state 128, conv 4, <= 512 experts, top-k <= 15, "
              "<= 8 query heads a KV head)";
        return false;
    }
    const std::string p = std::string(lamina::model_family_arch(m.g.family)) + ".";
    if (const lamina::MetaValue* v = gm.meta().get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const lamina::MetaValue* v = gm.meta().get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    if (const lamina::MetaValue* v = gm.meta().get(p + "rope.dimension_count")) m.n_rot = (int) v->u;
    // Qwen4's MTP block has a hyper-connection head this path does not run yet: not loaded (no drafts)
    m.has_mtp = g.n_mtp_layers > 0 && (!m.q4x || want_mtp);   // Qwen4: only with --mtp (VRAM)
    if (m.q4x) {   // QSA past the dense-exact bound (see run_engine)
        const char* qe = std::getenv("LAMINA_Q4X_QSA");
        const char* dl = std::getenv("LAMINA_Q4X_DENSE_LONG");
        m.idx_blk = (int) g.idx_block;
        m.idx_ntop = (int) (g.idx_top_k / g.idx_block);
        m.idx_heads = (int) g.idx_q_heads;
        m.qsa = ctx > (int) (g.idx_top_k + g.idx_block - 1) && !(qe && std::string(qe) == "0") &&
                !(dl && std::string(dl) == "1") && g.idx_key_dim == q4x::kIdxDim && g.idx_q_heads <= 4;
    }
    if (m.q4x) {   // the PLE n-gram table's keys
        auto num = [&](const std::string& k, int64_t& dst) {
            const lamina::MetaValue* v = gm.meta().get(p + k);
            if (!v || !v->is_num()) return false;
            dst = (int64_t) v->u;
            return true;
        };
        auto arr = [&](const std::string& k, std::vector<uint64_t>& dst) {
            const lamina::MetaValue* v = gm.meta().get(p + k);
            if (!v || v->type != lamina::MetaType::ARRAY) return false;
            dst.clear();
            for (const lamina::MetaValue& e : v->items) dst.push_back(e.u);
            return dst.size() == v->count;
        };
        std::vector<uint64_t> layers, mul, off, voc;
        int64_t ngram = 0, per = 0, kern = 0, eos = 0, width = 0;
        if (arr("ple.layers", layers) && !layers.empty()) {
            if (layers.size() != 1 || !num("ple.ngram_size", ngram) || !num("ple.heads_per_ngram", per) ||
                !num("ple.conv_kernel", kern) || !num("ple.eos_token_id", eos) ||
                !num("embedding_length_per_layer_input", width) || !arr("ple.layer_multipliers", mul) ||
                !arr("ple.head_offsets", off) || !arr("ple.head_vocab_sizes", voc)) {
                err = "the PLE keys are incomplete";
                return false;
            }
            const int64_t heads = (ngram - 1) * per;
            if (ngram != 3 || kern != 4 || width != q4x::kPleRow || heads > q4x::kPleMaxHeads ||
                heads * width != g.n_embd || (int64_t) mul.size() < ngram || (int64_t) off.size() < heads ||
                (int64_t) voc.size() < heads || layers[0] >= (uint64_t) g.n_layers ||
                lamina::core::is_qsa_layer(g, (int64_t) layers[0])) {
                err = "a PLE shape this driver's kernels do not take (3-grams, conv kernel 4, rows of 128 filling the "
                      "embedding, on a GDN layer)";
                return false;
            }
            m.ple_layer = (int) layers[0];
            q4x::PleHash& ph = m.ple_hash;
            for (int i = 0; i < 3; ++i) ph.mul[i] = mul[(size_t) i];
            for (int64_t h = 0; h < heads; ++h) {
                ph.off[h] = (uint32_t) off[(size_t) h];
                ph.voc[h] = (uint32_t) voc[(size_t) h];
            }
            ph.eos = (int32_t) eos;
            ph.n_heads = (int) heads;
            ph.per_gram = (int) per;
            ph.ngram = (int) ngram;
            ph.row_bytes = row_bytes(20, q4x::kPleRow);
        }
    }
    if (!plan_stages(m, gm, devs, split, ctx, chunk, err)) return false;
    uint64_t bytes = 0;
    auto find = [&](const std::string& name, size_t& s) -> const lamina::TensorInfo* {
        const lamina::TensorInfo* t = gm.find(name, &s);
        if (!t) {
            std::fprintf(stderr, "lamina: missing %s\n", name.c_str());
            throw Fatal{1};
        }
        return t;
    };
    auto f32 = [&](const std::string& name) -> const float* {
        size_t s = 0;
        const lamina::TensorInfo* t = find(name, s);
        bytes += t->elements() * 4;
        return upload_f32(*t, gm.shard(s).tensor_data(*t));
    };
    // a BF16 / F16 tensor's bits on the device as the file stores them
    auto h16 = [&](const lamina::TensorInfo& t, size_t s) -> const uint16_t* {
        const size_t nb = (size_t) t.elements() * 2;
        bytes += nb;
        uint16_t* d = nullptr;
        CK(dmalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(t), nb, cudaMemcpyHostToDevice));
        return d;
    };
    auto mat = [&](const std::string& name) -> Mat {
        size_t s = 0;
        const lamina::TensorInfo* t = find(name, s);
        Mat w;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        if (!K::native_mmvq_supported(w.type)) {
            std::fprintf(stderr, "lamina: %s is %s, which the native MMVQ does not take\n", name.c_str(), t->type_name());
            throw Fatal{1};
        }
        const uint64_t nb = lamina::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(dmalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        bytes += nb;
        w.d = d;
        return w;
    };
    auto L = [](int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    m.layers.resize((size_t) g.n_layers);
    // the MTP block whenever the file has one, with or without drafts (--mtp): the VRAM it takes is then the same
    // either way, so the hybrid mode's slot tables - and with them the greedy text - do not depend on --mtp
    (void) want_mtp;
    for (int64_t l = 0; l < g.n_layers + (m.has_mtp ? 1 : 0); ++l) {
        const bool is_mtp = l == g.n_layers;
        CK(cudaSetDevice(m.dev_of(l)));   // a layer's tensors on its stage's GPU
        Layer& y = is_mtp ? m.mtp : m.layers[(size_t) l];
        y.attn = is_mtp || lamina::core::is_qsa_layer(g, l);
        if (m.q4x) {   // hyper-connections in place of the two norms
            y.hc_attn_norm = f32(L(l, "hc_attn_norm.weight"));
            y.hc_ffn_norm = f32(L(l, "hc_ffn_norm.weight"));
            y.hc_attn_di = mat(L(l, "hc_attn_down_inject.weight"));
            y.hc_attn_up = mat(L(l, "hc_attn_up.weight"));
            y.hc_ffn_di = mat(L(l, "hc_ffn_down_inject.weight"));
            y.hc_ffn_up = mat(L(l, "hc_ffn_up.weight"));
            const int64_t H = g.hc_dim();
            for (const Mat* w : {&y.hc_attn_di, &y.hc_ffn_di})
                if (w->n_in != H || w->n_out != m.hc_lr + q4x::kHc) {
                    err = L(l, "hc_*_down_inject is not [hc_dim, low_rank + streams]");
                    return false;
                }
            for (const Mat* w : {&y.hc_attn_up, &y.hc_ffn_up})
                if (w->n_in != m.hc_lr || w->n_out != H) {
                    err = L(l, "hc_*_up is not [low_rank, hc_dim]");
                    return false;
                }
            if (l == m.ple_layer) {
                y.ple = true;
                y.ple_key = f32(L(l, "ple_key.weight"));
                y.ple_value = f32(L(l, "ple_value.weight"));
                y.ple_nk = f32(L(l, "ple_norm_key.weight"));
                y.ple_nq = f32(L(l, "ple_norm_query.weight"));
                y.ple_nc = f32(L(l, "ple_norm_conv.weight"));
                y.ple_conv = f32(L(l, "ple_conv1d.weight"));
            }
        } else {
            y.attn_norm = f32(L(l, "attn_norm.weight"));
            y.post_norm = f32(L(l, "post_attention_norm.weight"));
        }
        if (!y.attn) {
            if (m.q4x) {   // [qkv | z] in one matrix: two views of its rows; [beta | alpha] in one, widened to f32
                const Mat qz = mat(L(l, "attn_qkv_gate.weight"));
                if (qz.n_out != g.ssm_conv_channels + g.ssm_value_dim) {
                    err = L(l, "attn_qkv_gate is not [n_embd, conv channels + value dim]");
                    return false;
                }
                y.qkv = qz;
                y.qkv.n_out = (int) g.ssm_conv_channels;
                y.zg = qz;
                y.zg.n_out = (int) g.ssm_value_dim;
                y.zg.d = qz.d + row_bytes(qz.type, qz.n_in) * (size_t) g.ssm_conv_channels;
                const float* ba = f32(L(l, "ssm_beta_alpha.weight"));
                y.beta = ba;
                y.alpha = ba + (size_t) g.ssm_v_heads * g.n_embd;
            } else {
                y.qkv = mat(L(l, "attn_qkv.weight"));
                y.zg = mat(L(l, "attn_gate.weight"));
                y.alpha = f32(L(l, "ssm_alpha.weight"));
                y.beta = f32(L(l, "ssm_beta.weight"));
            }
            y.ssm_out = mat(L(l, "ssm_out.weight"));
            y.dt = f32(L(l, "ssm_dt.bias"));
            y.ssm_a = f32(L(l, "ssm_a"));
            y.conv = f32(L(l, "ssm_conv1d.weight"));
            y.ssm_norm = f32(L(l, "ssm_norm.weight"));
        } else {
            y.wq = mat(L(l, "attn_q.weight"));
            y.wk = mat(L(l, "attn_k.weight"));
            y.wv = mat(L(l, "attn_v.weight"));
            y.wo = mat(L(l, "attn_output.weight"));
            y.q_norm = f32(L(l, "attn_q_norm.weight"));
            y.k_norm = f32(L(l, "attn_k_norm.weight"));
            if (m.q4x) {   // the QSA indexer (used when the context passes the dense-exact bound)
                // LAMINA_Q4X_IDX16=1: 16-bit projections kept in 16 bits (else widened to f32 at load, as before)
                static const bool idx16 = [] { const char* v = std::getenv("LAMINA_Q4X_IDX16"); return v && std::string(v) == "1"; }();
                size_t sq = 0, sk = 0;
                const lamina::TensorInfo* tq = find(L(l, "indexer.q_proj.weight"), sq);
                const lamina::TensorInfo* tk = find(L(l, "indexer.k_proj.weight"), sk);
                if (idx16 && tq->type == tk->type && (tq->type == 30 || tq->type == 1)) {
                    y.idx16_bf = tq->type == 30;
                    y.idx_q16 = h16(*tq, sq);
                    y.idx_k16 = h16(*tk, sk);
                } else {
                    y.idx_q = f32(L(l, "indexer.q_proj.weight"));
                    y.idx_k = f32(L(l, "indexer.k_proj.weight"));
                }
                y.idx_qn = f32(L(l, "indexer.q_norm.weight"));
                y.idx_kn = f32(L(l, "indexer.k_norm.weight"));
            }
        }
        if (!m.moe) {   // a dense FFN
            y.ffn_gate = mat(L(l, "ffn_gate.weight"));
            y.ffn_up = mat(L(l, "ffn_up.weight"));
            y.ffn_down = mat(L(l, "ffn_down.weight"));
            continue;
        }
        y.router = f32(L(l, "ffn_gate_inp.weight"));
        y.sh_gate = mat(L(l, "ffn_gate_shexp.weight"));
        y.sh_up = mat(L(l, "ffn_up_shexp.weight"));
        y.sh_down = mat(L(l, "ffn_down_shexp.weight"));
        y.sh_gate_inp = f32(L(l, "ffn_gate_inp_shexp.weight"));
        CK(dmalloc(&y.router_ext, (size_t) (g.n_expert + 1) * g.n_embd * 4));
        CK(cudaMemcpy(y.router_ext, y.router, (size_t) g.n_expert * g.n_embd * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(y.router_ext + (size_t) g.n_expert * g.n_embd, y.sh_gate_inp, (size_t) g.n_embd * 4,
                      cudaMemcpyDeviceToDevice));
        bytes += (size_t) (g.n_expert + 1) * g.n_embd * 4;
        // the routed experts: [gate | up | down] per expert, the native expert layout
        size_t sg = 0, su = 0, sd = 0;
        const lamina::TensorInfo* tg = find(L(l, "ffn_gate_exps.weight"), sg);
        const lamina::TensorInfo* tu = find(L(l, "ffn_up_exps.weight"), su);
        const lamina::TensorInfo* td = find(L(l, "ffn_down_exps.weight"), sd);
        if (tg->type != tu->type) {
            err = L(l, "ffn_gate_exps / ffn_up_exps differ in type");
            return false;
        }
        if (!K::native_expert_supported((int) tg->type, (int) td->type, g.n_embd, g.n_ff)) {
            err = L(l, "experts are ") + tg->type_name() + "/" + td->type_name() + ", which the native expert kernels " +
                  "do not take (build with -DLAMINA_Q6K_EXPERTS=ON for Q6_K)";
            return false;
        }
        y.L = K::native_expert_layout((int) tg->type, (int) td->type, g.n_embd, g.n_ff);
        const size_t gsz = (size_t) g.n_ff * y.L.gu_row, dsz = (size_t) g.n_embd * y.L.d_row;
        // a stride in whole blocks of both parts' types (MMQ steps over the experts by blocks), 16-byte aligned
        const size_t al = lcm_sz(lcm_sz(block_bytes(y.L.gu_type), block_bytes(y.L.d_type)), 16);
        y.stride = (y.L.bytes + al - 1) / al * al;
        y.src_g = gm.shard(sg).tensor_data(*tg);
        y.src_u = gm.shard(su).tensor_data(*tu);
        y.src_d = gm.shard(sd).tensor_data(*td);
        y.src_gsz = gsz;
        y.src_dsz = dsz;
    }
    if (m.has_mtp) {
        const int64_t l = g.n_layers;
        CK(cudaSetDevice(m.dev_of(l)));
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));
        m.mtp_enorm = f32(L(l, "nextn.enorm.weight"));
        m.mtp_hnorm = f32(L(l, "nextn.hnorm.weight"));   // Qwen4: [kHc][N], a gamma per hyper-connection stream
        if (m.q4x) {   // the block's own hyper-connection head (graph_mtp's hc_head mixer) in place of shared_head_norm
            m.mtp_hc_head_norm = f32(L(l, "nextn.hc_head_norm.weight"));
            m.mtp_hc_head_down = mat(L(l, "nextn.hc_head_down.weight"));
            m.mtp_hc_head_up = mat(L(l, "nextn.hc_head_up.weight"));
        } else {
            m.mtp_shnorm = f32(L(l, "nextn.shared_head_norm.weight"));
        }
    }
    CK(cudaSetDevice(m.stage_dev.back()));
    if (m.q4x) {   // the head's hyper-connection mixer is the output norm
        m.hc_head_norm = f32("output_hc_norm.weight");
        m.hc_head_down = mat("output_hc_down.weight");
        m.hc_head_up = mat("output_hc_up.weight");
        if (m.hc_head_down.n_in != g.hc_dim() || m.hc_head_down.n_out != m.hc_lr || m.hc_head_up.n_in != m.hc_lr ||
            m.hc_head_up.n_out != g.hc_dim()) {
            err = "output_hc_down / output_hc_up are not [hc_dim, low_rank] / [low_rank, hc_dim]";
            return false;
        }
    } else {
        m.out_norm = f32("output_norm.weight");
    }
    m.head = mat("output.weight");
    CK(cudaSetDevice(m.stage_dev.front()));
    {
        size_t s = 0;
        const lamina::TensorInfo* t = find("token_embd.weight", s);
        m.embd_type = (int) t->type;
        m.embd_rows = (int64_t) t->shape[1];
        if (!K::iq_supported(m.embd_type) || t->shape[0] % 256 != 0) {   // iq_embed_rows' types (it ends the process)
            std::fprintf(stderr, "lamina: token_embd.weight is %s, which the GPU embedding does not take\n", t->type_name());
            throw Fatal{1};
        }
        m.embd_row = row_bytes(m.embd_type, (int64_t) t->shape[0]);
        const uint64_t nb = lamina::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(dmalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        m.embd = m.embd_mtp = d;
        bytes += nb;
        if (m.has_mtp && m.stage_dev.size() > 1) {   // the MTP block embeds its tokens on the last stage's GPU: a copy there
            CK(cudaSetDevice(m.stage_dev.back()));
            CK(dmalloc(&d, nb));
            CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
            m.embd_mtp = d;
            bytes += nb;
            CK(cudaSetDevice(m.stage_dev.front()));
        }
    }
    if (m.q4x && m.ple_layer >= 0) {   // the PLE n-gram table: pinned host memory the first stage's kernels read in place
        size_t s = 0;
        const lamina::TensorInfo* t = find("per_layer_token_embd.weight", s);
        if (t->type != 20 || t->shape.size() != 2 || t->shape[0] != (uint64_t) q4x::kPleRow) {
            err = std::string("per_layer_token_embd is ") + t->type_name() + ", this driver reads IQ4_NL rows of 128";
            return false;
        }
        for (int h = 0; h < m.ple_hash.n_heads; ++h)
            if ((uint64_t) m.ple_hash.off[h] + m.ple_hash.voc[h] > t->shape[1]) {
                err = "per_layer_token_embd has fewer rows than the PLE head ranges";
                return false;
            }
        const auto tp = Clock::now();
        const uint64_t nb = lamina::tensor_payload_bytes(*t);
        CK(cudaSetDevice(m.stage_dev.front()));
        void* hp = nullptr;
        CK(hmalloc(&hp, nb, cudaHostAllocMapped | cudaHostAllocPortable));
        const uint8_t* src = gm.shard(s).tensor_data(*t);
        std::vector<std::thread> cp;
        const int nt = 8;
        for (int i = 0; i < nt; ++i)
            cp.emplace_back([&, i] {
                const uint64_t a = nb * i / nt, b = nb * (i + 1) / nt;
                std::memcpy((uint8_t*) hp + a, src + a, b - a);
            });
        for (std::thread& th : cp) th.join();
        void* dp = nullptr;
        CK(cudaHostGetDevicePointer(&dp, hp, 0));
        m.ple_tab = (uint8_t*) dp;
        m.ple_tab_bytes = nb;
        std::fprintf(stderr, "lamina: the PLE n-gram table (%.2f GiB, %d heads, layer %d) in pinned host memory in %.1f s\n",
                     (double) nb / (1 << 30), m.ple_hash.n_heads, m.ple_layer, ms_since(tp) / 1000.0);
    }
    std::fprintf(stderr, "lamina: %s: %zu tensors (layout checked), %.2f GiB on the GPU in %.1f s (the routed "
                 "experts are placed after the engine's buffers)\n", path.c_str(), checked, (double) bytes / (1 << 30),
                 ms_since(t0) / 1000.0);
    return true;
}

/// Expert e of layer L as its native blob [gate | up | down] (L.L.bytes) at dst (host memory).
void expert_blob(const Layer& L, int64_t e, uint8_t* dst) {
    std::memcpy(dst, L.src_g + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.up_off, L.src_u + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.down_off, L.src_d + (size_t) e * L.src_dsz, L.src_dsz);
}

// ------------------------------------------------------------------------------------------------ the engine
float* dalloc(size_t n) {
    float* p = nullptr;
    CK(dmalloc(&p, n * 4));
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
template <class T> T* dalloc_t(size_t n) {
    T* p = nullptr;
    CK(dmalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

/// A picture in a prompt: its first cell, its rows, and the hash the conversation cache compares it by.
struct ImgKey {
    int64_t cell = 0, n = 0;
    uint64_t hash = 0;
    bool operator==(const ImgKey& o) const { return cell == o.cell && n == o.n && hash == o.hash; }
};

struct Engine {
    const Model* m = nullptr;
    cudaStream_t st = nullptr;
    int ctx = 32768, tmax = 512;
    int64_t pos = 0;   // cells holding a processed token
    // activations [tmax][...]
    float *x, *h, *y, *qkv, *hc, *z, *alpha, *beta, *gdn_y, *qg, *kx, *vx, *q, *gate, *att, *logits_r, *eparts, *moe_out,
        *sg, *su, *shh, *sy, *sgate, *ewts, *logits;
    float* hmain = nullptr;   // [tmax][N] the main model's final normed hidden of each row (the MTP seeds)
    // Qwen4 (Model::q4x): x is the hyper-connection residual [tmax][kHc][N]; the mixers' buffers; the PLE buffers (on
    // the stage with the PLE layer) and the current session's PLE state (conv history, the last two tokens)
    float *hcn = nullptr, *hgate = nullptr, *hdi = nullptr, *hlo = nullptr, *hinj = nullptr;
    float *pemb = nullptr, *pkey = nullptr, *pval = nullptr, *pgat = nullptr, *pnrm = nullptr;
    float* ple_hist = nullptr;
    int32_t* ple_tok = nullptr;
    std::vector<__half*> ikr, ikp;     // the QSA key caches' pools (per layer; null where none): raw, pooled (see kc)
    float *hhead = nullptr, *hhead_m = nullptr, *mseed = nullptr;   // Qwen4: head-mixed rows; the MTP seeds [T][kHc N]
    float* ple_hist_bak = nullptr;     // Qwen4 MTP: the PLE state before a verify window (commit() keeps its rows)
    int32_t* ple_tok_bak = nullptr;
    float *iq = nullptr, *ik = nullptr, *iqn = nullptr;   // a step's indexer rows: q [T][H 128], k [T][128], normed q
    float* idx_w32 = nullptr;   // a 16-bit indexer projection widened for a prompt chunk's SGEMM (T > kGemmT)
    size_t idx_w32_n = 0;
    uint32_t* selm = nullptr;          // a step's selection masks [T][sel_words]
    int sel_words = 0;
    float* sel_scratch = nullptr;      // long contexts: block scores, [kSelRows][ctx / block + 1] (else shared memory)
    static constexpr int kSelRows = 128;
    float* hlast = nullptr;   // [N] that of the last processed position (zeros before the first): the current session's
    void *q8, *xq, *escr;
    // a window's q8_1 rows of xq and q8 interleaved (native_mmvq_il, 2-8 rows), each flag whether its copy is the
    // buffer's rows; il_mode (LAMINA_Q36_IL): 0 native_mmvq, 1 the interleaved kernels (bitwise native_mmvq), 2 and
    // the tensor-core ones where their table takes the matrix (to float rounding); il_quant: quant() writes the copy
    // with the rows (the model has K-quant projections, which take it from 2 or 3 rows), else it is made on first use
    void *xq_il = nullptr, *q8_il = nullptr;
    bool xq_il_ok = false, q8_il_ok = false, il_quant = false;
    const int il_mode = !std::getenv("LAMINA_Q36_IL") ? 2 : std::string(std::getenv("LAMINA_Q36_IL")) == "exact" ? 1
                        : std::atoi(std::getenv("LAMINA_Q36_IL")) ? 2 : 0;
    int32_t *ids, *grp_start, *n_groups, *ent_dst, *ent_tok, *tok, *pos0, *pick;
    int32_t* hpin = nullptr;   // pinned staging: [0] decode token, [1] position, [2..9] picks, [10] max rows, [16..] tokens
    unsigned long long* grp_ptr;
    float *pacc, *pm, *pl, *amv;
    int32_t* ami;
    int n_chunk = 0, att_rows = 0;   // the decode attention's partials: att_rows query rows x n_chunk chunks
    std::vector<float*> conv, S;     // per layer: the CURRENT session's (select)
    // per layer (the MTP block's at index n_layers; null: not an attention layer of this stage): the K / V pool
    // [HKV][pool_cells][row] in the --kv format, shared by the sessions through their page tables (the pooled cache)
    std::vector<__half*> kc, vc;
    // verify windows (T <= kVerify): the GDN inputs of every row per layer, kept for the commit
    static constexpr int kVerify = 8;
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;
    // the MTP block (when loaded)
    float *mtp_cat = nullptr, *hmtp = nullptr, *logits_m = nullptr;
    int32_t *tok_m = nullptr, *pos0_m = nullptr, *pick_m = nullptr;
    // graphs: [0] the decode step, [T] a verify window of T rows, mtp1 the MTP draft step
    // (the graphs hold the current session's state pointers as kernel arguments: one set per session)
    struct GSet {
        cudaGraphExec_t g1 = nullptr, gv[kVerify + 1] = {}, gm1 = nullptr;
    };
    std::vector<GSet> gsets;
    GSet& gs() { return gsets[(size_t) cur]; }
    lamina::prefill::Gemm gemm;
    cublasHandle_t blas = nullptr;
    static constexpr int kSplitK = 16;
    float* sk_part = nullptr;          // the split-K partials of the F32 projections: [kSplitK][tmax][the widest]
    // the prompt's MMQ experts
    bool use_mmq = false;
    std::unique_ptr<MMQ::Context> mctx;
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    int64_t ident_rows = 0;   // ident's entries: a chunk's rows and what a launch reads past them
    void *mq_x = nullptr, *mq_hq = nullptr;
    // a prompt chunk's projection input (prep), converted on first use (apply): to q8_1 for MMQ (mq_dx, for the weight
    // type pq; -1: not yet) or to FP16 for the GEMMs (x16, p16)
    const float* px = nullptr;
    int pn = 0, pq = -1;
    bool p16 = false;
    void* mq_dx = nullptr;
    size_t mq_dx_cap = 0, x16_cap = 0;   // their sizes (bytes / halves): apply() refuses a product past them
    float *mq_gu = nullptr, *mq_h = nullptr;
    __half* x16 = nullptr;
    bool use_graph = true;
    // the layer split (--second-gpu): this stage runs layers [l0, l1) on GPU `dev`; nxt is the next stage (null: this one
    // ends the model - the head, the MTP block, the logits), lst the last; stage 0 drives them all
    int dev = 0;
    size_t l0 = 0, l1 = 0;
    Engine* nxt = nullptr;
    Engine* lst = this;
    bool split = false;
    cudaEvent_t ev_hand = nullptr;   // this stage's layers done: the next stage copies x
    // a later stage's two inputs of prompt chunks (pass_chunk): the stage before fills one while this one runs the
    // other; the stage before's ev_out: filled, this one's ev_free: copied into x (each recorded on its own GPU)
    float* x_in[2] = {nullptr, nullptr};
    cudaEvent_t ev_out[2] = {nullptr, nullptr}, ev_free[2] = {nullptr, nullptr};
    void on() const {
        if (split) CK(cudaSetDevice(dev));
    }
    template <class F> void for_each(F f) {   // every stage on its GPU, then this one's GPU again
        for (Engine* e = this; e != nullptr; e = e->nxt) {
            e->on();
            f(*e);
        }
        on();
    }
    void sync_all() {
        for_each([](Engine& e) { CK(cudaStreamSynchronize(e.st)); });
    }
    /// every stage's position on its device (pos0)
    void put_pos(int64_t p) {
        for_each([&](Engine& e) {
            e.hpin[1] = (int32_t) p;
            CK(cudaMemcpyAsync(e.pos0, e.hpin + 1, 4, cudaMemcpyHostToDevice, e.st));
        });
    }
    void advance(int64_t n) {
        for (Engine* e = this; e != nullptr; e = e->nxt) e->pos += n;
    }
    /// a picture's rows replace embeddings: the main model's on the first stage, the MTP block's on the last
    bool takes_rows() const { return l0 == 0 || (lst == this && m->has_mtp); }
    int mtp_d = 0;   // MTP drafts per speculative step (0: none; greedy requests only, unless mtp_sampled)
    // --mtp-sampled: sampled requests draft too (opt-in).  A draft d is the draft head's greedy pick, so the verify row
    // keeps it with probability p(d) under the request's own sampling distribution, and on a rejection draws from that
    // distribution without d: each token is then distributed exactly as without drafts (a draft that is a point mass),
    // but the random draws differ, so a seed gives another text than without drafts.
    bool mtp_sampled = false;
    std::vector<float> spec_rows;   // a verify window's logits on the host (mtp_sampled)
    // --spec-lookup N (0: off): prompt-lookup drafts for a request decoding alone.  When the last N or more tokens of
    // the history (the prompt and the answer so far) occurred before, the tokens that followed them there are the drafts
    // (lamina::spec::SuffixDrafter: no weights, microseconds), at most spec_lookup_max (7: a window of 8 rows).  A window
    // verifies them as it verifies MTP drafts (greedy: kept while each is its row's pick; sampled with --mtp-sampled:
    // spec_decide).  The lookup is taken when it offers at least spec_lookup_min drafts (--spec-lookup-min, default
    // mtp_d + 1), else the step drafts with MTP (or decodes one row).  The drafts depend on the history alone.
    int spec_lookup = 0, spec_lookup_min = 1, spec_lookup_max = 7;
    using SpecDecide = std::function<int(const float* rows, int T, const std::vector<int32_t>& drafts, int32_t* picks)>;

    // ---- sessions: the conversation states.  One for a single-request engine; --batch N keeps N, each with its own
    // recurrent state and its cells of the pooled K / V cache, so N requests run at once: their rows share one decode
    // window (forward_rows).  The members conv / S / pos / hlast above are the CURRENT session's (select() swaps them).
    struct Sess {
        std::vector<float*> conv, S;
        float* hlast = nullptr;
        float* ple_hist = nullptr;     // Qwen4: the PLE conv history [kPleHist][kHc N] (the PLE layer's stage)
        int32_t* ple_tok = nullptr;    // Qwen4: the last two tokens [2] (-1: none)
        int64_t pos = 0;
        int32_t rdelta = 0;                 // rotary offset of the text after the last picture (see k_attn_prep)
        std::vector<int32_t> live;          // the tokens whose state it holds (cell i = live[i])
        std::vector<ImgKey> imgs;           // the pictures among them
        bool active = false;                // a batch slot is decoding in it
        bool hold = false;                  // a request is being read or decoded in it outside the batch windows
        uint64_t used = 0;                  // when it was last used (the LRU pick)
        uint64_t touched = 0;               // when it was last selected or decoded in a batch window (eviction's LRU)
        std::vector<int32_t> pages;         // (stage 0) its physical pages of the pool: logical page i = pages[i]
    };
    std::vector<Sess> sess;
    int n_sess = 1, cur = 0;
    uint64_t use_clock = 0, touch_clock = 0;

    // ---- the pooled (paged) K / V cache.  Every attention state index of a stage has one pool for K, one for V (and,
    // Qwen4 QSA, one of raw and one of pooled indexer keys), of pool_pages pages of kPage cells; the sessions share them.
    // A session's page table maps its logical page (cell / kPage) to a physical page, the same one in every pool; the
    // kernels address cell c at physical cell table[c / kPage] * kPage + c % kPage.  The tables live on every stage's GPU
    // (d_pages, constant addresses: the graphs stay valid); stage 0 keeps the host side - the free pages, each session's
    // pages - and uploads each change to every stage.  A session takes pages as it grows (before a forward writes its
    // cells) and gives them back at reset, or when an idle session is evicted for another one (least recently used first,
    // never a decoding slot or a request's own).  --kv-pool-cells N (default n_sess * ctx: every session at the full
    // context, no eviction ever needed) sets the pool; at least one session's full context.
    static constexpr int kPage = q36a::kPageCells;
    int64_t kv_pool_want = 0;           // --kv-pool-cells (0: the default), set before init
    int pool_pages = 0, max_pages = 0;  // the pool's pages; a session's at most (the context)
    int pool_cells = 0;                 // pool_pages * kPage: the pools' row stride per KV head
    std::vector<int32_t> free_pages;    // (stage 0) handed out from the back
    int32_t* d_pages = nullptr;         // [n_sess][max_pages] each session's page table on this GPU (-1: no page)
    const int32_t** d_pgtab = nullptr;  // [n_sess] d_pages + s * max_pages (batch rows: RowSel::pgs)
    int32_t* h_pages = nullptr;         // (stage 0) pinned: the tables' host copy, uploaded from
    long long pool_evicted = 0;
    const int32_t* pg_of(int s) const { return d_pages + (size_t) s * max_pages; }
    const int32_t* pg_cur() const { return pg_of(cur); }
    static int pages_of(int64_t cells) { return (int) ((cells + kPage - 1) / kPage); }
    /// The pool's pages for --kv-pool-cells `want` (0: every session at the full context), rounded up to whole pages: at
    /// least one session's full context, at most every session's.
    static int pool_pages_for(int64_t want, int ctx_, int ns) {
        const int64_t per = pages_of(ctx_);
        const int64_t p = want > 0 ? (int64_t) pages_of(want) : per * ns;
        return (int) std::max<int64_t>(per, std::min<int64_t>(p, per * ns));
    }
    int64_t sess_pos(int i) const { return i == cur ? pos : sess[(size_t) i].pos; }
    /// Session i's pages may go to another session: it holds some, no slot decodes in it, no request runs in it, and it
    /// is neither the session that needs them nor one in `keep`.
    bool may_evict(int i, int s, const std::vector<int>& keep) const {
        const Sess& x = sess[(size_t) i];
        return i != s && !x.active && !x.hold && !x.pages.empty() && std::find(keep.begin(), keep.end(), i) == keep.end();
    }
    /// The pages session s could hold at most now: its own, the free ones, and those of the sessions it may evict.
    int pool_room(int s, const std::vector<int>& keep = {}) const {
        int n = (int) sess[(size_t) s].pages.size() + (int) free_pages.size();
        for (int i = 0; i < n_sess; ++i)
            if (may_evict(i, s, keep)) n += (int) sess[(size_t) i].pages.size();
        return n;
    }
    /// (stage 0) Session s's table entries [p0, p1) from h_pages to every stage's GPU (on its stream, in order with the
    /// forwards; the callers synchronized before they changed h_pages).
    void upload_pages(int s, int p0, int p1) {
        if (p1 <= p0) return;
        const size_t off = (size_t) s * max_pages + (size_t) p0;
        int32_t* src = h_pages + off;
        for_each([&](Engine& e) {
            CK(cudaMemcpyAsync(e.d_pages + off, src, (size_t) (p1 - p0) * sizeof(int32_t), cudaMemcpyHostToDevice, e.st));
        });
    }
    /// (stage 0) Session s's pages back to the free list (its table entries to -1 on every stage).
    void release(int s) {
        Sess& x = sess[(size_t) s];
        if (x.pages.empty()) return;
        sync_all();   // nothing in flight reads the table or the pinned copy
        for (size_t i = x.pages.size(); i-- > 0;) free_pages.push_back(x.pages[i]);   // handed out again in this order
        const int n = (int) x.pages.size();
        for (int i = 0; i < n; ++i) h_pages[(size_t) s * max_pages + (size_t) i] = -1;
        x.pages.clear();
        upload_pages(s, 0, n);
    }
    /// (stage 0) Idle session i's conversation goes: its pages to the free list, its held tokens dropped (a later request
    /// reads them again), its position 0 on every stage.
    void evict(int i, int for_s) {
        const int n = (int) sess[(size_t) i].pages.size();
        release(i);
        sess[(size_t) i].live.clear();
        sess[(size_t) i].imgs.clear();
        for_each([&](Engine& e) {
            e.sess[(size_t) i].pos = 0;
            e.sess[(size_t) i].rdelta = 0;
            if (i == e.cur) e.pos = 0;
        });
        ++pool_evicted;
        std::fprintf(stderr, "lamina: K/V pool: session %d's cached conversation (%d pages) evicted for session %d\n", i, n,
                     for_s);
    }
    /// (stage 0) Session s's cells [0, cells) on pages of the pool: the pages it lacks from the free list, then from idle
    /// sessions (may_evict; least recently used first), whose conversations go.  false (nothing changed): the context
    /// or the pool has no room for them.  `evicting` false: from the free list only (a batch window's MTP proposal row:
    /// a draft never costs another session its cached conversation).
    bool reserve(int s, int64_t cells, const std::vector<int>& keep = {}, bool evicting = true) {
        Sess& x = sess[(size_t) s];
        const int want = pages_of(cells), have = (int) x.pages.size();
        if (want <= have) return true;
        if (want > max_pages || want - have > pool_room(s, keep) - have) return false;
        if (!evicting && (int) free_pages.size() < want - have) return false;
        while ((int) free_pages.size() < want - have) {   // evict, least recently used first
            int v = -1;
            for (int i = 0; i < n_sess; ++i)
                if (may_evict(i, s, keep) && (v < 0 || sess[(size_t) i].touched < sess[(size_t) v].touched)) v = i;
            if (v < 0) return false;   // (pool_room said there was room)
            evict(v, s);
        }
        sync_all();
        for (int p = have; p < want; ++p) {
            const int32_t pg = free_pages.back();
            free_pages.pop_back();
            x.pages.push_back(pg);
            h_pages[(size_t) s * max_pages + (size_t) p] = pg;
        }
        upload_pages(s, have, want);
        return true;
    }
    /// reserve, or the run ends (the engine's own paths; the server reserves first and refuses or ends a request instead)
    void need(int s, int64_t cells, const std::vector<int>& keep = {}) {
        if (reserve(s, cells, keep)) return;
        std::fprintf(stderr, "lamina: the K/V pool (%d cells, %zu pages free) has no room for session %d's %lld cells: a "
                     "larger --kv-pool-cells, fewer sessions or a shorter context\n", pool_cells, free_pages.size(), s,
                     (long long) cells);
        throw Fatal{1};
    }

    // device tables for batch rows: per state index (layer, then the MTP block) the session pointers
    float **d_conv_tab = nullptr, **d_S_tab = nullptr;
    int32_t *d_rcell = nullptr, *d_rslot = nullptr, *d_rdelta = nullptr;   // [kVerify] the rows' cell / session / rotary offset
    int32_t* d_rj = nullptr;                                                // [kVerify] Qwen4: a row's index in its group's run
    int32_t** d_pletok_tab = nullptr;                                       // Qwen4 PLE: the sessions' token histories
    float** d_plehist_tab = nullptr;                                        // ... and conv histories
    // the GDN layers run a slot's rows in sequence: per group (a slot) its session, its first row and its row count
    int32_t *d_gslot = nullptr, *d_grow0 = nullptr, *d_gcnt = nullptr;
    int rows_G = 0;                                                        // groups of the rows being run
    int32_t* hrow = nullptr;                                                // pinned staging for the rows
    bool rows_mode = false;                                                 // layer(): the rows are sessions' (not consecutive cells)
    bool bmtp = false;                                                      // --batch-mtp: batch windows verify MTP proposals
    int64_t rows_pmax = 0;                                                  // (eager) the highest cell of the rows
    // pictures (--vision): the request's rows replace the embeddings of its <|image_pad|> cells; M-RoPE
    bool vision = false;
    int32_t* d_mtab = nullptr;          // [ctx][3] t, h, w of the current request's prompt cells (vision)
    const int32_t* mtab_now = nullptr;  // set for a forward over prompt cells that need it, else null
    int32_t* d_delta = nullptr;         // device scalar: the current session's rotary offset (decode graphs read it)
    float* d_img = nullptr;             // the request's picture rows [n][N]
    size_t img_cap = 0;                 // floats
    int32_t* d_map = nullptr;           // [tmax] a chunk's row -> picture row (or -1)
    int32_t* h_map = nullptr;           // pinned
    bool map_on = false;                // this forward's embeddings take picture rows
    std::vector<int32_t> img_map;       // the request's cell -> picture row (-1: text)
    int64_t img_prompt_cells = 0;       // the request's prompt length: cells below it use the table

    // ---- the hybrid mode (Model::hybrid): per state index (the layers, then the MTP block) the slot tables; a
    // batch of up to hybrid_t rows runs its VRAM-resident experts on the GPU and the others on the CPU pool, side by
    // side; a bigger prompt chunk streams each layer's experts into a staging buffer for MMQ (two, double-buffered)
    struct Hy {
        std::vector<int> slot_of, exp_in_slot;
        std::vector<double> score;   // routing counts, halved at each rebalance
        // the prompt's counts until its end (scaled to rb_prompt there), the undecayed counts for
        // --expert-profile-save (kept rows as counted, each prompt scaled), and the placement counters: hybrid entries
        // on the GPU / CPU (all, and decode / verify rows only), slot replacements, rebalances that decayed this layer
        std::vector<double> pscore, heat;
        long long st_gpu = 0, st_cpu = 0, st_dgpu = 0, st_dcpu = 0, st_swaps = 0, st_decays = 0;
        long long rq_dgpu = 0, rq_dcpu = 0, rq_swaps = 0;   // the counters at the last per-request line
        int32_t* slot_of_d = nullptr;
#if defined(LAMINA_Q36_CPU_POOL)
        lamina::kernels::cpu::NativeFmt fmt;
#endif
    };
    std::vector<Hy> hy;
    int hybrid_t = 32;
    bool main_hybrid = false;   // some main layer is hybrid (else only the MTP block is: the decode graph stays)
    bool mtp_graph = true;      // the MTP draft step may be a graph (not when its layer is hybrid)
    /// state index li's layer runs hybrid (its experts not all in VRAM)
    bool lhy(size_t li) const {
        if (!m->hybrid) return false;
        const Layer& L = li < m->layers.size() ? m->layers[li] : m->mtp;
        return L.n_slots < (int) m->g.n_expert;
    }
#if defined(LAMINA_Q36_CPU_POOL)
    std::unique_ptr<lamina::kernels::cpu::ExpertPool> pool;
    std::unique_ptr<lamina::kernels::cpu::HostPin> host_pin;   // the host loop on the core the pool's workers leave
    std::vector<lamina::kernels::cpu::ExpertJobMulti> jobs;
    bool pool_fused = false;   // LAMINA_POOL_FUSED: a layer's CPU experts as one pool phase (run_fused_native)
    uint64_t pool_parts0 = 0, pool_stolen0 = 0;   // the pool's NUMA counts at the end of the warm-up
    uint64_t pool_dup0[2] = {0, 0};               // parts read from each copy at the end of the warm-up
#endif
    float *h_h = nullptr, *cpu_out = nullptr, *ecpu = nullptr;
    int32_t *h_ids = nullptr, *h_miss = nullptr, *d_miss = nullptr, *h_cnt = nullptr;
    uint8_t* acts = nullptr;   // per token: its quantized activation (kNativeActBytes)
    cudaEvent_t ev_route = nullptr;
    uint8_t* stage[2] = {};
    cudaStream_t cst = nullptr;
    cudaEvent_t ev_copy[2] = {}, ev_used[2] = {};
    std::vector<int> stream_seq;   // the state indices a streamed forward visits, in order
    int stream_pos = 0;
    // the staging loan (LAMINA_Q36_STAGE_LOAN=1, opt-in; one GPU, the hybrid prompt path on MMQ).  The staging
    // pair is VMM chunks that also back every hybrid layer's last slots (loan_base .. n_slots - 1), so a layer has more
    // slots for the same VRAM.  The slot tables never change for the loan: while streamed forwards use the staging
    // (loan_out) those slots hold staging bytes, no hybrid-rows batch runs, and stream_kick copies their experts from
    // host memory; the first hybrid-rows batch or rebalance after it puts the same experts back (loan_home).  So the
    // placement and the bits are those of n_slots ordinary slots.
    bool loan_on = false, loan_out = false;
    int loan_base = 0;             // the first slot on the staging's chunks
    size_t loan_tail_at = 0;       // a staging buffer's kMmqTail zero bytes start here (re-zeroed at each take)
    long long loan_cycles = 0;     // refills since the start (warm-up included)
    double loan_ms = 0;            // their time
    cudaEvent_t ev_loan = nullptr;
    /// A streamed forward starts: the staging takes the slots' chunks (after every earlier reader of those slots)
    void loan_take() {
        if (!loan_on || loan_out) return;
        CK(cudaEventRecord(ev_loan, st));
        CK(cudaStreamWaitEvent(cst, ev_loan, 0));
        for (int b = 0; b < 2; ++b) CK(cudaMemsetAsync(stage[b] + loan_tail_at, 0, kMmqTail, cst));
        loan_out = true;
    }
    /// Before anything reads or writes the slots again: the staging is done, the lent slots get their experts back from
    /// host memory (whole strides: the padding is zero there) and each layer's kMmqTail is zero again
    void loan_home() {
        if (!loan_out) return;
        if (stream_pos < (int) stream_seq.size()) {
            std::fprintf(stderr, "lamina: staging loan: slots needed while the expert stream runs (layer %d of %zu)\n",
                         stream_pos, stream_seq.size());
            throw Fatal{1};
        }
        const auto t0 = Clock::now();
        CK(cudaStreamSynchronize(cst));
        int rows = 0;
        for (size_t li = 0; li < hy.size(); ++li) {
            if (!lhy(li)) continue;
            const Layer& L = layer_at((int) li);
            const Hy& H = hy[li];
            for (int s = loan_base; s < L.n_slots;) {   // runs of slots holding consecutive experts, one copy each
                int e = s + 1;
                while (e < L.n_slots && H.exp_in_slot[(size_t) e] == H.exp_in_slot[(size_t) e - 1] + 1) ++e;
                CK(cudaMemcpyAsync(L.blobs + (size_t) s * L.stride, L.hblobs + (size_t) H.exp_in_slot[(size_t) s] * L.stride,
                                   (size_t) (e - s) * L.stride, cudaMemcpyHostToDevice, st));
                s = e;
            }
            CK(cudaMemsetAsync(L.blobs + (size_t) L.n_slots * L.stride, 0, kMmqTail, st));
            rows = std::max(rows, L.n_slots - loan_base);
        }
        CK(cudaStreamSynchronize(st));
        loan_out = false;
        const double ms = ms_since(t0);
        ++loan_cycles;
        loan_ms += ms;
        static const bool say = std::getenv("LAMINA_Q36_LOAN_LOG") != nullptr;
        if (say && !warming)
            std::fprintf(stderr, "lamina: staging loan: %d slot-rows back in %.1f ms (refill %lld, %.0f ms in all)\n", rows,
                         ms, loan_cycles, loan_ms);
    }
    // layer-major prompt groups (--prompt-group N / LAMINA_Q36_PROMPT_GROUP=N tokens, opt-in; Qwen4, one GPU, the
    // hybrid prompt path on MMQ).  A group is group_n consecutive prompt chunks of tmax tokens: each layer runs over all
    // of them before the next layer, so its experts are streamed once a group instead of once a chunk; every (layer,
    // chunk) step has the T, positions and inputs of the chunk path, so the bits are the chunk path's (group_step).
    // sup_x: the residual rows of the group's chunks past the first (the first one's are x); sup_tok / sup_pos: the
    // group's tokens and each chunk's first position on the device.
    int group_tokens = 0;          // asked (0: off)
    int group_n = 0;               // chunks a group (0: off), set once the prompt path is known (group_alloc)
    bool group_said = false;       // group_alloc ran (said whether it groups)
    bool group_yield = false;      // set by the server while other slots decode: chunks one at a time, their windows between
    float* sup_x = nullptr;
    int32_t *sup_tok = nullptr, *sup_pos = nullptr;
    bool group_on = false;         // layer(): a group's step (no cross-layer hc fusion: the group's next chunk comes first)
    bool stream_hold = false;      // layer(): the stream stays on this layer after its products (more chunks read it)
    bool mtp_in_seq = false;       // forward_mtp: the group's stream holds the MTP block's layer (no stream of its own)
    long long hy_cpu = 0, hy_gpu = 0, hy_swaps = 0;   // entries computed on the CPU / GPU, slot replacements
    double hy_cpu_ms = 0;
    // ---- expert placement.  rb_mode 0: the rebalance as before (the default); 1: ranked
    // (LAMINA_Q36_REBALANCE=ranked): one list of moves over all layers sorted by gain, a candidate needs a count of
    // rb_min and a gain of rb_gain over the slot's resident, every layer decayed by rb_decay each call, each prompt's
    // counts scaled to rb_prompt a layer at its end, rb_swaps moves a decode call.  Synchronous at the same fixed
    // positions as before, so the placement stays a function of the kept-token history.  The counters
    // (LAMINA_Q36_HY_STATS=1) and the profile's heat never change what runs.  Defaults tuned from the counters
    // (2026-12-05, RTX 3090 and RTX 3060 at 262K): 32 moves a call and a decay of 0.875 (a memory of about 256 tokens);
    // decay 0.5 forgot too fast (lower hit rates than the default rebalance), 0.97 adapted slower on new topics.  The
    // prompt total defaults to a layer's settled decode counts: top_k x 32 / (1 - decay), 2,048 for Qwen4.
    int rb_mode = 0, rb_swaps = 32;
    double rb_min = 2.0, rb_gain = 1.5, rb_decay = 0.875, rb_prompt = 2048.0;
    bool hy_stats_on = false;
    bool in_prompt = false;   // process(): a prompt's chunks run (their counts go to pscore until after_prompt)
    long long rb_calls = 0;   // rebalances since the warm-up
    std::string prof_save;    // --expert-profile-save (written at exit)
    std::vector<std::pair<int32_t, int32_t>> prof_ranked;   // --expert-profile's ranking (the save's prior)
    void rb_init() {
        const char* v = std::getenv("LAMINA_Q36_REBALANCE");
        rb_mode = v != nullptr && std::string(v) == "ranked" ? 1 : 0;
        auto num = [](const char* name, double def) {
            const char* s = std::getenv(name);
            return s != nullptr && *s ? std::strtod(s, nullptr) : def;
        };
        rb_swaps = std::max(1, (int) num("LAMINA_Q36_RB_SWAPS", 32));
        rb_min = num("LAMINA_Q36_RB_MIN", 2.0);
        rb_gain = num("LAMINA_Q36_RB_GAIN", 1.5);
        rb_decay = std::min(0.999, std::max(0.0, num("LAMINA_Q36_RB_DECAY", 0.875)));
        rb_prompt = num("LAMINA_Q36_RB_PROMPT", (double) m->top_k * kRebalanceEvery / (1.0 - rb_decay));
        const char* hs = std::getenv("LAMINA_Q36_HY_STATS");
        hy_stats_on = hs != nullptr && *hs && std::string(hs) != "0";
        if (m->hybrid && rb_mode == 1)
            std::fprintf(stderr, "lamina: ranked rebalance (LAMINA_Q36_REBALANCE=ranked): %d moves a decode call (every %d "
                         "positions), %d after a prompt, candidate count >= %g, gain >= %g, decay %g a call, each "
                         "prompt's counts scaled to %g a layer\n", rb_swaps, kRebalanceEvery, hybrid_swaps_after_prompt,
                         rb_min, rb_gain, rb_decay, rb_prompt);
    }
    /// One routed entry's count (n entries of expert ex): during a prompt into pscore (and, as before, into score
    /// unless ranked); otherwise into score and heat.
    void add_count(Hy& H, int ex, double c) {
        if (in_prompt) {
            if (rb_mode == 0) H.score[(size_t) ex] += c;
            H.pscore[(size_t) ex] += c;
        } else {
            H.score[(size_t) ex] += c;
            H.heat[(size_t) ex] += c;
        }
    }
    /// A prompt's end: its counts, scaled to rb_prompt a layer, into heat (and into score when ranked), then the
    /// post-prompt rebalance as before.
    void after_prompt() {
        in_prompt = false;
        if (!m->hybrid) return;
        for (Hy& H : hy) {
            if (H.pscore.empty()) continue;
            double t = 0;
            for (const double v : H.pscore) t += v;
            if (t > 0) {
                const double f = rb_prompt / t;
                for (size_t e = 0; e < H.pscore.size(); ++e) {
                    const double v = H.pscore[e] * f;
                    H.heat[e] += v;
                    if (rb_mode == 1) H.score[e] += v;
                }
            }
            std::fill(H.pscore.begin(), H.pscore.end(), 0.0);
        }
        rebalance(hybrid_swaps_after_prompt);
    }
    void rebalance_decode() { rebalance(rb_mode == 1 ? rb_swaps : 8); }
    /// LAMINA_Q36_HY_STATS=1: per layer, the decode / verify rows' GPU hit rate (percent, -1: none) and the slot
    /// replacements since the last such line, on one line (`what`: the request that ended).
    void hy_stats_line(const char* what) {
        if (!hy_stats_on || !m->hybrid) return;
        std::string hit, sw;
        long long tg = 0, tc = 0, ts = 0;
        for (Hy& H : hy) {
            const long long g = H.st_dgpu - H.rq_dgpu, c = H.st_dcpu - H.rq_dcpu, s = H.st_swaps - H.rq_swaps;
            char b[32];
            std::snprintf(b, sizeof b, "%s%.1f", hit.empty() ? "" : " ", g + c ? 100.0 * (double) g / (double) (g + c) : -1.0);
            hit += b;
            std::snprintf(b, sizeof b, "%s%lld", sw.empty() ? "" : " ", s);
            sw += b;
            tg += g;
            tc += c;
            ts += s;
            H.rq_dgpu = H.st_dgpu;
            H.rq_dcpu = H.st_dcpu;
            H.rq_swaps = H.st_swaps;
        }
        std::fprintf(stderr, "lamina: hy-stats %s: decode entries %lld, GPU hit %.2f%%, swaps %lld; hit%% by layer [%s]; "
                     "swaps by layer [%s]\n", what, tg + tc, tg + tc ? 100.0 * (double) tg / (double) (tg + tc) : 0.0, ts,
                     hit.c_str(), sw.c_str());
    }
    /// The run's per-layer table (at exit, LAMINA_Q36_HY_STATS=1).
    void hy_stats_table() {
        if (!hy_stats_on || !m->hybrid) return;
        std::fprintf(stderr, "lamina: hy-stats: %lld rebalances (mode %s); per layer: entries GPU / CPU (hit%%), decode "
                     "rows GPU / CPU (hit%%), swaps, rebalances that decayed it\n", rb_calls, rb_mode ? "ranked" : "default");
        for (size_t li = 0; li < hy.size(); ++li) {
            const Hy& H = hy[li];
            const long long a = H.st_gpu + H.st_cpu, d = H.st_dgpu + H.st_dcpu;
            std::fprintf(stderr, "lamina: hy-stats layer %2zu%s: %lld / %lld (%.1f%%), decode %lld / %lld (%.1f%%), swaps %lld, "
                         "decayed %lld\n", li, li >= m->layers.size() ? " (MTP)" : "", H.st_gpu, H.st_cpu,
                         a ? 100.0 * (double) H.st_gpu / (double) a : 0.0, H.st_dgpu, H.st_dcpu,
                         d ? 100.0 * (double) H.st_dgpu / (double) d : 0.0, H.st_swaps, H.st_decays);
        }
    }
    /// --expert-profile-save: the heat of every state index (the MTP block as layer n_layers) blended with the starting
    /// profile (blend_learned_profile), written in the STRP format at n_layers + 1.
    bool save_profile(std::string& err) {
        const int64_t nl = (int64_t) m->layers.size() + 1, ne = m->g.n_expert;
        std::vector<double> heat((size_t) (nl * ne), 0.0);
        double total = 0;
        for (size_t li = 0; li < hy.size(); ++li) {
            const int64_t pl = li < l1 - l0 ? (int64_t) (l0 + li) : nl - 1;
            for (int64_t e = 0; e < ne && e < (int64_t) hy[li].heat.size(); ++e) {
                heat[(size_t) (pl * ne + e)] = hy[li].heat[(size_t) e];
                total += hy[li].heat[(size_t) e];
            }
        }
        if (total <= 0) {   // nothing counted (an early exit): keep whatever the file holds
            err = "no routing counted: " + prof_save + " not written";
            return false;
        }
        const auto ranked = lamina::core::blend_learned_profile(nl, ne, heat, prof_ranked, 1.0);
        if (!lamina::core::write_expert_profile(prof_save, nl, ne, ranked, err)) return false;
        std::fprintf(stderr, "lamina: expert profile saved to %s (%lld x %lld, %zu pairs, heat %.0f%s)\n", prof_save.c_str(),
                     (long long) nl, (long long) ne, ranked.size(), total,
                     prof_ranked.empty() ? "" : ", blended with the starting profile");
        return true;
    }
    // decode / verify rows: their routing is counted once the rows are kept (commit), so a verify window's rejected
    // drafts never move the slots; the slots follow the counts at every kRebalanceEvery-th position exactly (a
    // window never steps over one), so plain and speculative decoding see the same slot tables at every position
    static constexpr int kRebalanceEvery = 32;
    bool rows_deferred = false;          // set while a decode step or a verify window runs
    std::vector<std::vector<int32_t>> row_ids;   // [main layer][row * top_k + k] of the last such call
    void count_rows(int n) {
        const int Kp = (int) m->top_k;
        for (size_t li = 0; li < row_ids.size() && li < hy.size(); ++li)
            if (!row_ids[li].empty())
                for (int e = 0; e < n * Kp; ++e) {
                    const size_t x = (size_t) row_ids[li][(size_t) e];
                    hy[li].score[x] += 1.0;
                    hy[li].heat[x] += 1.0;
                }
    }
    void after_rows(int n) {   // a decode step / verify window kept n rows: count them, rebalance at the boundary
        if (!m->hybrid) return;
        count_rows(n);
        if (pos % kRebalanceEvery == 0) {
            CK(cudaStreamSynchronize(st));
            rebalance_decode();
        }
    }

    /// The stage's pools (the pooled K / V cache): per attention state index of the stage K and V, and Qwen4 QSA's raw
    /// and pooled indexer keys, each of pool_pages pages; the page tables (every session's, -1: no page).
    void alloc_pool() {
        const auto& g = m->g;
        const size_t P = (size_t) pool_cells, kvb = (size_t) g.n_head_kv * P * m->kv_row() / 2;   // halves
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const bool here = m->layers[l].attn && l >= l0 && l < l1;   // another stage's layer: nothing here
            kc.push_back(here ? dalloc_t<__half>(kvb) : nullptr);
            vc.push_back(here ? dalloc_t<__half>(kvb) : nullptr);
        }
        if (m->has_mtp) {   // the MTP block's own K / V (an attention layer at index n_layers), on the last stage
            kc.push_back(lst == this ? dalloc_t<__half>(kvb) : nullptr);
            vc.push_back(lst == this ? dalloc_t<__half>(kvb) : nullptr);
        }
        // QSA: raw keys [pool cells][128], pooled keys [pool pages * (kPage / block)][128] (q4x idx_cell / idx_block)
        const size_t pooled = (size_t) pool_pages * (size_t) (m->qsa ? kPage / m->idx_blk : 0);
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const bool on = m->qsa && m->layers[l].attn && m->layers[l].has_idx() && l >= l0 && l < l1;
            ikr.push_back(on ? dalloc_t<__half>(P * q4x::kIdxDim) : nullptr);
            ikp.push_back(on ? dalloc_t<__half>(pooled * q4x::kIdxDim) : nullptr);
        }
        if (m->q4x) {   // the MTP block's (index n_layers, the last stage)
            const bool on = m->qsa && m->has_mtp && lst == this && m->mtp.has_idx();
            ikr.push_back(on ? dalloc_t<__half>(P * q4x::kIdxDim) : nullptr);
            ikp.push_back(on ? dalloc_t<__half>(pooled * q4x::kIdxDim) : nullptr);
        }
        d_pages = dalloc_t<int32_t>((size_t) n_sess * max_pages);
        CK(cudaMemset(d_pages, 0xff, (size_t) n_sess * max_pages * sizeof(int32_t)));
        std::vector<const int32_t*> tabs((size_t) n_sess);
        for (int s_ = 0; s_ < n_sess; ++s_) tabs[(size_t) s_] = pg_of(s_);
        CK(dmalloc((void**) &d_pgtab, tabs.size() * sizeof(const int32_t*)));
        CK(cudaMemcpy((void*) d_pgtab, tabs.data(), tabs.size() * sizeof(const int32_t*), cudaMemcpyHostToDevice));
        if (l0 == 0) {   // stage 0: the host side
            CK(hmalloc((void**) &h_pages, (size_t) n_sess * max_pages * sizeof(int32_t), cudaHostAllocPortable));
            for (size_t i = 0; i < (size_t) n_sess * max_pages; ++i) h_pages[i] = -1;
            // handed out from the back: pages 0, 1, 2 .. (LAMINA_Q36_KV_PAGES=reverse: from the top down; shuffle: in a
            // fixed random order - checks that every kernel reads through the tables, the logits the same bits)
            free_pages.resize((size_t) pool_pages);
            for (int i = 0; i < pool_pages; ++i) free_pages[(size_t) i] = pool_pages - 1 - i;
            const char* order = std::getenv("LAMINA_Q36_KV_PAGES");
            if (order && std::string(order) == "reverse") std::reverse(free_pages.begin(), free_pages.end());
            if (order && std::string(order) == "shuffle") std::shuffle(free_pages.begin(), free_pages.end(), std::mt19937(1234));
            if (order && *order) std::fprintf(stderr, "lamina: K/V pool pages handed out in %s order\n", order);
        }
    }

    void alloc_session(Sess& ss) const {
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels;
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const Layer& L = m->layers[l];
            const bool here = l >= l0 && l < l1;   // another stage's layer: nothing here
            if (L.attn) {
                ss.conv.push_back(nullptr);
                ss.S.push_back(nullptr);
            } else {
                ss.conv.push_back(here ? dalloc(C * (g.ssm_d_conv - 1)) : nullptr);
                ss.S.push_back(here ? dalloc((size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size) : nullptr);
            }
        }
        if (m->has_mtp) {   // the MTP block (an attention layer at index n_layers): no recurrent state
            ss.conv.push_back(nullptr);
            ss.S.push_back(nullptr);
        }
        ss.hlast = dalloc((size_t) m->res_width());
        if (m->q4x && m->ple_layer >= 0 && (size_t) m->ple_layer >= l0 && (size_t) m->ple_layer < l1) {
            ss.ple_hist = dalloc((size_t) q4x::kPleHist * q4x::kHc * g.n_embd);
            ss.ple_tok = dalloc_t<int32_t>(2);
            CK(cudaMemset(ss.ple_tok, 0xff, 2 * sizeof(int32_t)));
        }
    }

    /// The current session: `i`'s state, cache and position become the engine's (conv / S / kc / vc / pos / hlast).
    void select(int i) {
        for_each([&](Engine& e) { e.select_own(i); });
    }
    void select_own(int i) {
        if (i == cur) return;
        sess[(size_t) cur].pos = pos;
        cur = i;
        load_cur();
    }
    void load_cur() {
        Sess& ss = sess[(size_t) cur];
        conv = ss.conv; S = ss.S;   // (K / V and the QSA keys: the pools, through pg_cur())
        hlast = ss.hlast;
        ple_hist = ss.ple_hist;
        ple_tok = ss.ple_tok;
        pos = ss.pos;
        ss.used = ++use_clock;
        ss.touched = ++touch_clock;
        set_delta_own(ss.rdelta);
    }
    /// The rotary offset the decode graphs read (a device scalar), for the current session.
    void set_delta_own(int32_t d) {
        sess[(size_t) cur].rdelta = d;
        if (!d_delta) return;
        hpin[60] = d;
        CK(cudaMemcpyAsync(d_delta, hpin + 60, 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));   // (the pinned word is reused)
    }

    void init(const Model& model, int ctx_, int tmax_, int n_sessions = 1, bool vision_ = false) {
        m = &model;
        ctx = ctx_;
        n_sess = std::max(1, std::min(n_sessions, kVerify));
        vision = vision_;
        tmax = std::max(tmax_, kVerify);
        on();
        const auto& g = m->g;
        const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) std::max<int64_t>(1, m->top_k),
                     FF = (size_t) g.n_ff;
        const int64_t FW = m->moe ? g.n_ff_shexp : g.n_ff;   // the shared expert's width, or the dense FFN's
        const size_t C = (size_t) g.ssm_conv_channels;
        CK(stream_new(&st, cudaStreamNonBlocking));
        const size_t RW = (size_t) m->res_width(), HD_ = (size_t) q4x::kHc * N;   // a residual row; hc_dim (Qwen4)
        x = dalloc(T * RW); h = dalloc(T * N); y = dalloc(T * N); hmain = dalloc(T * RW);
        if (m->q4x) {
            const int v = 1;
            CK(cudaMemcpyToSymbol(g_gdn_sig, &v, sizeof v));   // the GDN output gate: sigmoid
            hcn = dalloc(T * HD_); hgate = dalloc(T * HD_);
            hhead = dalloc(T * N);   // the head mixer's rows (the logits read them)
            if (m->has_mtp) {
                mseed = dalloc(T * HD_);
                hhead_m = dalloc(T * N);
                ple_hist_bak = dalloc((size_t) q4x::kPleHist * HD_);
                ple_tok_bak = dalloc_t<int32_t>(2);
            }
            hdi = dalloc(T * (size_t) (m->hc_lr + q4x::kHc)); hlo = dalloc(T * (size_t) m->hc_lr);
            if (fuse_q && HD_ % 32 == 0 && m->hc_lr % 32 == 0) {
                CK(dmalloc(&hcn_q, (size_t) kGemmT * (HD_ / 32) * sizeof(q36k::QB)));
                CK(dmalloc(&hlo_q, (size_t) kGemmT * (size_t) (m->hc_lr / 32) * sizeof(q36k::QB)));
            }
            hinj = dalloc(T * q4x::kHc);
            if (m->qsa) {   // the QSA indexer's step buffers and the selection masks
                iq = dalloc(T * (size_t) m->idx_heads * q4x::kIdxDim);
                ik = dalloc(T * (size_t) q4x::kIdxDim);
                iqn = dalloc(T * (size_t) m->idx_heads * q4x::kIdxDim);
                bool any16 = m->mtp.idx_q16 != nullptr;
                for (const Layer& L : m->layers) any16 = any16 || L.idx_q16 != nullptr;
                if (any16 && T > kGemmT) {   // the widest projection (q: heads x 128 rows of n_embd)
                    idx_w32_n = (size_t) m->idx_heads * q4x::kIdxDim * (size_t) m->g.n_embd;
                    idx_w32 = dalloc(idx_w32_n);
                }
                sel_words = (ctx + 31) / 32;
                selm = dalloc_t<uint32_t>(T * (size_t) sel_words);
                const size_t pools = (size_t) (ctx / m->idx_blk + 1);
                // dynamic + the kernel's ~5 KiB of static shared memory within sm_86's 99 KiB a block
                if (pools * sizeof(float) <= (size_t) 88 * 1024)
                    CK(cudaFuncSetAttribute(q4x::k_idx_select, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            (int) (pools * sizeof(float))));
                if (pools * sizeof(float) > (size_t) 88 * 1024 || (sel_pg && T > kGemmT))
                    sel_scratch = dalloc((size_t) kSelRows * pools);   // long contexts, or the prompt rows' grid scores
                if (sel_mb || n_sess > 1) sc_dec = dalloc((size_t) kGemmT * pools);   // (batch rows score on the grid too)   // LAMINA_Q4X_SEL_MB: the decode rows' scores
                if (sel_mr || sel_topk) {   // the grids from what the GPU holds at once (k_idx_topk_mb's barriers)
                    int dev = 0, sms = 0, per = 0;
                    CK(cudaGetDevice(&dev));
                    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
                    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, q4x::k_idx_score_mr, 256, 0));
                    mr_grid = sms * std::max(per, 1);
                    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, q4x::k_idx_topk_mb, q4x::kTopkT, 0));
                    topk_resident = sms * per;
                    if (sel_topk && m->idx_blk == 4 && topk_resident >= kGemmT)
                        topk_sync = dalloc_t<q4x::TopkSync>(kGemmT);   // zeroed
                }
            }
            if (m->ple_layer >= 0 && (size_t) m->ple_layer >= l0 && (size_t) m->ple_layer < l1) {
                pemb = dalloc(T * N); pkey = dalloc(T * HD_); pval = dalloc(T * N);
                pgat = dalloc(T * HD_); pnrm = dalloc(T * HD_);
            }
        }
        qkv = dalloc(T * C); hc = dalloc(T * C); z = dalloc(T * g.ssm_value_dim);
        alpha = dalloc(T * g.ssm_v_heads); beta = dalloc(T * g.ssm_v_heads); gdn_y = dalloc(T * g.ssm_value_dim);
        qg = dalloc(T * 2 * g.n_head * g.head_dim); kx = dalloc(T * g.n_head_kv * g.head_dim);
        vx = dalloc(T * g.n_head_kv * g.head_dim); q = dalloc(T * g.n_head * g.head_dim);
        gate = dalloc(T * g.n_head * g.head_dim); att = dalloc(T * g.n_head * g.head_dim);
        logits_r = dalloc(T * (g.n_expert + 1));
        eparts = dalloc(T * Kp * N); moe_out = dalloc(T * N);
        sg = dalloc(T * FW); su = dalloc(T * FW); shh = dalloc(T * FW); sy = dalloc(T * N);
        sgate = dalloc(T); ewts = dalloc(T * Kp); logits = dalloc((size_t) kVerify * g.n_vocab);
        const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, FW,
                                                     m->q4x ? (int64_t) q4x::kHc * g.n_embd : 0});
        CK(dmalloc(&q8, K::native_q8_1_bytes(max_in, 1) * T));
        CK(dmalloc(&xq, K::native_q8_1_bytes((int) N, 1) * T));
        if (il_mode) {
            CK(dmalloc(&q8_il, K::native_q8_1_il_bytes(max_in, 8)));
            CK(dmalloc(&xq_il, K::native_q8_1_il_bytes((int) N, 8)));
            for (const Layer& L : m->layers)
                for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down,
                                     &L.ffn_gate, &L.ffn_up, &L.ffn_down})
                    il_quant = il_quant || (w->d != nullptr && w->type != 8 && il_pays(w->type, 3));
        }
        // Qwen4's MTP block projects T x kHc rows of [enorm | hnorm] (2 * n_embd wide, forward_mtp's eh_proj): twice
        // T x max_in.  Both prompt-projection buffers hold the wider of the two (before: an overflow past mq_dx / x16 on
        // every MTP prompt pass; the chunk-4096 crash)
        const size_t mtp_rows = (m->q4x && m->has_mtp) ? (size_t) T * q4x::kHc : 0;
        x16_cap = std::max<size_t>(T * (size_t) max_in, mtp_rows * 2 * (size_t) g.n_embd);
        x16 = dalloc_t<__half>(x16_cap);
        if (blas_new(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, st) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "lamina: cuBLAS handle failed\n");
            throw Fatal{1};
        }
        // the F32 projections' widest output: the router with the shared expert's gate (n_expert + 1), or GDN alpha / beta
        sk_part = dalloc((size_t) kSplitK * T * (size_t) std::max<int64_t>(g.n_expert + 1, g.ssm_v_heads));
        const bool mmq_built = MMQ::built() && std::getenv("LAMINA_Q36_NO_MMQ") == nullptr;
        use_mmq = mmq_built && m->moe;   // the prompt's experts on MMQ
        auto mmq_ok = [&](const Layer& L) {
            return MMQ::supported(L.L.gu_type) && MMQ::supported(L.L.d_type) && MMQ::fits(L.L.gu_type, 2 * g.n_ff) &&
                   MMQ::fits(L.L.d_type, g.n_embd);
        };
        for (const Layer& L : m->layers) use_mmq = use_mmq && mmq_ok(L);
        if (m->has_mtp) use_mmq = use_mmq && mmq_ok(m->mtp);
        if (mmq_built) {   // the prompt's projections on MMQ (apply)
            mctx = std::make_unique<MMQ::Context>();
            mq_dx_cap = std::max(MMQ::q8_bytes(T, max_in), MMQ::q8_bytes((int64_t) mtp_rows, 2 * g.n_embd));
            CK(dmalloc(&mq_dx, mq_dx_cap));
        }
        if (use_mmq) {
            const int64_t ne = (int64_t) T * Kp;
            rcnt = dalloc_t<int32_t>((size_t) g.n_expert);
            rcur = dalloc_t<int32_t>((size_t) g.n_expert);
            rbounds = dalloc_t<int32_t>((size_t) g.n_expert + 1);
            rmax = dalloc_t<int32_t>(1);
            ident_rows = MMQ::ids_table_rows(ne);
            ident = dalloc_t<int32_t>((size_t) ident_rows);
            rinv = dalloc_t<int32_t>((size_t) ne);
            CK(cudaDeviceSynchronize());   // ident's cudaMemset (legacy stream) before the iota on the non-blocking stream
            MMQ::iota(ident, ident_rows, st);
            CK(dmalloc(&mq_x, MMQ::q8_bytes(ne, g.n_embd)));
            CK(dmalloc(&mq_hq, MMQ::q8_bytes(ne, g.n_ff)));
            mq_gu = dalloc((size_t) ne * 2 * FF);
            mq_h = dalloc((size_t) ne * FF);
        }
        if (m->moe)
            std::fprintf(stderr, "lamina: prompt experts on %s\n", use_mmq ? "MMQ (int8)" : "the native grouped kernels");
        {
            std::string gerr;
            int64_t big = 0;
            auto take = [&](const Layer& L) {
                for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down})
                    big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
            };
            for (const Layer& L : m->layers) take(L);
            if (m->q4x) {   // the hyper-connection products (their prompt rows may take the FP16 GEMM)
                for (const Layer& L : m->layers)
                    for (const Mat* w : {&L.hc_attn_di, &L.hc_attn_up, &L.hc_ffn_di, &L.hc_ffn_up})
                        big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
                for (const Mat* w : {&m->hc_head_down, &m->hc_head_up})
                    big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
            }
            if (m->has_mtp) {
                take(m->mtp);
                big = std::max<int64_t>(big, (int64_t) m->eh_proj.n_in * m->eh_proj.n_out);
            }
            if (!gemm.init(st, gerr)) {
                std::fprintf(stderr, "lamina: prompt GEMM: %s\n", gerr.c_str());
                throw Fatal{1};
            }
            constexpr size_t kGemmWs = 32u << 20;   // the cuBLAS workspace, as the Flash-Next prompt path's
            uint16_t* gscr = dalloc_t<uint16_t>((size_t) big);
            void* gws = nullptr;
            CK(dmalloc(&gws, kGemmWs));
            gemm.set_buffers(gscr, big, gws, kGemmWs);
        }
        CK(dmalloc(&escr, K::native_expert_scratch_bytes((int64_t) (T * Kp), (int64_t) FF)));
        ids = dalloc_t<int32_t>(T * Kp);
        grp_ptr = dalloc_t<unsigned long long>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        grp_start = dalloc_t<int32_t>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        n_groups = dalloc_t<int32_t>(1);
        ent_dst = dalloc_t<int32_t>(T * Kp);
        ent_tok = dalloc_t<int32_t>(T * Kp);
        tok = dalloc_t<int32_t>(T);
        pos0 = dalloc_t<int32_t>(1);
        pick = dalloc_t<int32_t>(kVerify);
        amv = dalloc((size_t) kArgBlocks * kVerify);
        ami = dalloc_t<int32_t>((size_t) kArgBlocks * kVerify);
        CK(hmalloc((void**) &hpin, 64 * sizeof(int32_t), cudaHostAllocDefault));
        n_chunk = (ctx + kChunkCells - 1) / kChunkCells;
        for (int r = 1; r <= kVerify; ++r)   // the decode attention's shared memory: past 48 KB from 3 rows
            CK(cudaFuncSetAttribute(kAttnDec[m->kv_q8][r - 1], cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int) attn_dec_smem((int) (g.n_head / g.n_head_kv), r)));
        CK(cudaFuncSetAttribute(kFaPrompt[m->kv_q8][g.n_head / g.n_head_kv - 1], cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int) fa_smem()));
        att_rows = (int) (g.n_head * std::min<int64_t>((int64_t) T, kGemmT));   // the decode branch's rows
        pacc = dalloc((size_t) att_rows * n_chunk * g.head_dim);
        pm = dalloc((size_t) att_rows * n_chunk);
        pl = dalloc((size_t) att_rows * n_chunk);
        if (m->qsa && att_plist) {   // the decode attention's page lists
            plist = dalloc_t<int32_t>((size_t) kGemmT * n_chunk);
            pcount = dalloc_t<int32_t>(kGemmT);
        }
        for (size_t l = 0; l < m->layers.size(); ++l) {   // the verify windows' GDN inputs (one set, whichever session runs)
            const Layer& L = m->layers[l];
            if (L.attn || l < l0 || l >= l1) {
                for (auto* v : {&v_qkv, &v_hc, &v_alpha, &v_beta}) v->push_back(nullptr);
            } else {
                v_qkv.push_back(dalloc((size_t) kVerify * C));
                v_hc.push_back(dalloc((size_t) kVerify * C));
                v_alpha.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
                v_beta.push_back(dalloc((size_t) kVerify * g.ssm_v_heads));
            }
        }
        if (m->has_mtp) {
            mtp_cat = dalloc(T * 2 * N * (m->q4x ? q4x::kHc : 1));
            hmtp = dalloc(T * RW);
            logits_m = dalloc((size_t) g.n_vocab);
            tok_m = dalloc_t<int32_t>(T);
            pos0_m = dalloc_t<int32_t>(1);
            pick_m = dalloc_t<int32_t>(1);
            p_draft = dalloc(1);
        }
        sess.resize((size_t) n_sess);
        gsets.resize((size_t) n_sess);
        // the pooled K / V cache: its size, every session up to the context
        if (m->qsa && (m->idx_blk <= 0 || kPage % m->idx_blk != 0)) {
            std::fprintf(stderr, "lamina: the QSA block (%d cells) does not divide the K/V pool's page (%d)\n", m->idx_blk, kPage);
            throw Fatal{1};
        }
        max_pages = pages_of(ctx);
        pool_pages = pool_pages_for(kv_pool_want, ctx, n_sess);
        pool_cells = pool_pages * kPage;
        {   // the caches: said before they fail (the pool's K / V in the --kv format for the attention layers and the MTP
            // block, Qwen4 QSA's key caches, and each session's recurrent state)
            size_t n_attn = m->has_mtp ? 1 : 0, n_gdn = 0, n_qsa = 0;
            for (const Layer& L : m->layers) {
                (L.attn ? n_attn : n_gdn) += 1;
                n_qsa += m->qsa && L.attn && L.has_idx() ? 1 : 0;
            }
            const size_t cell = (size_t) g.n_head_kv * m->kv_row() * 2 * n_attn +
                                (m->qsa ? (size_t) q4x::kIdxDim * 2 * n_qsa * (m->idx_blk + 1) / m->idx_blk : 0);
            const size_t pool_b = cell * (size_t) pool_cells,
                         per_s = (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4 * n_gdn;
            size_t fr0 = 0, tot0 = 0;
            CK(cudaMemGetInfo(&fr0, &tot0));
            if (l0 == 0 && (n_sess > 1 || kv_pool_want > 0))
                std::fprintf(stderr, "lamina: K/V pool: %d cells (%d pages of %d) for %d session(s) of up to %d cells, %.2f GiB "
                             "(%s), + %.2f GiB of recurrent state; %.2f GiB free before them\n", pool_cells, pool_pages,
                             kPage, n_sess, ctx, (double) pool_b / (1 << 30),
                             pool_pages == n_sess * max_pages ? "every session at the full context"
                                                              : "--kv-pool-cells: shared, idle sessions evicted as needed",
                             (double) per_s * n_sess / (1 << 30), (double) fr0 / (1 << 30));
            if (n_sess > 1 && pool_b + per_s * (size_t) n_sess + ((size_t) 1 << 30) > fr0) {
                std::fprintf(stderr, "lamina: not enough VRAM for %d slots and a K/V pool of %d cells (%.2f GiB, %.2f GiB "
                             "free): use fewer slots (\"parallel\" / --batch), a smaller --kv-pool-cells or a shorter "
                             "--max-context\n", n_sess, pool_cells, (double) (pool_b + per_s * n_sess) / (1 << 30),
                             (double) fr0 / (1 << 30));
                throw Fatal{1};
            }
        }
        alloc_pool();
        for (Sess& ss : sess) alloc_session(ss);
        if (n_sess > 1) {   // the batch rows' tables: per state index the session pointers, on the device
            const size_t ns = sess[0].conv.size();
            std::vector<float*> hcs(ns * (size_t) n_sess), hs(hcs);
            for (size_t li = 0; li < ns; ++li)
                for (int s_ = 0; s_ < n_sess; ++s_) {
                    hcs[li * n_sess + s_] = sess[(size_t) s_].conv[li];
                    hs[li * n_sess + s_] = sess[(size_t) s_].S[li];
                }
            auto upload = [](void** dst, const void* src, size_t bytes) {
                CK(dmalloc(dst, bytes));
                CK(cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice));
            };
            upload((void**) &d_conv_tab, hcs.data(), hcs.size() * sizeof(float*));
            upload((void**) &d_S_tab, hs.data(), hs.size() * sizeof(float*));
            if (m->q4x) {   // Qwen4's per-session state for batch rows: the PLE histories (the QSA keys: the pools)
                std::vector<int32_t*> ht((size_t) n_sess);
                std::vector<float*> hh((size_t) n_sess);
                for (int s_ = 0; s_ < n_sess; ++s_) {
                    ht[(size_t) s_] = sess[(size_t) s_].ple_tok;
                    hh[(size_t) s_] = sess[(size_t) s_].ple_hist;
                }
                upload((void**) &d_pletok_tab, ht.data(), ht.size() * sizeof(int32_t*));
                upload((void**) &d_plehist_tab, hh.data(), hh.size() * sizeof(float*));
                d_rj = dalloc_t<int32_t>(kVerify);
            }
            d_rcell = dalloc_t<int32_t>(kVerify);
            d_rslot = dalloc_t<int32_t>(kVerify);
            d_rdelta = dalloc_t<int32_t>(kVerify);
            d_gslot = dalloc_t<int32_t>(kVerify);
            d_grow0 = dalloc_t<int32_t>(kVerify);
            d_gcnt = dalloc_t<int32_t>(kVerify);
            CK(hmalloc((void**) &hrow, 128 * sizeof(int32_t), cudaHostAllocDefault));
        }
        if (vision) {
            d_mtab = dalloc_t<int32_t>((size_t) ctx * 3);
            d_map = dalloc_t<int32_t>(T);
            CK(hmalloc((void**) &h_map, T * sizeof(int32_t), cudaHostAllocDefault));
        }
        d_delta = dalloc_t<int32_t>(1);
        if (nxt != nullptr) CK(event_new(&ev_hand, cudaEventDisableTiming));
        for (int i = 0; i < 2 && split; ++i) {
            if (nxt != nullptr) CK(event_new(&ev_out[i], cudaEventDisableTiming));
            if (l0 > 0) {
                x_in[i] = dalloc(T * RW);
                CK(event_new(&ev_free[i], cudaEventDisableTiming));
            }
        }
        cur = 0;
        load_cur();
        CK(cudaDeviceSynchronize());   // every legacy-stream cudaMemset of the buffers above is done
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "lamina: context %d cells, prompt chunk %d%s, %.2f GiB of VRAM free\n", ctx, tmax,
                     m->has_mtp ? ", MTP block loaded" : "", (double) fr / (1 << 30));
    }

    /// The recurrent state and the cache to a fresh sequence (the current session's pages back to the pool).
    void reset() {
        release(cur);
        for_each([](Engine& e) { e.reset_own(); });
    }
    void reset_own() {
        const auto& g = m->g;
        for (size_t l = 0; l < conv.size(); ++l) {
            if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
            if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
        }
        CK(cudaMemsetAsync(hlast, 0, (size_t) m->res_width() * 4, st));
        if (ple_hist) CK(cudaMemsetAsync(ple_hist, 0, (size_t) q4x::kPleHist * q4x::kHc * g.n_embd * 4, st));
        if (ple_tok) CK(cudaMemsetAsync(ple_tok, 0xff, 2 * sizeof(int32_t), st));
        CK(cudaStreamSynchronize(st));
        pos = 0;
        sess[(size_t) cur].pos = 0;
        set_delta_own(0);
    }

    /// y [T][n_out] = W x [T][n_in] on the native MMVQ, 8 columns per launch.
    void mm(const Mat& w, const float* xin, float* out, int T) {
        prep(xin, w.n_in, T, q8);
        apply(w, q8, out, T);
    }
    /// y [T][n_out] = W [n_out][n_in] (f32) x [T][n_in]: a decode batch on the warp-per-row kernel, a prompt chunk on
    /// cuBLAS's FP32 GEMM (the router and the GDN alpha / beta stay in FP32, as llama.cpp keeps them).
    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
        if (T <= kGemmT) {
            k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            return;
        }
        static const bool blas_f32 = std::getenv("LAMINA_Q36_BLAS_F32") != nullptr;   // the hipBLAS / cuBLAS SGEMM (A/B)
        if (!blas_f32 && n_in % 4 == 0) {
            // K split so that about 128 blocks run (the partials summed in a fixed order: deterministic); TM = 4 rows per
            // thread for the 256-wide router, 1 for the narrow ones (alpha / beta 32, the gate 1)
            const int tm = n_out > 64 ? 4 : 1;
            const int gx = (n_out + 63) / 64, gy = (T + 16 * tm - 1) / (16 * tm);
            const int want = std::max(1, std::min(kSplitK, 128 / std::max(1, gx * gy)));
            const int kz = (n_in / want + 15) / 16 * 16;
            const int splits = (n_in + kz - 1) / kz;
            float* dst = splits > 1 ? sk_part : out;
            if (tm == 4) k_sgemm_nt<4><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            else k_sgemm_nt<1><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            if (splits > 1)
                k_sum_splits<<<grid1((int64_t) T * n_out), kThreads, 0, st>>>(sk_part, out, (int64_t) T * n_out, splits);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W, n_in, xin, n_in, &zero, out, n_out) !=
            CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "lamina: cublasSgemm failed\n");
            throw Fatal{1};
        }
    }

    /// A batch above kGemmT tokens (a prompt chunk) runs its projections on llama.cpp's MMQ where it has the weight type
    /// (int8 tensor cores, the activations rounded to q8_1, as llama.cpp's prompt path does: the Q8_0 matrices of
    /// unsloth's files), else as GEMMs (prefill::Gemm::native: the GGUF blocks dequantized to FP16, the activations
    /// FP16); a decode batch on the native MMVQ (q8_1 activations).
    static constexpr int kGemmT = 8;
    void prep(const float* xin, int n, int T, void* xq81) {
        if (T > kGemmT) {
            px = xin;
            pn = n;
            pq = -1;
            p16 = false;
        } else {
            quant(xin, n, T, xq81);
        }
    }
    void apply(const Mat& w, const void* xq81, float* out, int T) {
        if (T <= kGemmT) {
            mmq(w, xq81, out, T);
        } else if (mq_dx != nullptr && MMQ::fits(w.type, w.n_out)) {
            if (MMQ::q8_bytes(T, pn) > mq_dx_cap) {
                std::fprintf(stderr, "lamina: a prompt projection of %d rows x %d needs %zu bytes, mq_dx holds %zu\n", T, pn,
                             MMQ::q8_bytes(T, pn), mq_dx_cap);
                throw Fatal{1};
            }
            if (pq != w.type) {
                MMQ::quantize(px, nullptr, mq_dx, w.type, pn, pn, T, st);
                pq = w.type;
            }
            mctx->run_dense(w.d, w.type, w.n_out, w.n_in, mq_dx, T, out, w.n_out, st);
        } else {
            if ((size_t) pn * T > x16_cap) {
                std::fprintf(stderr, "lamina: a prompt projection of %d rows x %d needs %zu halves, x16 holds %zu\n", T, pn,
                             (size_t) pn * T, x16_cap);
                throw Fatal{1};
            }
            if (!p16) {
                k_to_f16<<<grid1((int64_t) pn * T), kThreads, 0, st>>>(px, x16, (int64_t) pn * T);
                p16 = true;
            }
            gemm.native((const uint16_t*) x16, w.type, w.d, out, T, w.n_out, w.n_in);
        }
    }
    /// x [T][n] -> its q8_1 image (T contiguous columns: one vector of T * n), for every matrix that reads x; xq's and
    /// q8's with their interleaved copy for 2-8 rows where il_quant.
    void quant(const float* xin, int n, int T, void* xq81) {
        bool* ok = il_ok(xq81);
        if (ok && il_mode && il_quant && T >= 2 && T <= 8) {
            K::native_quantize_q8_1_il(xin, xq81, il_buf(xq81), n, T, st);
            *ok = true;
            return;
        }
        if (ok) *ok = false;
        K::native_quantize_q8_1(xin, xq81, n * T, 1, st);
    }
    bool* il_ok(const void* p) { return p == xq ? &xq_il_ok : p == q8 ? &q8_il_ok : nullptr; }
    void* il_buf(const void* p) { return p == xq ? xq_il : p == q8 ? q8_il : nullptr; }
    /// A kernel wrote new q8_1 rows into xq or q8: the interleaved copy is not theirs (mmq makes it when it is read).
    void il_stale(const void* p) {
        if (bool* ok = il_ok(p)) *ok = false;
    }
    /// Whether a window of T rows takes a matrix of this format on native_mmvq_il: where that is the faster on the RTX
    /// 3090 (mmvq_il_parity --bench27, Qwen3.8-27B's shapes): Q6_K from 2 rows, Q4_K / Q5_K / IQ4_XS from 3, Q8_0 from 4.
    static bool il_pays(int type, int T) {
        switch (type) {
        case 14: return T >= 2;
        case 12: case 13: case 23: return T >= 3;
        case 8: return T >= 4;
        default: return false;
        }
    }
    // ---- decode kernels of this engine (q36_kernels.cuh), each the old kernel's bits (LAMINA_Q36_VERIFY=1 compares)
    bool fast_k = std::getenv("LAMINA_Q36_OLD_KERNELS") == nullptr;
    bool verify_k = std::getenv("LAMINA_Q36_VERIFY") != nullptr;
    float* vbuf = nullptr;                       // verify scratch (vscratch)
    size_t vbuf_n = 0;
    /// the checks' scratch, of at least n floats: a bigger one when a check needs it (each goes at the end)
    float* vscratch(size_t n) {
        if (n > vbuf_n) {
            CK(dmalloc((void**) &vbuf, n * 4));
            vbuf_n = n;
        }
        return vbuf;
    }
    long long v_calls = 0, v_bad = 0;
    std::map<std::string, long long> v_by;   // mismatches per check
    void verify_cmp(const char* what, const float* a, const float* b, size_t n, const std::string& tag = "") {
        CK(cudaStreamSynchronize(st));
        std::vector<float> ha(n), hb(n);
        CK(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        if (std::memcmp(ha.data(), hb.data(), n * 4) != 0) {
            ++v_bad;
            size_t i = 0;
            while (i < n && std::memcmp(&ha[i], &hb[i], 4) == 0) ++i;
            if (++v_by[what] <= 3)
                std::fprintf(stderr, "lamina-q36 VERIFY MISMATCH %s%s: first at %zu of %zu: new %g old %g (bits %08x %08x)\n", what,
                             tag.c_str(), i, n, (double) ha[i], (double) hb[i], *(unsigned*) &ha[i], *(unsigned*) &hb[i]);
        }
    }
    /// A Q8_0 matrix of at most 2048 inputs for T <= 8 columns: one warp per row (q36k::k_q8_rows) in place of the
    /// 4-warp block of native_small_mmvq_kernel; the same bits.
    bool q8_small(const Mat& w, const void* xq81, float* out, int T) {
        if (!fast_k || w.type != 8 || T < 1 || T > 8 || w.n_in % 32 != 0) return false;
        const int nb = w.n_in / 32;
        if (nb > 64) return false;
        const void* wp = w.d;
        const half* dpl = nullptr;
        const int NJ = nb <= 32 ? 1 : 2;
#define Q36_Q8(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (NJ == 1) q36k::launch_q8_rows<NCV, 1, false>(wp, dpl, xq81, out, nb, w.n_out, st);                  \
        else q36k::launch_q8_rows<NCV, 2, false>(wp, dpl, xq81, out, nb, w.n_out, st);                          \
        break;
        switch (T) { Q36_Q8(1) Q36_Q8(2) Q36_Q8(3) Q36_Q8(4) Q36_Q8(5) Q36_Q8(6) Q36_Q8(7) Q36_Q8(8) }
#undef Q36_Q8
        if (verify_k) {
            float* vb = vscratch((size_t) T * w.n_out);
            const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
            for (int c0 = 0; c0 < T; c0 += 8) {
                const int nc = std::min(8, T - c0);
                K::native_mmvq(w.type, w.d, (const char*) xq81 + (size_t) c0 * qb, vb + (size_t) c0 * w.n_out, w.n_in, w.n_out,
                               nc, st);
            }
            verify_cmp("q8_small", out, vb, (size_t) T * w.n_out,
                       " n_in " + std::to_string(w.n_in) + " n_out " + std::to_string(w.n_out) + " T " + std::to_string(T));
        }
        return true;
    }
    // ---- the q8_1 images produced by the norm kernels themselves (fast_k, T <= kGemmT): xq_ready = the layer's input h is
    // already quantized in xq (k_moe_out_small of the layer before), xq_post = the MoE input h is (k_add_rms_q)
    bool xq_ready = false, xq_post = false;
    // Qwen4 decode fusions, each giving the same bits as the separate kernels (logits byte-compared, RTX 3090 + 3060):
    // fuse_hc: each hyper-connection combine and the next mixer's norm in one launch (k_hc_comb_norm); hcn_ready: the layer
    // before left this layer's normed streams in hcn.  fuse_mixq: the mix writes h's q8_1 image (k_hc_mix_q).  fuse_q: the
    // HC norm and low-rank step write their q8_1 images.  sel_mb: a decode step's QSA block scores on a grid (k_idx_score;
    // alone, k_idx_select scored every block on one SM and decode slowed with the context).  LAMINA_Q4X_<NAME>=0: off.
    static bool env_on(const char* k) {
        const char* v = std::getenv(k);
        return v == nullptr || std::string(v) != "0";
    }
    const bool fuse_hc = env_on("LAMINA_Q4X_FUSE_HC");
    bool hcn_ready = false;
    const bool fuse_mixq = env_on("LAMINA_Q4X_FUSE_MIXQ");
    const bool fuse_q = env_on("LAMINA_Q4X_FUSE_Q");
    void *hcn_q = nullptr, *hlo_q = nullptr;   // the q8_1 images of hcn and hlo (fuse_q), kGemmT rows
    const bool sel_mb = env_on("LAMINA_Q4X_SEL_MB");
    // the decode selection on the whole GPU, each the same bits as the path it replaces (q4x_kernels.cuh;
    // tools/qwen35/qsa_mb_parity.cu): sel_mr scores the window's rows in one launch (k_idx_score_mr), sel_topk takes the
    // top-k on up to 32 blocks a row (k_idx_topk_mb, block size 4), att_plist walks the decode attention over the pages
    // some row selects (k_sel_pages).  LAMINA_Q4X_<NAME>=0: off.
    const bool sel_mr = env_on("LAMINA_Q4X_SEL_MR");
    const bool sel_topk = env_on("LAMINA_Q4X_SEL_TOPK");
    const bool att_plist = env_on("LAMINA_Q4X_ATT_PLIST");
    q4x::TopkSync* topk_sync = nullptr;              // sel_topk: the rows' barrier state (null: k_idx_select)
    int topk_resident = 0, mr_grid = 0;              // k_idx_topk_mb blocks the GPU holds at once; k_idx_score_mr's wave
    int32_t *plist = nullptr, *pcount = nullptr;     // att_plist: the page lists [kGemmT][n_chunk] and counts [kGemmT]
    int topk_grid(int T, int max_pools) const {     // a row's thread blocks: what its blocks need, all resident
        const int want = ((max_pools + 63) / 64 + q4x::kTopkMinGroups - 1) / q4x::kTopkMinGroups;
        return std::max(1, std::min({q4x::kTopkMaxCh, want, topk_resident / T}));
    }
    // fa_skip: a prompt chunk's QSA attention walks only the tiles its tokens select (q36_attn.cuh k_fa_prompt; the same
    // bits: a tile no row sees changes nothing).  LAMINA_Q4X_FA_SKIP=0: every causal tile, masked.
    const bool fa_skip = env_on("LAMINA_Q4X_FA_SKIP");
    // sel_pg (opt-in, LAMINA_Q4X_SEL_PG=1): a prompt chunk's QSA block scores on the grid too (k_idx_score in kSelRows-row
    // groups, then the prescored select; the same bits on both GPUs at 128K).  Off by default: no measurable gain (128K
    // prompt 1% faster on both GPUs, 1-2% slower on one GPU), the prompt's cost is elsewhere.
    const bool sel_pg = [] { const char* v = std::getenv("LAMINA_Q4X_SEL_PG"); return v != nullptr && std::string(v) == "1"; }();
    size_t fa_smem() const { return sizeof(q36a::FaSmem) + (m->qsa && fa_skip ? q36a::fa_skip_bytes((int) ctx) : 0); }
    float* sc_dec = nullptr;
    void* vq = nullptr;
    void verify_q8(const char* what, const float* hsrc, int T, const std::string& tag) {
        const int N = (int) m->g.n_embd;
        const size_t qb = K::native_q8_1_bytes(N, 1);
        if (!vq) CK(dmalloc(&vq, qb * 8));
        K::native_quantize_q8_1(hsrc, vq, N * T, 1, st);
        const long long before = v_bad;
        verify_cmp(what, (const float*) xq, (const float*) vq, qb * (size_t) T / 4, tag);
        if (v_bad != before && std::getenv("LAMINA_Q36_VDEBUG") && v_by[what] <= 2) {   // a mismatching block, on the host
            std::vector<uint8_t> a(qb * (size_t) T), b(qb * (size_t) T);
            std::vector<float> hv((size_t) N * T);
            CK(cudaMemcpy(a.data(), xq, a.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), vq, b.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hv.data(), hsrc, hv.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t o = 0; o < a.size(); o += 36)
                if (std::memcmp(&a[o], &b[o], 36) != 0) {
                    const size_t blk = o / 36;
                    float t[32];
                    for (int l = 0; l < 32; ++l) t[l] = hv[blk * 32 + (size_t) l];
                    for (int off = 16; off > 0; off >>= 1) {   // the xor butterfly, lane by lane
                        float u[32];
                        for (int l = 0; l < 32; ++l) u[l] = t[l] + t[l ^ off];
                        std::memcpy(t, u, sizeof(u));
                    }
                    unsigned ds_a, ds_b;
                    std::memcpy(&ds_a, &a[o], 4);
                    std::memcpy(&ds_b, &b[o], 4);
                    std::fprintf(stderr, "VDEBUG block %zu: ds new %08x old %08x, qs bytes %s, cpu butterfly sum %.9g (half %04x)\n",
                                 blk, ds_a, ds_b, std::memcmp(&a[o + 4], &b[o + 4], 32) == 0 ? "equal" : "DIFFER", (double) t[0],
                                 (unsigned) __half_as_ushort(__float2half(t[0])));
                    break;
                }
        }
    }
    void prep_in(int T) {
        if (xq_ready && T <= kGemmT) {
            xq_ready = false;
            return;
        }
        xq_ready = false;
        prep(h, (int) m->g.n_embd, T, xq);
    }
    void add_rms_post(const Layer& L, int T) {
        const int N = (int) m->g.n_embd;
        xq_post = false;
        if (fast_k && T <= kGemmT) {
            if (verify_k) {
                if (!vx_) {
                    CK(dmalloc((void**) &vx_, (size_t) 8 * 2048 * 4));
                    CK(dmalloc((void**) &vh_, (size_t) 8 * 2048 * 4));
                }
                CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
                k_add_rms<<<T, kThreads, 0, st>>>(vx_, y, L.post_norm, vh_, N, m->eps);
            }
            q36k::k_add_rms_q<<<T, 256, 0, st>>>(x, y, L.post_norm, h, (q36k::QB*) xq, N, m->eps);
            il_stale(xq);
            xq_post = true;
            if (verify_k) {
                verify_cmp("add_rms x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                verify_cmp("add_rms h", h, vh_, (size_t) T * N, " T " + std::to_string(T));
                verify_q8("add_rms q8", h, T, " T " + std::to_string(T));
            }
            return;
        }
        k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.post_norm, h, N, m->eps);
    }
    /// The shared expert's gate + up + SwiGLU + q8_1 image (into q8) for T <= 4 rows in one launch (q36k::k_sh_gu), else false.
    bool shared_gu(const Layer& L, int T) {
        const int FS = (int) m->g.n_ff_shexp;
        const Mat &a = L.sh_gate, &b = L.sh_up;
        if (!fast_k || T < 1 || T > 4 || a.type != 8 || b.type != 8 || a.n_in != b.n_in || a.n_out != FS || b.n_out != FS ||
            a.n_in % 32 != 0 || a.n_in / 32 > 64 || a.n_in / 32 <= 32 || FS % 32 != 0)
            return false;
        const int nb = a.n_in / 32;
        const dim3 grid((unsigned) (FS / 32));
        const bool pkd = false;
        const uint8_t* wa = a.d;
        const uint8_t* wb = b.d;
        const half* da = nullptr;
        const half* db = nullptr;
#define Q36_SH(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (pkd)                                                                                             \
            q36k::k_sh_gu<NCV, 2, true><<<grid, 1024, 0, st>>>(wa, da, wb, db, (const q36k::QB*) xq,        \
                                                               (q36k::QB*) q8, nb, FS);                      \
        else                                                                                                 \
            q36k::k_sh_gu<NCV, 2, false><<<grid, 1024, 0, st>>>(wa, nullptr, wb, nullptr, (const q36k::QB*) xq, \
                                                                (q36k::QB*) q8, nb, FS);                     \
        break;
        switch (T) { Q36_SH(1) Q36_SH(2) Q36_SH(3) Q36_SH(4) }
        il_stale(q8);
#undef Q36_SH
        if (verify_k) {
            if (!vq) CK(dmalloc(&vq, K::native_q8_1_bytes((int) m->g.n_embd, 1) * 8));
            float* vg = vscratch((size_t) 16 * FS);
            float* vu = vg + (size_t) 8 * FS;
            mmq_ref(a, xq, vg, T);
            mmq_ref(b, xq, vu, T);
            K::native_swiglu_quantize_q8_1(vg, vu, vq, FS, T, st);
            verify_cmp("shared_gu q8", (const float*) q8, (const float*) vq, K::native_q8_1_bytes(FS, 1) * (size_t) T / 4,
                       " T " + std::to_string(T));
        }
        return true;
    }
    /// The old products (native MMVQ), for the checks.
    void mmq_ref(const Mat& w, const void* xq81, float* out, int T) {
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) xq81 + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in, w.n_out, nc, st);
        }
    }
    void group_old(const Layer& L, const int32_t* slot_of, int T, unsigned long long* o_ptr, int32_t* o_start, int32_t* o_ng,
                   int32_t* o_dst, int32_t* o_tok) {
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (slot_of)
            k_group_hy<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, slot_of, L.blobs, L.stride, o_ptr, o_start,
                                               o_ng, o_dst, o_tok);
        else
            k_group<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, L.blobs, L.stride, o_ptr, o_start, o_ng, o_dst,
                                            o_tok);
    }
    /// VERIFY: the old grouping of the current `ids` into scratch, compared with grp_ptr / grp_start / n_groups / ent_dst / ent_tok.
    void group_verify(const Layer& L, const int32_t* slot_of, int T) {
        if (!vgrp) CK(dmalloc((void**) &vgrp, 2048));
        unsigned long long* o_ptr = (unsigned long long*) vgrp;
        int32_t* o_start = (int32_t*) (o_ptr + 65);
        int32_t* o_ng = o_start + 66;
        int32_t* o_dst = o_ng + 2;
        int32_t* o_tok = o_dst + 64;
        group_old(L, slot_of, T, o_ptr, o_start, o_ng, o_dst, o_tok);
        CK(cudaStreamSynchronize(st));
        int nn = 0, no = 0;
        CK(cudaMemcpy(&nn, n_groups, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&no, o_ng, 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        bool bad = nn != no;
        if (!bad) {
            std::vector<unsigned long long> a((size_t) nn + 1), b((size_t) nn + 1);
            std::vector<int32_t> sa((size_t) nn + 1), sb((size_t) nn + 1), da(64), db(64), ta(64), tb(64);
            CK(cudaMemcpy(a.data(), grp_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), o_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sa.data(), grp_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sb.data(), o_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            const int tot = sa[(size_t) nn];
            CK(cudaMemcpy(da.data(), ent_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(db.data(), o_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ta.data(), ent_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tb.data(), o_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            bad = std::memcmp(a.data(), b.data(), (size_t) nn * 8) != 0 ||
                  std::memcmp(sa.data(), sb.data(), ((size_t) nn + 1) * 4) != 0 ||
                  std::memcmp(da.data(), db.data(), (size_t) tot * 4) != 0 ||
                  std::memcmp(ta.data(), tb.data(), (size_t) tot * 4) != 0;
        }
        if (bad) {
            ++v_bad;
            if (v_bad <= 20) std::fprintf(stderr, "lamina-q36 VERIFY MISMATCH group (T %d, groups %d vs %d)\n", T, nn, no);
        }
    }
    bool grouped_by_route = false;   // route_group already filled the group arrays of this layer
    /// The router's top-k and the grouping of the picks in one launch (T <= 8, 256 experts, 8 picks); the logits are in logits_r.
    /// `slot_of`: the hybrid mode's slot table (null: every expert resident).  Returns false when the old kernels must run.
    bool route_group(const Layer& L, const int32_t* slot_of, int T, int ld) {
        const int Kp = (int) m->top_k;
        grouped_by_route = false;
        if (!fast_k || T > 8 || m->g.n_expert != 256 || Kp != 8) return false;
        if (slot_of)
            q36k::k_route_group<true><<<1, dim3(32, 8), 0, st>>>(logits_r, ids, ewts, T, ld, slot_of, L.blobs, L.stride, grp_ptr,
                                                                 grp_start, n_groups, ent_dst, ent_tok);
        else
            q36k::k_route_group<false><<<1, dim3(32, 8), 0, st>>>(logits_r, ids, ewts, T, ld, nullptr, L.blobs, L.stride, grp_ptr,
                                                                  grp_start, n_groups, ent_dst, ent_tok);
        grouped_by_route = true;
        if (verify_k) {
            // the old top-k into scratch, the ids / weights compared, then the old grouping of the new ids
            float* vs = vscratch((size_t) 2 * T * Kp);
            int32_t* vid = (int32_t*) vs;
            float* vw = vs + (size_t) T * Kp;
            K::native_router_topk(logits_r, vid, vw, 256, Kp, T, st);
            verify_cmp("route ids", (const float*) ids, (const float*) vid, (size_t) T * Kp, " T " + std::to_string(T));
            verify_cmp("route weights", ewts, vw, (size_t) T * Kp, " T " + std::to_string(T));
            group_verify(L, slot_of, T);
        }
        return true;
    }
    /// The routed entries of T rows grouped per expert (k_group; with slot_of the hybrid mode's k_group_hy).
    void group_entries(const Layer& L, const int32_t* slot_of, int T) {
        if (grouped_by_route) {   // route_group did it
            grouped_by_route = false;
            return;
        }
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (fast_k && n_ent <= 64) {
            if (slot_of)
                q36k::k_group_small<true><<<1, 64, 0, st>>>(ids, n_ent, Kp, slot_of, L.blobs, L.stride, grp_ptr, grp_start,
                                                            n_groups, ent_dst, ent_tok);
            else
                q36k::k_group_small<false><<<1, 64, 0, st>>>(ids, n_ent, Kp, nullptr, L.blobs, L.stride, grp_ptr, grp_start,
                                                             n_groups, ent_dst, ent_tok);
            if (verify_k) group_verify(L, slot_of, T);
            return;
        }
        group_old(L, slot_of, T, grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
    }
    void* vgrp = nullptr;
    float *vx_ = nullptr, *vh_ = nullptr;
    /// The MoE block's end (k_moe_out) for T rows.
    void moe_end(int T, const int32_t* prow, const float* shared, const float* sgate_in, const float* wn, float* hout, int sgs = 1) {
        const int N = (int) m->g.n_embd, Kp = (int) m->top_k;
        const bool small = fast_k && T <= 8 && N <= 2048 && N % 256 == 0 && Kp <= 15;
        if (small && verify_k) {
            if (!vx_) {
                CK(dmalloc((void**) &vx_, (size_t) 8 * 2048 * 4));
                CK(dmalloc((void**) &vh_, (size_t) 8 * 2048 * 4));
            }
            CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
            k_moe_out<<<T, kThreads, 0, st>>>(vx_, eparts, prow, ewts, Kp, shared, sgate_in, sgs, wn, vh_, N, m->eps);
        }
        if (small) {
            const bool mkq = wn != nullptr && hout == h;   // the next layer's input, quantized here
            q36k::k_moe_out_small<<<T, 1024, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate_in, sgs, wn, hout, N, m->eps,
                                                      mkq ? (q36k::QB*) xq : nullptr);
            if (mkq) il_stale(xq);
            xq_ready = mkq;
            if (verify_k) {
                if (mkq) verify_q8("moe_out q8", hout, T, " T " + std::to_string(T));
                verify_cmp("moe_out x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                if (wn) verify_cmp("moe_out h", hout, vh_, (size_t) T * N, " T " + std::to_string(T));
            }
            return;
        }
        xq_ready = false;
        k_moe_out<<<T, kThreads, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate_in, sgs, wn, hout, N, m->eps);
    }
    /// y [T][n_out] = W x from x's q8_1 image, 8 columns per launch.
    void mmq(const Mat& w, const void* xq81, float* out, int T) {
        if (q8_small(w, xq81, out, T)) return;
        if (bool* ok = il_ok(xq81); ok && il_mode && T >= 2 && T <= 8 && il_pays(w.type, T)) {
            if (!*ok) {   // these rows' interleaved copy, on its first use
                K::native_q8_1_il_from(xq81, il_buf(xq81), w.n_in, T, st);
                *ok = true;
            }
            K::native_mmvq_il(w.type, w.d, xq81, il_buf(xq81), out, w.n_in, w.n_out, T, st, il_mode == 2);
            return;
        }
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) xq81 + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in,
                           w.n_out, nc, st);
        }
    }

    /// One layer for T rows: x (the residual) += mixer(h); then MoE; x += moe; `hout` = rms(x) * wn (the next norm).
    /// `li` indexes the layer's state; positions *dpos .. + T - 1 (device), p0 the same on the host (eager grids);
    /// `verify`: a verify window - the GDN state is read, not written (commit() writes it for the kept rows).
    // ---- Qwen4 (q4x): hyper-connections and PLE (q4x_kernels.cuh)
    /// LAMINA_Q4X_DUMP_LAYERS=FILE (debugging the port): a prompt chunk's residual after each layer, [layer][T][kHc N]
    /// f32 appended (llama.cpp's "l_last-N" in q36_llama_dump --dump-layers with LAMINA_DUMP_HC=1, [pos][layer][..]).
    /// LAMINA_Q4X_DUMP_L0=DIR (debugging): layer 0's intermediates of a prompt chunk, DIR/<what>.f32
    void q4x_dump_l0(const char* what, const float* d, size_t n) {
        static const char* dir = std::getenv("LAMINA_Q4X_DUMP_L0");
        if (dir == nullptr || warming) return;
        std::vector<float> hbuf(n);
        CK(cudaMemcpyAsync(hbuf.data(), d, n * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (FILE* f = std::fopen((std::string(dir) + "/" + what + ".f32").c_str(), "wb")) {
            std::fwrite(hbuf.data(), 4, n, f);
            std::fclose(f);
        }
    }
    void q4x_dump_layer(int T) {
        static const char* path = std::getenv("LAMINA_Q4X_DUMP_LAYERS");
        if (path == nullptr || warming) return;
        std::vector<float> hbuf((size_t) T * m->res_width());
        CK(cudaMemcpyAsync(hbuf.data(), x, hbuf.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (FILE* f = std::fopen(path, "ab")) {
            std::fwrite(hbuf.data(), 4, hbuf.size(), f);
            std::fclose(f);
        }
    }
    /// y [T][n_out] = W [n_out][n_in] (f32) x: the warp-per-row kernel for a decode batch, cuBLAS's SGEMM for a prompt
    /// chunk (the PLE products: too wide for f32mm's split-K partials).
    /// Qwen4 QSA for attention layer li over the step's T rows (h = the mixer input): the indexer's keys into the
    /// session's cache, the blocks the step completes pooled, the queries, and each row's selection mask (rs.sel).
    void qsa_select(const Layer& L, size_t li, int T, const int32_t* dpos, RowSel& rs) {
        const int N = (int) m->g.n_embd, D = q4x::kIdxDim, Hh = m->idx_heads;
        if (L.idx_q16 != nullptr) {   // the 16-bit projections
            h16big(L.idx_k16, L.idx16_bf, h, ik, N, D, T);
            h16big(L.idx_q16, L.idx16_bf, h, iq, N, Hh * D, T);
        } else {
            f32big(L.idx_k, h, ik, N, D, T);
            f32big(L.idx_q, h, iq, N, Hh * D, T);
        }
        // the key caches: the layer's pools, a session's cells through its page table (rs.pg; batch rows: rs.pgs by slot)
        if (rows_mode) {   // batch rows (decode or verify windows of several sessions): each row on its session's keys
            const int max_pools = ctx / m->idx_blk + 1;
            q4x::k_idx_store<<<T, D, 0, st>>>(ik, ikr[li], dpos, nullptr, d_rcell, rs.pgs, d_rslot);
            q4x::k_idx_pool_rows<<<T, D, 0, st>>>(ikr[li], ikp[li], L.idx_kn, d_rcell, d_rslot, rs.pgs, m->idx_blk, m->n_rot,
                                                   m->rope_base, m->eps);
            q4x::k_idx_q<<<dim3(T, Hh), D, 0, st>>>(iq, L.idx_qn, iqn, dpos, m->n_rot, m->rope_base, m->eps, d_rcell);
            if (sc_dec == nullptr) sc_dec = dalloc((size_t) kGemmT * max_pools);
            if (sel_mr && mr_grid > 0 && T <= q4x::kSelMaxRows)   // every row in one launch
                q4x::k_idx_score_mr<<<mr_grid, 256, 0, st>>>(iqn, ikp[li], nullptr, sc_dec, max_pools, dpos, T, Hh,
                                                             m->idx_blk, m->idx_ntop, 1.0f / sqrtf((float) D), d_rcell,
                                                             rs.pgs, d_rslot);
            else
            q4x::k_idx_score<<<dim3((unsigned) ((max_pools + 63) / 64), (unsigned) T), 256, 0, st>>>(
                iqn, ikp[li], nullptr, sc_dec, max_pools, dpos, Hh, m->idx_blk, m->idx_ntop, 1.0f / sqrtf((float) D), 0,
                d_rcell, rs.pgs, d_rslot);
            if (topk_sync != nullptr && T <= kGemmT)   // the top-k on up to 32 blocks a row
                q4x::k_idx_topk_mb<<<dim3((unsigned) topk_grid(T, max_pools), (unsigned) T), q4x::kTopkT, 0, st>>>(
                    sc_dec, max_pools, selm, sel_words, dpos, m->idx_ntop, topk_sync, d_rcell);
            else
            q4x::k_idx_select<<<T, 512, 0, st>>>(iqn, ikp[li], nullptr, selm, sel_words, dpos, Hh, m->idx_blk, m->idx_ntop,
                                                1.0f / sqrtf((float) D), 0, sc_dec, max_pools, true, d_rcell, rs.pgs,
                                                d_rslot);
            rs.sel = selm;
            rs.sel_words = sel_words;
            return;
        }
        const int32_t* pg = rs.pg;
        q4x::k_idx_store<<<T, D, 0, st>>>(ik, ikr[li], dpos, pg);
        q4x::k_idx_pool<<<(T + m->idx_blk - 1) / m->idx_blk + 1, D, 0, st>>>(ikr[li], ikp[li], L.idx_kn, dpos, T,
                                                                             m->idx_blk, m->n_rot, m->rope_base, m->eps, pg);
        q4x::k_idx_q<<<dim3(T, Hh), D, 0, st>>>(iq, L.idx_qn, iqn, dpos, m->n_rot, m->rope_base, m->eps);
        const int max_pools = ctx / m->idx_blk + 1;
        if (sel_mb && sc_dec != nullptr && T <= kGemmT) {   // decode: the scores over the whole GPU, then the select
            if (sel_mr && mr_grid > 0 && T <= q4x::kSelMaxRows)   // every row in one launch
                q4x::k_idx_score_mr<<<mr_grid, 256, 0, st>>>(iqn, ikp[li], pg, sc_dec, max_pools, dpos, T, Hh, m->idx_blk,
                                                             m->idx_ntop, 1.0f / sqrtf((float) D));
            else
            q4x::k_idx_score<<<dim3((unsigned) ((max_pools + 63) / 64), (unsigned) T), 256, 0, st>>>(
                iqn, ikp[li], pg, sc_dec, max_pools, dpos, Hh, m->idx_blk, m->idx_ntop, 1.0f / sqrtf((float) D));
            if (topk_sync != nullptr)   // the top-k on up to 32 blocks a row
                q4x::k_idx_topk_mb<<<dim3((unsigned) topk_grid(T, max_pools), (unsigned) T), q4x::kTopkT, 0, st>>>(
                    sc_dec, max_pools, selm, sel_words, dpos, m->idx_ntop, topk_sync);
            else
            q4x::k_idx_select<<<T, 512, 0, st>>>(iqn, ikp[li], pg, selm, sel_words, dpos, Hh, m->idx_blk, m->idx_ntop,
                                                1.0f / sqrtf((float) D), 0, sc_dec, max_pools, true);
        } else if (sel_pg && sel_scratch != nullptr && T > kGemmT) {   // a prompt chunk: kSelRows rows' scores on the grid
            for (int t0 = 0; t0 < T; t0 += kSelRows) {
                const int nr = std::min(kSelRows, T - t0);
                q4x::k_idx_score<<<dim3((unsigned) ((max_pools + 63) / 64), (unsigned) nr), 256, 0, st>>>(
                    iqn, ikp[li], pg, sel_scratch, max_pools, dpos, Hh, m->idx_blk, m->idx_ntop, 1.0f / sqrtf((float) D),
                    t0);
                q4x::k_idx_select<<<nr, 512, 0, st>>>(iqn, ikp[li], pg, selm, sel_words, dpos, Hh, m->idx_blk, m->idx_ntop,
                                                     1.0f / sqrtf((float) D), t0, sel_scratch, max_pools, true);
            }
        } else if (sel_scratch == nullptr) {   // the scores in shared memory
            q4x::k_idx_select<<<T, 512, (size_t) max_pools * sizeof(float), st>>>(iqn, ikp[li], pg, selm, sel_words, dpos,
                                                                               Hh, m->idx_blk, m->idx_ntop,
                                                                               1.0f / sqrtf((float) D));
        } else {   // long contexts: a global scratch row each, kSelRows rows a launch
            for (int t0 = 0; t0 < T; t0 += kSelRows)
                q4x::k_idx_select<<<std::min(kSelRows, T - t0), 512, 0, st>>>(iqn, ikp[li], pg, selm, sel_words, dpos, Hh,
                                                                              m->idx_blk, m->idx_ntop, 1.0f / sqrtf((float) D),
                                                                              t0, sel_scratch, max_pools);
        }
        rs.sel = selm;
        rs.sel_words = sel_words;
    }
    /// f32big for 16-bit W: a decode batch on k_gemv_h16 (k_gemv_f32's sums), a prompt chunk on the same SGEMM
    /// over W widened into idx_w32 (the same f32 matrix upload_f32 made)
    void h16big(const uint16_t* W, bool bf, const float* xin, float* out, int n_in, int n_out, int T) {
        if (T <= kGemmT) {
            if (bf) k_gemv_h16<true><<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            else k_gemv_h16<false><<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            return;
        }
        const size_t n = (size_t) n_in * (size_t) n_out;
        if (idx_w32 == nullptr || n > idx_w32_n) {
            std::fprintf(stderr, "lamina: no f32 scratch for a 16-bit indexer product of %zu weights\n", n);
            throw Fatal{1};
        }
        if (bf) k_widen_h16<true><<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(W, idx_w32, n);
        else k_widen_h16<false><<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(W, idx_w32, n);
        f32big(idx_w32, xin, out, n_in, n_out, T);
    }
    void f32big(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
        if (T <= kGemmT) {
            k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W, n_in, xin, n_in, &zero, out, n_out) !=
            CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "lamina: cublasSgemm failed\n");
            throw Fatal{1};
        }
    }
    /// A hyper-connection mixer over T residual rows at xs: out [T][N] = the block input; hinj its inject weights
    /// (when `di` has the inject rows).
    void hc_pre(const float* xs, const float* wnorm, const Mat& di, const Mat& up, int T, float* out) {
        const bool img = hc_img(T);
        q4x::k_hc_norm<<<dim3(T, q4x::kHc), 512, 0, st>>>(xs, wnorm, hcn, (int) m->g.n_embd, m->eps, img ? (q36k::QB*) hcn_q : nullptr);
        hc_rest(di, up, T, out, nullptr, img);
    }
    /// LAMINA_Q4X_FUSE_Q: the HC norm and the low-rank step write their outputs' q8_1 images for the next products (the
    /// same images native_quantize_q8_1 makes: one quantize launch fewer for each of them), decode steps and windows only.
    bool hc_img(int T) const { return fuse_q && hcn_q != nullptr && T <= kGemmT; }
    /// hc_pre after its norm (hcn already written: k_hc_comb_norm).  hq: also out's q8_1 image (k_hc_mix_q); img: the
    /// norm wrote hcn's image into hcn_q (hc_img).
    void hc_rest(const Mat& di, const Mat& up, int T, float* out, void* hq = nullptr, bool img = false) {
        const int N = (int) m->g.n_embd, LR = m->hc_lr;
        if (img) apply(di, hcn_q, hdi, T);
        else mm(di, hcn, hdi, T);
        q4x::k_hc_lo<<<T, 256, 0, st>>>(hdi, di.n_out, LR, hlo, di.n_out > LR ? hinj : nullptr,
                                       img ? (q36k::QB*) hlo_q : nullptr);
        if (img) apply(up, hlo_q, hgate, T);
        else mm(up, hlo, hgate, T);
        if (hq) {
            q4x::k_hc_mix_q<<<dim3((N + 255) / 256, T), 256, 0, st>>>(hcn, hgate, out, (q36k::QB*) hq, N);
            il_stale(hq);
        } else {
            q4x::k_hc_mix<<<dim3((N + 255) / 256, T), 256, 0, st>>>(hcn, hgate, out, N);
        }
    }
    /// The PLE module on the residual x (before its layer's mixer): the n-gram rows of the step's tokens, key / value,
    /// the gate, the dilated conv; x += gated + silu(conv).  The session's token history and conv history move on.
    void ple_apply(const Layer& L, int T, bool verify = false) {
        const int N = (int) m->g.n_embd, HW = q4x::kHc * N;
        if (rows_mode) {   // batch rows: each group on its session's histories (a verify window leaves them to commit_rows)
            q4x::k_ple_gather<<<dim3(T, m->ple_hash.n_heads), 32, 0, st>>>(tok, nullptr, m->ple_tab, m->ple_hash, pemb, d_rj,
                                                                            d_pletok_tab, d_rslot);
            if (!verify) q4x::k_ple_hist_rows<<<rows_G, 32, 0, st>>>(tok, d_pletok_tab, d_gslot, d_grow0, d_gcnt);
            f32big(L.ple_key, pemb, pkey, N, HW, T);
            f32big(L.ple_value, pemb, pval, N, N, T);
            q4x::k_ple_gate<<<dim3(T, q4x::kHc), 256, 0, st>>>(pkey, pval, x, L.ple_nk, L.ple_nq, L.ple_nc, pgat, pnrm, N,
                                                                m->eps);
            q4x::k_ple_conv_rows<<<dim3((HW + 255) / 256, rows_G), 256, 0, st>>>(x, pgat, pnrm, L.ple_conv, d_plehist_tab, HW,
                                                                               d_gslot, d_grow0, d_gcnt, verify);
            return;
        }
        if (verify && ple_hist_bak) {   // a verify window: the state before it, for commit()
            CK(cudaMemcpyAsync(ple_hist_bak, ple_hist, (size_t) q4x::kPleHist * HW * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(ple_tok_bak, ple_tok, 2 * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
        }
        q4x::k_ple_gather<<<dim3(T, m->ple_hash.n_heads), 32, 0, st>>>(tok, ple_tok, m->ple_tab, m->ple_hash, pemb);
        q4x::k_ple_hist<<<1, 32, 0, st>>>(tok, T, ple_tok);
        f32big(L.ple_key, pemb, pkey, N, HW, T);
        f32big(L.ple_value, pemb, pval, N, N, T);
        q4x::k_ple_gate<<<dim3(T, q4x::kHc), 256, 0, st>>>(pkey, pval, x, L.ple_nk, L.ple_nq, L.ple_nc, pgat, pnrm, N,
                                                            m->eps);
        q4x::k_ple_conv<<<(HW + 255) / 256, 256, 0, st>>>(x, pgat, pnrm, L.ple_conv, ple_hist, HW, T);
    }

    void layer(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify,
               const float* wn, float* hout) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads;
        const int C = (int) g.ssm_conv_channels;
        const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
        if (m->q4x) {   // the mixer's input from the hyper-connection residual (after the PLE module on its layer)
            if (L.ple) ple_apply(L, T, verify);
            // LAMINA_Q4X_FUSE_MIXQ: the mix writes h's q8_1 image too (the projections' input: prep_in skips it)
            void* hq = fuse_mixq && T <= kGemmT && N % 256 == 0 ? xq : nullptr;
            const bool img = hc_img(T);
            if (!hcn_ready)
                q4x::k_hc_norm<<<dim3(T, q4x::kHc), 512, 0, st>>>(x, L.hc_attn_norm, hcn, N, m->eps,
                                                                 img ? (q36k::QB*) hcn_q : nullptr);
            hc_rest(L.hc_attn_di, L.hc_attn_up, T, h, hq, img);   // (hcn_ready: the layer before normed x into hcn)
            hcn_ready = false;
            xq_ready = hq != nullptr;
            if (li <= 1 && T > 1) {
                const std::string p = "l" + std::to_string(li) + ".";
                q4x_dump_l0((p + "x_in").c_str(), x, (size_t) T * m->res_width());
                q4x_dump_l0((p + "hc_norm").c_str(), hcn, (size_t) T * m->res_width());
                q4x_dump_l0((p + "hc_di").c_str(), hdi, (size_t) T * (m->hc_lr + q4x::kHc));
                q4x_dump_l0((p + "hc_gate").c_str(), hgate, (size_t) T * m->res_width());
                q4x_dump_l0((p + "mix_attn").c_str(), h, (size_t) T * N);
            }
        }
        if (!L.attn) {
            float* qkv_b = verify ? v_qkv[li] : qkv;
            float* hc_b = verify ? v_hc[li] : hc;
            float* al_b = verify ? v_alpha[li] : alpha;
            float* be_b = verify ? v_beta[li] : beta;
            prep_in(T);
            apply(L.qkv, xq, qkv_b, T);
            apply(L.zg, xq, z, T);
            if (T <= kGemmT) {
                k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(L.alpha, L.beta, h, L.dt, L.ssm_a, al_b, be_b, N,
                                                                      HV);
            } else {
                f32mm(L.alpha, h, al_b, N, HV, T);
                f32mm(L.beta, h, be_b, N, HV, T);
                k_gdn_gb<<<grid1((int64_t) HV * T), kThreads, 0, st>>>(al_b, L.dt, L.ssm_a, be_b, HV, T);
            }
            if (rows_mode) {   // batch rows: a slot's rows (one, or a verify window's two) in sequence on its own state
                k_conv_seq<<<dim3(C / 128, rows_G), 128, 0, st>>>(nullptr, qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, 1,
                                                                  !verify, d_conv_tab + li * n_sess, d_gslot, d_grow0, d_gcnt);
                k_gdn_seq<<<dim3(HV, rows_G), dim3(128, 4), 0, st>>>(nullptr, hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps,
                                                                     gdn_y, HK, HV, 1, !verify, d_S_tab + li * n_sess,
                                                                     d_gslot, d_grow0, d_gcnt);
            } else {
                // one token, a window or a chunk: the same kernels (every token in one launch each), so a decode step and a
                // verify window compute bitwise the same rows and the MTP's greedy text is the plain greedy text.  (Lamina's
                // fused single-token kernels are not used here: fused_gdn_conv_l2's 4-tap sum contracts into FMAs
                // differently from k_conv_seq's, a 1-ulp difference in h that the Q8_1 activation rounding can turn into a
                // flipped near-tie later; with them the KL is the same, 1.05x / 0.81x the floor, but MTP would not be exact.)
                // a prompt chunk: tiles of kConvTile tokens side by side (tile mode); else one block per head walks the tokens
                const int tiles = (fast_k && T > kGemmT && !verify) ? (T + kConvTile - 1) / kConvTile : 1;
                k_conv_seq<<<dim3(C / 128, tiles), 128, 0, st>>>(conv[li], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T, !verify);
                if (T > kGemmT && !verify) {   // a prompt chunk: the column-split delta rule, then the norm
                    k_gdn_seq_cols<<<dim3(HV, kGdnColGroups), dim3(128 / kGdnColGroups, 16), 0, st>>>(S[li], hc_b, C, al_b,
                                                                                                      be_b, gdn_y, HK, HV, T);
                    k_gdn_norm<<<dim3(HV, T), 128, 0, st>>>(gdn_y, z, L.ssm_norm, m->eps, gdn_y, HV);
                } else {   // decode, verify windows and commits: one kernel, so a window's rows are a decode step's rows
                    k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[li], hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps, gdn_y, HK, HV,
                                                           T, !verify);
                }
            }
            mm(L.ssm_out, gdn_y, y, T);
        } else {
            prep_in(T);
            apply(L.wq, xq, qg, T);
            apply(L.wk, xq, kx, T);
            apply(L.wv, xq, vx, T);
            // the K / V pools (kc / vc), each session's cells through its page table: the current session's (a constant
            // address per session: its graphs keep it), or by row (batch rows)
            RowSel rs;
            rs.pg = pg_cur();
            if (rows_mode) {
                rs.cell = d_rcell;
                rs.slot = d_rslot;
                rs.delta = d_rdelta;
                rs.pgs = d_pgtab;
            }
            k_attn_prep<<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate, kc[li], vc[li], H, HKV,
                                                              HD, m->n_rot, dpos, pool_cells, m->rope_base, m->eps, d_delta,
                                                              mtab_now, rs, m->kv_q8);
            if (m->qsa && !ikr.empty() && ikr[li] != nullptr) qsa_select(L, li, T, dpos, rs);
            if (T > kGemmT) {
                // a prompt chunk: flash attention on the tensor cores (q36_attn.cuh), the output gated
                const int G = H / HKV, tt = q36a::kRows / G;
                kFaPrompt[m->kv_q8][G - 1]<<<dim3((T + tt - 1) / tt, HKV), 256, fa_smem(), st>>>(
                    q, kc[li], vc[li], gate, att, T, H, pool_cells, (int) p0, 1.0f / sqrtf((float) HD), rs.pg, rs.sel,
                    rs.sel_words, fa_skip && rs.sel != nullptr);
            } else {
                // flash-decoding over 256-cell chunks (k_attn_dec); the chunk grid covers every cell a row can see
                // (graph mode: the whole context, past-the-end chunks return at once)
                const int rows_per = att_rows / H;
                int cap = n_chunk;   // with a selection, only the pages some row selects (k_sel_pages)
                if (plist != nullptr && rs.sel != nullptr && T <= kGemmT) {
                    cap = (int) std::min<int64_t>(n_chunk, (int64_t) (rows_mode ? 1 : T) * (m->idx_ntop + 1));
                    q4x::k_sel_pages<<<rows_mode ? T : 1, 1024, 0, st>>>(rs.sel, rs.sel_words, dpos, T,
                                                                         rows_mode ? d_rcell : nullptr, n_chunk, cap, plist,
                                                                         pcount, n_chunk);
                    rs.plist = plist;
                    rs.pcount = pcount;
                    rs.plist_stride = n_chunk;
                }
                for (int t0 = 0; t0 < T; t0 += rows_per) {
                    const int nt = std::min(rows_per, T - t0);
                    const int nc = std::min(cap, graph_mode ? n_chunk
                                                            : (int) std::min<int64_t>(n_chunk, (p0 + t0 + nt + kChunkCells - 1) / kChunkCells));
                    const int nr = rows_mode ? 1 : nt, G = H / HKV;
                    kAttnDec[m->kv_q8][nr - 1]<<<dim3(nc, HKV, rows_mode ? nt : 1), 32 * G, attn_dec_smem(G, nr), st>>>(
                        q, kc[li], vc[li], dpos, t0, H, pool_cells, 1.0f / sqrtf((float) HD), n_chunk, pacc, pm, pl, rs);
                    k_attn_merge<<<nt * H, HD, 0, st>>>(pacc, pm, pl, gate, dpos, t0, H, n_chunk, att, rs);
                }
            }
            mm(L.wo, att, y, T);
        }
        if (m->q4x) {   // the mixer's output into the streams, then the MoE's input from them
            if (li <= 1 && T > 1) {
                const std::string p = "l" + std::to_string(li) + ".";
                q4x_dump_l0((p + "attn_out").c_str(), y, (size_t) T * N);
                q4x_dump_l0((p + "inj_attn").c_str(), hinj, (size_t) T * q4x::kHc);
                if (!L.attn) q4x_dump_l0((p + "z").c_str(), z, (size_t) T * g.ssm_value_dim);
                if (!L.attn) q4x_dump_l0((p + "qkv").c_str(), qkv, (size_t) T * C);
                if (!L.attn) q4x_dump_l0((p + "gdn_y").c_str(), gdn_y, (size_t) T * g.ssm_value_dim);
                if (!L.attn) q4x_dump_l0((p + "alpha").c_str(), alpha, (size_t) T * HV);
                if (!L.attn) q4x_dump_l0((p + "beta").c_str(), beta, (size_t) T * HV);
            }
            const bool fimg = hc_img(T);
            if (fuse_hc)
                q4x::k_hc_comb_norm<<<dim3(T, q4x::kHc), 512, 0, st>>>(x, y, hinj, L.hc_ffn_norm, hcn, N, m->eps,
                                                                      fimg ? (q36k::QB*) hcn_q : nullptr);
            else q4x::k_hc_combine<<<dim3((N + 255) / 256, T), 256, 0, st>>>(x, y, hinj, N);
            if (li <= 1 && T > 1) q4x_dump_l0(("l" + std::to_string(li) + ".comb_attn").c_str(), x, (size_t) T * m->res_width());
            void* hq = fuse_mixq && T <= kGemmT && N % 256 == 0 ? xq : nullptr;
            if (!fuse_hc)
                q4x::k_hc_norm<<<dim3(T, q4x::kHc), 512, 0, st>>>(x, L.hc_ffn_norm, hcn, N, m->eps,
                                                                 fimg ? (q36k::QB*) hcn_q : nullptr);
            hc_rest(L.hc_ffn_di, L.hc_ffn_up, T, h, hq, fimg);
            if (li <= 1 && T > 1) q4x_dump_l0(("l" + std::to_string(li) + ".mix_ffn").c_str(), h, (size_t) T * N);
            xq_post = false;
            if (T <= kGemmT) {   // the experts' and the shared expert's q8_1 input (add_rms_post's fast path makes it)
                if (!hq) quant(h, N, T, xq);
                xq_post = true;
            }
        } else {
            add_rms_post(L, T);
        }
        if (!m->moe) {
            dense_ffn(L, T, wn, hout);
            return;
        }
        // routed experts (one token: the router and the shared expert's gate in one product, the gate its last row)
        const bool one = T == 1;
        // a decode batch of up to 8 rows takes the router and the shared expert's gate in one product too (rows of 257) when the fused
        // router follows; the prompt chunks and the checks keep the separate products
        const bool ext = one || (fast_k && std::getenv("LAMINA_Q36_NO_EXT") == nullptr && !verify_k && T <= kGemmT && g.n_expert == 256 && Kp == 8);
        if (ext) f32mm(L.router_ext, h, logits_r, N, (int) g.n_expert + 1, T);
        else f32mm(L.router, h, logits_r, N, (int) g.n_expert, T);
        // the hybrid rows path: every batch of a hybrid layer but a prompt chunk past hybrid_t that MMQ streams (main
        // layers: when only the MTP block is hybrid it has no staging buffers); the all-resident path below would read
        // its slot-indexed blobs by expert id (--hybrid-rows under 8)
        const bool hy_rows = lhy(li) && !(main_hybrid && T > hybrid_t && T > kGemmT && use_mmq);
        if (hy_rows) loan_home();   // the slots are read from here on
        const bool mmq_rows = !hy_rows && T > kGemmT && use_mmq;
        if (!(!mmq_rows && route_group(L, hy_rows ? hy[li].slot_of_d : nullptr, T, ext ? (int) g.n_expert + 1 : (int) g.n_expert)))
            K::native_router_topk(logits_r, ids, ewts, (int) g.n_expert, Kp, T, st);
        const int64_t n_ent = (int64_t) T * Kp;
        const int32_t* prow = nullptr;
        if (hy_rows) {
            moe_hybrid_gpu(L, li, T);
        } else if (T > kGemmT && use_mmq) {
            // a prompt chunk: the experts on llama.cpp's MMQ (int8, the weights read once per expert): the entries
            // sorted by expert on the device, gate+up as one [2 FF] product per expert, SwiGLU, down into rows the
            // combine reads through entry -> sorted row
            const int ne = (int) g.n_expert;
            CK(cudaMemsetAsync(rcnt, 0, (size_t) ne * 4, st));
            k_route_count<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, rcnt);
            k_route_scan<<<1, 32, 0, st>>>(rcnt, ne, rbounds, rcur, rmax);
            k_route_scatter<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, Kp, rcur, ent_dst, ent_tok, rinv);
            CK(cudaMemcpyAsync(hpin + 10, rmax, 4, cudaMemcpyDeviceToHost, st));
            if (lhy(li)) CK(cudaMemcpyAsync(h_cnt + li * g.n_expert, rcnt, (size_t) ne * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (lhy(li))
                for (int e = 0; e < ne; ++e) add_count(hy[li], e, (double) h_cnt[li * g.n_expert + e]);
            const int64_t maxr = hpin[10];
            const uint8_t* wbase = lhy(li) ? stream_take((int) li) : L.blobs;
            MMQ::quantize(h, ent_tok, mq_x, L.L.gu_type, N, N, n_ent, st);
            MMQ::Product gu;
            gu.w = wbase; gu.type = L.L.gu_type; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = L.stride;
            gu.n = ne; gu.xq = mq_x; gu.bounds = rbounds; gu.ids = ident; gu.ids_rows = ident_rows;
            gu.total_rows = n_ent; gu.max_rows = maxr;
            gu.dst = mq_gu; gu.ld_dst = 2 * FF;
            mctx->run(gu, st);
            MMQ::swiglu(mq_gu, mq_h, n_ent, FF, false, st);
            MMQ::quantize(mq_h, nullptr, mq_hq, L.L.d_type, FF, FF, n_ent, st);
            MMQ::Product dn;
            dn.w = wbase + L.L.down_off; dn.type = L.L.d_type; dn.w_rows = N; dn.w_cols = FF;
            dn.expert_bytes = L.stride; dn.n = ne; dn.xq = mq_hq; dn.bounds = rbounds; dn.ids = ident;
            dn.ids_rows = ident_rows; dn.total_rows = n_ent; dn.max_rows = maxr; dn.dst = eparts; dn.ld_dst = N;
            mctx->run(dn, st);
            if (lhy(li) && !stream_hold) stream_done();   // (a prompt group: after the layer's last chunk)
            prow = rinv;
        } else {
            group_entries(L, nullptr, T);
            if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
            K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                     std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, (int64_t) (N / 32) * 36, escr,
                                     eparts, st);
        }
        // the shared expert, scaled by sigmoid(w . h)
        if (T > kGemmT) prep(h, N, T, xq);
        if (T <= kGemmT) {
            if (!shared_gu(L, T)) {
                apply(L.sh_gate, xq, sg, T);
                apply(L.sh_up, xq, su, T);
                K::native_swiglu_quantize_q8_1(sg, su, q8, FS, T, st);   // SwiGLU and its q8_1 image in one launch
                il_stale(q8);
            }
            mmq(L.sh_down, q8, sy, T);
        } else {
            apply(L.sh_gate, xq, sg, T);
            apply(L.sh_up, xq, su, T);
            k_swiglu<<<grid1((int64_t) T * FS), kThreads, 0, st>>>(sg, su, shh, (int64_t) T * FS);
            mm(L.sh_down, shh, sy, T);
        }
        if (!ext) f32mm(L.sh_gate_inp, h, sgate, N, 1, T);
        if (hy_rows) moe_hybrid_cpu(li, T);   // the CPU pool's experts (while the GPU runs the rest), merged
        if (m->q4x) {   // the MoE's output (combine + gated shared expert) into zeroed y, then into the streams
            CK(cudaMemsetAsync(y, 0, (size_t) T * N * 4, st));
            float* xs = x;
            x = y;
            moe_end(T, prow, sy, ext ? logits_r + g.n_expert : sgate, nullptr, nullptr, ext ? (int) g.n_expert + 1 : 1);
            x = xs;
            if (li <= 1 && T > 1) q4x_dump_l0(("l" + std::to_string(li) + ".ffn_out").c_str(), y, (size_t) T * N);
            // the next layer of this stage (no PLE module on it): its mixer's norm in the same launch (not in a prompt
            // group: the group's next chunk runs this layer before that one, so its own k_hc_norm makes it: the same bits)
            const Layer* nx = fuse_hc && !group_on && li + 1 < l1 && li + 1 < m->layers.size() && !m->layers[li + 1].ple
                                  ? &m->layers[li + 1] : nullptr;
            if (nx) {
                q4x::k_hc_comb_norm<<<dim3(T, q4x::kHc), 512, 0, st>>>(x, y, hinj, nx->hc_attn_norm, hcn, N, m->eps,
                                                                      hc_img(T) ? (q36k::QB*) hcn_q : nullptr);
                hcn_ready = true;
            } else {
                q4x::k_hc_combine<<<dim3((N + 255) / 256, T), 256, 0, st>>>(x, y, hinj, N);
            }
            if (li <= 1 && T > 1) q4x_dump_l0(("l" + std::to_string(li) + ".comb_ffn").c_str(), x, (size_t) T * m->res_width());
            xq_ready = false;
            return;
        }
        // the combine, the shared expert's gate, the residual add and the next norm in one launch
        moe_end(T, prow, sy, ext ? logits_r + g.n_expert : sgate, wn, hout, ext ? (int) g.n_expert + 1 : 1);
    }

    /// A qwen35 layer's dense FFN over h: x += down(silu(gate . h) * (up . h)), then h = rms(x) * wn (none: a stage's
    /// last layer hands x over).
    void dense_ffn(const Layer& L, int T, const float* wn, float* hout) {
        const int N = (int) m->g.n_embd, FF = (int) m->g.n_ff;
        if (T <= kGemmT) {
            if (!xq_post) quant(h, N, T, xq);
            apply(L.ffn_gate, xq, sg, T);
            apply(L.ffn_up, xq, su, T);
            K::native_swiglu_quantize_q8_1(sg, su, q8, FF, T, st);   // SwiGLU and its q8_1 image in one launch
            il_stale(q8);
            mmq(L.ffn_down, q8, sy, T);
        } else {
            prep(h, N, T, xq);
            apply(L.ffn_gate, xq, sg, T);
            apply(L.ffn_up, xq, su, T);
            k_swiglu<<<grid1((int64_t) T * FF), kThreads, 0, st>>>(sg, su, shh, (int64_t) T * FF);
            mm(L.ffn_down, shh, sy, T);
        }
        xq_ready = false;
        k_add_rms<<<T, kThreads, 0, st>>>(x, sy, wn, hout, N, m->eps);
    }

    /// The main model over T rows (device `tok`, positions p0 .. p0 + T - 1, also at *pos0): hmain gets every row's
    /// final normed hidden; `heads` rows from the end get logits (rows [T - heads, T): logits row r - (T - heads)) and
    /// their greedy picks (`pick`).  `verify`: a verify window (the GDN state left for commit()).
    void forward(int T, int64_t p0, int heads, bool graph_mode, bool verify) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && T > hybrid_t && use_mmq) {
            std::vector<int> seq;
            for (size_t l = l0; l < l1; ++l)
                if (lhy(l)) seq.push_back((int) l);
            stream_begin(seq);
        }
        if (l0 == 0) {
            if (m->q4x) {   // the wide residual starts as kHc copies of the embedding
                K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, m->embd_rows, tok, T, N, y, st);
                q4x::k_hc_init<<<T, kThreads, 0, st>>>(x, y, N);
            } else {
                K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, m->embd_rows, tok, T, N, x, st);
                if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(x, d_img, d_map, N);   // a picture's cells take its rows
            }
        }
        // the stage's first layer's norm (later layers: from k_moe_out; a later stage: over the residual handed in), its
        // q8_1 image made by the layer (Qwen4: each layer mixes its own input from the streams)
        if (!m->q4x) k_rms<<<T, kThreads, 0, st>>>(x, m->layers[l0].attn_norm, h, N, m->eps);
        xq_ready = false;
        for (size_t l = l0; l < l1; ++l) {
            const bool last = l + 1 == m->layers.size();
            // the next layer's norm fused into this one's end; a stage's last layer hands x over (no norm: the next GPU's)
            const float* wn = last ? m->out_norm : l + 1 < l1 ? m->layers[l + 1].attn_norm : nullptr;
            layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, wn, last ? hmain : h);
            if (m->q4x && !graph_mode && T > 1) q4x_dump_layer(T);
        }
        if (m->q4x && l1 == m->layers.size()) {
            // hmain: every row's hyper-connection residual (the MTP seeds, hlast); the head's mixer is the output norm
            CK(cudaMemcpyAsync(hmain, x, (size_t) T * m->res_width() * 4, cudaMemcpyDeviceToDevice, st));
            if (heads > 0) {
                hc_pre(x + (size_t) (T - heads) * m->res_width(), m->hc_head_norm, m->hc_head_down, m->hc_head_up, heads,
                       hhead + (size_t) (T - heads) * N);
                head_rows(hhead + (size_t) (T - heads) * N, heads, logits, pick);
            }
        } else if (heads > 0 && l1 == m->layers.size()) {
            head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
        }
    }
    /// The main model over every stage (one stage: its forward): each stage's layers - in the stage's graph that `gx`
    /// picks when `graph` - then the residual x copied to the next stage's GPU.
    template <class Gx> void pass(Gx gx, bool graph, int T, int64_t p0, int heads, bool verify) {
        for (Engine* e = this; e != nullptr; e = e->nxt) {
            e->on();
            auto body = [&] { e->forward(T, p0, heads, graph && e->use_graph, verify); };
            if (graph) e->graph_run(gx(*e), body);
            else body();
            if (e->nxt != nullptr) {
                CK(cudaEventRecord(e->ev_hand, e->st));
                e->nxt->on();
                CK(cudaStreamWaitEvent(e->nxt->st, e->ev_hand, 0));
                CK(cudaMemcpyPeerAsync(e->nxt->x, e->nxt->dev, e->x, e->dev, (size_t) T * m->res_width() * 4, e->nxt->st));
            }
        }
        on();
    }
    /// A prompt chunk over every stage, nothing waited for on the host: each stage's layers, then the residual into the
    /// next stage's input `slot` (chunks alternate the two), which that stage copies into x before its layers - so a stage
    /// runs the next chunk while the one after it runs this one.
    void pass_chunk(int T, int64_t p0, int heads, int slot) {
        const size_t bytes = (size_t) T * m->res_width() * 4;
        for (Engine *e = this, *prev = nullptr; e != nullptr; prev = e, e = e->nxt) {
            e->on();
            if (prev != nullptr) {
                CK(cudaStreamWaitEvent(e->st, prev->ev_out[slot], 0));
                CK(cudaMemcpyAsync(e->x, e->x_in[slot], bytes, cudaMemcpyDeviceToDevice, e->st));
                CK(cudaEventRecord(e->ev_free[slot], e->st));
            }
            e->forward(T, p0, heads, false, false);
            if (Engine* n = e->nxt) {   // the input the next stage copied two chunks ago is free again
                CK(cudaStreamWaitEvent(e->st, n->ev_free[slot], 0));
                CK(cudaMemcpyPeerAsync(n->x_in[slot], n->dev, e->x, e->dev, bytes, e->st));
                CK(cudaEventRecord(e->ev_out[slot], e->st));
            }
        }
        on();
    }
    /// logits [n][V] = W_out hn rows, and each row's greedy pick.
    void head_rows(const float* hn, int n, float* lg, int32_t* pk) {
        const auto& g = m->g;
        mm(m->head, hn, lg, n);
        k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(lg, (int) g.n_vocab, pk, amv, ami, false);
        k_argmax<<<dim3(1, n), kThreads, 0, st>>>(lg, kArgBlocks, pk, amv, ami, true);
    }

    /// The draft head: the MTP block's pick over the first `draft_n` rows of the output matrix only (the lowest token ids are
    /// the most frequent ones).  A draft only proposes: the verify window decides, so a token outside the subset is a
    /// rejected draft and nothing else - the answer is the plain greedy answer whatever draft_n is.  0 = the whole vocabulary.
    int draft_n = 0;
    // --spec-min-p: a draft whose probability under the draft head (p_draft, from head_draft) is below this ends the
    // step's drafts before it (0: every step makes --mtp drafts)
    float draft_min_p = 0.f;
    float* p_draft = nullptr;
    void head_draft(const float* hn) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        const Mat& hd = m->head;
        if (draft_n <= 0 || draft_n >= g.n_vocab) {
            head_rows(hn, 1, logits_m, pick_m);
            if (draft_min_p > 0.f) k_pmax<<<1, 1024, 0, st>>>(logits_m, (int) g.n_vocab, p_draft);
            return;
        }
        quant(hn, N, 1, q8);
        if (fast_k && draft_n % 8 == 0 && hd.type == 8 && hd.n_in == N && N / 32 == 64) {
            q36k::launch_q8_rows<1, 2, false>(hd.d, nullptr, q8, logits_m, 64, draft_n, st);
        } else {   // the head's first draft_n rows: the matrix is row-major, so they are its first bytes
            Mat sub = hd;
            sub.n_out = draft_n;
            mmq(sub, q8, logits_m, 1);
        }
        k_argmax<<<dim3(kArgBlocks, 1), kThreads, 0, st>>>(logits_m, draft_n, pick_m, amv, ami, false);
        k_argmax<<<dim3(1, 1), kThreads, 0, st>>>(logits_m, kArgBlocks, pick_m, amv, ami, true);
        if (draft_min_p > 0.f) k_pmax<<<1, 1024, 0, st>>>(logits_m, draft_n, p_draft);
    }

    /// The MTP block over T rows: row t reads token tok_m[t] at position p0 + t (also at *pos0_m) and the seed hidden
    /// seeds[t] (the main model's normed hidden of the position before, or the block's own for a chained draft);
    /// hmtp gets each row's normed output.  `draft`: logits of the last row and its pick (`pick_m`).
    void forward_mtp(int T, int64_t p0, const float* seeds, bool draft, bool graph_mode) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && lhy(m->layers.size()) && T > hybrid_t && use_mmq && !mtp_in_seq)
            stream_begin({(int) m->layers.size()});
        if (m->q4x) {   // graph_mtp: per stream eh_proj([enorm(e) | hnorm(h_s)]), the block, its hyper-connection head
            const size_t RW = (size_t) m->res_width();
            K::iq_embed_rows(m->embd_type, m->embd_mtp, m->embd_row, m->embd_rows, tok_m, T, N, y, st);
            q4x::k_mtp_in<<<dim3(T, q4x::kHc), 256, 0, st>>>(y, seeds, m->mtp_enorm, m->mtp_hnorm, mtp_cat, N, m->eps);
            mm(m->eh_proj, mtp_cat, x, T * q4x::kHc);
            layer(m->mtp, m->layers.size(), T, p0, pos0_m, graph_mode, false, nullptr, nullptr);
            CK(cudaMemcpyAsync(hmtp, x, (size_t) T * RW * 4, cudaMemcpyDeviceToDevice, st));   // the next draft's seeds
            if (draft) {
                hc_pre(x + (size_t) (T - 1) * RW, m->mtp_hc_head_norm, m->mtp_hc_head_down, m->mtp_hc_head_up, 1, hhead_m);
                head_draft(hhead_m);
            }
            return;
        }
        K::iq_embed_rows(m->embd_type, m->embd_mtp, m->embd_row, m->embd_rows, tok_m, T, N, y, st);
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(y, d_img, d_map, N);
        k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);              // [e | ...]
        k_rms_ld<<<T, kThreads, 0, st>>>(seeds, N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);      // [... | h]
        mm(m->eh_proj, mtp_cat, x, T);
        k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
        layer(m->mtp, m->layers.size(), T, p0, pos0_m, graph_mode, false, m->mtp_shnorm, hmtp);
        if (draft) head_draft(hmtp + (size_t) (T - 1) * N);
    }

    /// After a verify window of T rows: the GDN state takes the first n_keep rows (conv history and recurrence run
    /// again over the rows' kept inputs).
    void commit(int n_keep) {
        for_each([&](Engine& e) { e.commit_own(n_keep); });
    }
    void commit_own(int n_keep) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        if (m->q4x && ple_hist && ple_hist_bak) {   // the PLE state from the snapshot and the kept rows
            const int HW = q4x::kHc * (int) g.n_embd;
            q4x::k_ple_commit<<<(HW + 255) / 256, 256, 0, st>>>(ple_hist, ple_hist_bak, pnrm, HW, n_keep);
            q4x::k_ple_tok_commit<<<1, 32, 0, st>>>(ple_tok, ple_tok_bak, tok, n_keep);
        }
        for (size_t l = l0; l < l1; ++l) {
            const Layer& L = m->layers[l];
            if (L.attn) continue;
            k_conv_seq<<<C / 128, 128, 0, st>>>(conv[l], v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, n_keep, true);
            k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[l], v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm, m->eps,
                                                   nullptr, HK, HV, n_keep, true);
        }
    }

    // ---- the hybrid mode
    const Layer& layer_at(int li) const { return li < (int) m->layers.size() ? m->layers[(size_t) li] : m->mtp; }

    /// A streamed forward over the state indices `seq`: the first two layers' experts start copying now.
    void stream_begin(const std::vector<int>& seq) {
        loan_take();   // the staging loan (off: nothing)
        stream_seq = seq;
        stream_pos = 0;
        for (int i = 0; i < 2 && i < (int) seq.size(); ++i) stream_kick(i);
    }
    void stream_kick(int i) {   // the i-th layer of the sequence into staging buffer i % 2, after its last reader
        const int b = i % 2;
        const Layer& L = layer_at(stream_seq[(size_t) i]);
        CK(cudaStreamWaitEvent(cst, ev_used[b], 0));
        // the experts with a VRAM slot come from it (device to device, at VRAM speed), only the others over PCIe; runs
        // of consecutive experts from the same source in one copy each.  LAMINA_Q36_STREAM_ALL=1: the whole layer from
        // host memory (the first version: PCIe-bound)
        static const bool all = std::getenv("LAMINA_Q36_STREAM_ALL") != nullptr;
        const int ne = (int) m->g.n_expert;
        const Hy& H = hy[(size_t) stream_seq[(size_t) i]];
        // fewer than half the experts resident (a 12 GB card): the one whole-layer copy is faster than many small ones
        // (RTX 3060, UD-Q4_K_XL at 37 of 256: pp2048 1970 whole vs 1540 in runs)
        if (all || 2 * L.n_slots < ne) {
            CK(cudaMemcpyAsync(stage[b], L.hblobs, L.stride * (size_t) ne, cudaMemcpyHostToDevice, cst));
        } else {
            // while the loan is out, a slot from loan_base on holds staging bytes: its expert comes from host memory
            auto in_vram = [&](int ex) {
                const int s = H.slot_of[(size_t) ex];
                return s >= 0 && !(loan_out && s >= loan_base);
            };
            for (int ea = 0; ea < ne;) {
                const bool held = in_vram(ea);
                int eb = ea + 1;
                if (held)   // consecutive slots holding consecutive experts
                    while (eb < ne && in_vram(eb) && H.slot_of[(size_t) eb] == H.slot_of[(size_t) eb - 1] + 1) ++eb;
                else
                    while (eb < ne && !in_vram(eb)) ++eb;
                const size_t n = (size_t) (eb - ea) * L.stride;
                if (held)
                    CK(cudaMemcpyAsync(stage[b] + (size_t) ea * L.stride, L.blobs + (size_t) H.slot_of[(size_t) ea] * L.stride,
                                       n, cudaMemcpyDeviceToDevice, cst));
                else
                    CK(cudaMemcpyAsync(stage[b] + (size_t) ea * L.stride, L.hblobs + (size_t) ea * L.stride, n,
                                       cudaMemcpyHostToDevice, cst));
                ea = eb;
            }
        }
        CK(cudaEventRecord(ev_copy[b], cst));
    }
    const uint8_t* stream_take(int li) {
        if (stream_pos >= (int) stream_seq.size() || stream_seq[(size_t) stream_pos] != li) {
            std::fprintf(stderr, "lamina: the expert stream is out of step (layer %d)\n", li);
            throw Fatal{1};
        }
        const int b = stream_pos % 2;
        CK(cudaStreamWaitEvent(st, ev_copy[b], 0));
        return stage[b];
    }
    void stream_done() {
        const int b = stream_pos % 2;
        CK(cudaEventRecord(ev_used[b], st));
        if (stream_pos + 2 < (int) stream_seq.size()) stream_kick(stream_pos + 2);
        ++stream_pos;
    }

    /// The GPU half of a hybrid MoE: the routing to the host, the resident experts' entries grouped and run.
    void moe_hybrid_gpu(const Layer& L, size_t li, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int64_t n_ent = (int64_t) T * Kp;
        CK(cudaMemcpyAsync(h_ids, ids, (size_t) n_ent * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaEventRecord(ev_route, st));
        group_entries(L, hy[li].slot_of_d, T);
        if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
        K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                 std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, (int64_t) (N / 32) * 36, escr, eparts,
                                 st);
    }
    /// The CPU half: the entries without a slot on the pool (ggml-cpu's arithmetic for the layer's formats), their
    /// rows uploaded and merged into the entries' rows.
    void moe_hybrid_cpu(size_t li, int T) {
#if defined(LAMINA_Q36_CPU_POOL)
        namespace C = lamina::kernels::cpu;
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        Hy& H = hy[li];
        const Layer& L = layer_at((int) li);
        while (cudaEventQuery(ev_route) == cudaErrorNotReady) {
        }
        const auto t0 = Clock::now();
        // the missed entries per expert (up to MAXT tokens per job)
        jobs.clear();
        std::vector<char> quantized((size_t) T, 0);
        int n_miss = 0;
        std::map<int, size_t> open;   // expert -> its job with room
        const bool defer = rows_deferred && li < m->layers.size();
        if (defer) {
            if (row_ids.size() < m->layers.size()) row_ids.resize(m->layers.size());
            row_ids[li].assign(h_ids, h_ids + n_ent);
        }
        for (int e = 0; e < n_ent; ++e) {
            const int ex = h_ids[e];
            if (!defer) add_count(H, ex, 1.0);
            h_miss[e] = H.slot_of[(size_t) ex] < 0;
            if (!h_miss[e]) continue;
            ++n_miss;
            const int t = e / Kp;
            if (!quantized[(size_t) t]) {
                C::native_quant_act(H.fmt, h_h + (size_t) t * N, acts + (size_t) t * C::kNativeActBytes);
                quantized[(size_t) t] = 1;
            }
            auto it = open.find(ex);
            if (it == open.end() || jobs[it->second].nt == C::MAXT) {
                C::ExpertJobMulti j;
                j.blob = L.hblobs + (size_t) ex * L.stride;
                jobs.push_back(j);
                it = open.insert_or_assign(ex, jobs.size() - 1).first;
            }
            C::ExpertJobMulti& j = jobs[it->second];
            j.nact[j.nt] = acts + (size_t) t * C::kNativeActBytes;
            j.out[j.nt] = cpu_out + (size_t) e * N;
            ++j.nt;
        }
        hy_cpu += n_miss;
        hy_gpu += n_ent - n_miss;
        H.st_cpu += n_miss;
        H.st_gpu += n_ent - n_miss;
        if (!in_prompt) {   // decode: steps, verify windows (drafts included), MTP drafts, batch windows
            H.st_dcpu += n_miss;
            H.st_dgpu += n_ent - n_miss;
        }
        if (n_miss == 0) return;
        // LAMINA_POOL_FUSED=1: one phase (gate/up parts, then down parts, no barrier or host quantization between them;
        // above kMaxSplitMulti experts it runs the two phases).  The same rows with the same kernel and the same h: the
        // same bytes either way, only the row ranges a claim covers and their order differ.
        if (pool_fused) pool->run_fused_native(H.fmt, jobs.data(), (int) jobs.size());
        else pool->run_split_multi_native(H.fmt, jobs.data(), (int) jobs.size());
        hy_cpu_ms += ms_since(t0);
        CK(cudaMemcpyAsync(ecpu, cpu_out, (size_t) n_ent * N * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_miss, h_miss, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
        k_merge_cpu<<<n_ent, kThreads, 0, st>>>(eparts, ecpu, d_miss, N);
#else
        (void) li;
        (void) T;
#endif
    }

    /// LAMINA_Q36_REBALANCE=ranked: per layer the candidates (not resident, count >= rb_min, highest first) paired
    /// with the residents (lowest first) while the gain is >= rb_gain; every layer's moves in one list sorted by gain
    /// (then layer, then expert), the first max_swaps applied; then every layer's counts decayed.  The order is a
    /// function of the counts alone (every tie broken by index), so a fresh process repeats it.
    void rebalance_ranked(int max_swaps) {
        const int64_t ne = m->g.n_expert;
        struct Mv {
            double gain;
            int li, ex, s;
        };
        std::vector<Mv> mv;
        std::vector<int> cand, vict;
        for (size_t li = 0; li < hy.size(); ++li) {
            Hy& H = hy[li];
            const int n_slots = layer_at((int) li).n_slots;
            if (n_slots <= 0 || n_slots >= ne) continue;
            auto sc = [&](int ex) { return H.score[(size_t) ex]; };
            cand.clear();
            vict.clear();
            for (int ex = 0; ex < ne; ++ex)
                if (H.slot_of[(size_t) ex] < 0 && sc(ex) >= rb_min) cand.push_back(ex);
            for (int s = 0; s < n_slots; ++s) vict.push_back(s);
            std::sort(cand.begin(), cand.end(), [&](int a, int b) { return sc(a) != sc(b) ? sc(a) > sc(b) : a < b; });
            std::sort(vict.begin(), vict.end(), [&](int a, int b) {
                const double x = sc(H.exp_in_slot[(size_t) a]), y = sc(H.exp_in_slot[(size_t) b]);
                return x != y ? x < y : a < b;
            });
            const size_t n = std::min(cand.size(), vict.size());
            for (size_t i = 0; i < n; ++i) {
                const double gain = sc(cand[i]) - sc(H.exp_in_slot[(size_t) vict[i]]);
                if (gain < rb_gain) break;
                mv.push_back({gain, (int) li, cand[i], vict[i]});
            }
        }
        std::sort(mv.begin(), mv.end(), [](const Mv& a, const Mv& b) {
            if (a.gain != b.gain) return a.gain > b.gain;
            if (a.li != b.li) return a.li < b.li;
            return a.ex < b.ex;
        });
        if ((int) mv.size() > max_swaps) mv.resize((size_t) max_swaps);
        std::vector<char> changed(hy.size(), 0);
        for (const Mv& v : mv) {
            Hy& H = hy[(size_t) v.li];
            const Layer& L = layer_at(v.li);
            H.slot_of[(size_t) H.exp_in_slot[(size_t) v.s]] = -1;
            H.slot_of[(size_t) v.ex] = v.s;
            H.exp_in_slot[(size_t) v.s] = v.ex;
            CK(cudaMemcpyAsync(L.blobs + (size_t) v.s * L.stride, L.hblobs + (size_t) v.ex * L.stride, L.L.bytes,
                               cudaMemcpyHostToDevice, st));
            ++hy_swaps;
            ++H.st_swaps;
            changed[(size_t) v.li] = 1;
        }
        for (size_t li = 0; li < hy.size(); ++li) {
            Hy& H = hy[li];
            if (changed[li])
                CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, st));
            if (H.score.empty()) continue;
            for (double& v : H.score) v *= rb_decay;
            ++H.st_decays;
        }
        CK(cudaStreamSynchronize(st));   // slot_of's host copies are pageable: the uploads are done before they change
    }

    /// The slots to the experts the routing used most (the counts halved each time): at most max_swaps replacements
    /// over all layers, between forwards (the copies are on the engine's stream).
    void rebalance(int max_swaps) {
        static const bool off = std::getenv("LAMINA_Q36_FIXED_SLOTS") != nullptr;   // the slots as placed (tests)
        if (!m->hybrid || off || warming) return;
        loan_home();   // the slots it may replace hold their experts again
        ++rb_calls;
        if (rb_mode == 1) {
            rebalance_ranked(max_swaps);
            return;
        }
        const int64_t ne = m->g.n_expert;
        int left = max_swaps;
        for (size_t li = 0; li < hy.size() && left > 0; ++li) {
            Hy& H = hy[li];
            const Layer& L = layer_at((int) li);
            const int n_slots = L.n_slots;
            if (n_slots <= 0 || n_slots >= ne) continue;
            std::vector<int> order((size_t) ne);
            for (int ex = 0; ex < ne; ++ex) order[(size_t) ex] = ex;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return H.score[(size_t) a] > H.score[(size_t) b]; });
            // residents outside the top n_slots, lowest score first: the slots to give away
            std::vector<int> victims;
            for (int s = 0; s < n_slots; ++s) victims.push_back(s);
            std::sort(victims.begin(), victims.end(), [&](int a, int b) {
                return H.score[(size_t) H.exp_in_slot[(size_t) a]] < H.score[(size_t) H.exp_in_slot[(size_t) b]];
            });
            size_t vi = 0;
            bool changed = false;
            for (int i = 0; i < n_slots && left > 0; ++i) {
                const int ex = order[(size_t) i];
                if (H.slot_of[(size_t) ex] >= 0) continue;
                while (vi < victims.size()) {
                    const int s = victims[vi];
                    const int ey = H.exp_in_slot[(size_t) s];
                    if (H.score[(size_t) ey] >= H.score[(size_t) ex]) { vi = victims.size(); break; }
                    // ey must not be in the top n_slots itself
                    ++vi;
                    H.slot_of[(size_t) ey] = -1;
                    H.slot_of[(size_t) ex] = s;
                    H.exp_in_slot[(size_t) s] = ex;
                    CK(cudaMemcpyAsync(L.blobs + (size_t) s * L.stride, L.hblobs + (size_t) ex * L.stride, L.L.bytes,
                                       cudaMemcpyHostToDevice, st));
                    --left;
                    ++hy_swaps;
                    ++H.st_swaps;
                    changed = true;
                    break;
                }
                if (vi >= victims.size()) break;
            }
            if (changed)
                CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, st));
            for (double& v : H.score) v *= 0.5;
            ++H.st_decays;
        }
        CK(cudaStreamSynchronize(st));   // slot_of's host copy is pageable: the upload is done before it changes
    }


    template <class F> void graph_run(cudaGraphExec_t& gx, F body) {
        if (!use_graph) { body(); return; }
        if (!gx) {
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            body();
            CK(cudaStreamEndCapture(st, &graph));
            CK(graph_new(&gx, graph));
            CK(cudaGraphDestroy(graph));
        }
        CK(cudaGraphLaunch(gx, st));
    }

    // ---- pictures (--vision).  A request with pictures hands the engine its rows (the encoder's, in prompt order), the
    // cell -> row map of its <|image_pad|> cells and the M-RoPE table of its prompt cells; the cells below the prompt
    // length take their rotary positions from the table, the text after it continues at cell + delta (what the pictures
    // did not use of their cells: llama.cpp's mtmd advances the text position by max(nx, ny) per picture).
    bool img_active = false;
    void set_images(const std::vector<float>& rows, const std::vector<int32_t>& cell_row, const std::vector<int32_t>& mrope,
                    int64_t n_prompt, int32_t delta) {
        for_each([&](Engine& e) { e.set_images_own(rows, cell_row, mrope, n_prompt, delta); });
    }
    void set_images_own(const std::vector<float>& rows, const std::vector<int32_t>& cell_row,
                        const std::vector<int32_t>& mrope, int64_t n_prompt, int32_t delta) {
        const size_t need = takes_rows() ? rows.size() : 0;
        if (need > img_cap) {
            CK(cudaDeviceSynchronize());
            if (d_img) CK(dfree(d_img));
            CK(dmalloc((void**) &d_img, need * 4));
            img_cap = need;
        }
        if (need > 0) CK(cudaMemcpy(d_img, rows.data(), need * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mtab, mrope.data(), mrope.size() * 4, cudaMemcpyHostToDevice));
        img_map = cell_row;
        img_prompt_cells = n_prompt;
        img_active = true;
        set_delta_own(delta);
    }
    void clear_images() {
        for_each([](Engine& e) { e.clear_images_own(); });
    }
    void clear_images_own() {
        img_map.clear();
        img_active = false;
        img_prompt_cells = 0;
        mtab_now = nullptr;
        map_on = false;
        set_delta_own(0);
    }
    /// every stage's pictures for a forward over [c0, c0 + T), and none after it
    void pictures(int64_t c0, int T) {
        for_each([&](Engine& e) { e.chunk_pictures(c0, T); });
    }
    void pictures_off() {
        for (Engine* e = this; e != nullptr; e = e->nxt) {
            e->mtab_now = nullptr;
            e->map_on = false;
        }
    }
    /// A forward over the cells [c0, c0 + T): the picture rows of its cells, and the table when it is a prompt's.
    void chunk_pictures(int64_t c0, int T) {
        mtab_now = nullptr;
        map_on = false;
        if (!img_active) return;
        if (c0 < img_prompt_cells) mtab_now = d_mtab;
        bool any = false;
        for (int j = 0; j < T; ++j) {
            const int64_t c = c0 + j;
            const int32_t v = c < (int64_t) img_map.size() ? img_map[(size_t) c] : -1;
            h_map[j] = v;
            any = any || v >= 0;
        }
        if (any && takes_rows()) {
            CK(cudaMemcpyAsync(d_map, h_map, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            map_on = true;
        }
    }

    /// The tokens at the current position: a prompt in chunks (eager), one token from the decode graph.  The last
    /// token's logits stay in `logits` (its greedy pick in `pick`), hlast its normed hidden.  With the MTP block the
    /// prompt also runs through it (its K / V for every position: row q reads h_{q-1} and token q).  on_chunk(done) runs
    /// after every chunk; false ends the read there (a cancelled request): the tokens processed are returned.
    template <class F> int64_t process(const int32_t* toks, int64_t n, F on_chunk_) {
        const int N = (int) m->res_width();   // (the hidden rows: Qwen4 keeps the residual's width)
        auto on_chunk = [&](int64_t done) -> bool {   // a callback returning void never cancels
            // the windows the server runs between a read's chunks count as decode, not as this prompt
            struct Off {
                bool& f;
                bool was;
                ~Off() { f = was; }
            } off{in_prompt, in_prompt};
            in_prompt = false;
            if constexpr (std::is_void_v<decltype(on_chunk_(done))>) {
                on_chunk_(done);
                return true;
            } else {
                return on_chunk_(done);
            }
        };
        Engine& L = *lst;   // the head, the MTP block and hlast are the last stage's
        auto g1 = [](Engine& e) -> cudaGraphExec_t& { return e.gs().g1; };
        need(cur, pos + n);   // the cells this writes, on pages of the pool (before any chunk: the stages overlap)
        if (n == 1) {
            sync_all();   // the pinned staging is free again
            hpin[0] = toks[0];
            CK(cudaMemcpyAsync(tok, hpin, 4, cudaMemcpyHostToDevice, st));
            put_pos(pos);
            pictures(pos, 1);
            rows_deferred = true;
            // a prompt cell of a picture request (its rotary position is in the table, its row a picture's) runs eagerly
            bool eager = false;
            for (Engine* e = this; e != nullptr; e = e->nxt) eager = eager || e->mtab_now || e->map_on;
            pass(g1, !eager, 1, pos, 1, false);
            pictures_off();
            rows_deferred = false;
            L.on();
            CK(cudaMemcpyAsync(L.hlast, L.hmain, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
            on();
            advance(1);
            after_rows(1);
            on_chunk(1);
            return 1;
        }
        static const bool serial = std::getenv("LAMINA_Q36_SERIAL_CHUNKS") != nullptr;   // A/B: the stages in turn
        if (split && n > tmax && !img_active && !serial) {
            // several chunks over a layer split, no picture: the stages overlap (pass_chunk); a chunk goes in once the
            // callback of the one before is done, so a cancel leaves every stage at the same chunk
            pictures_off();
            sync_all();
            int64_t i = 0;
            for (int slot = 0; i < n; slot ^= 1) {
                const int T = (int) std::min<int64_t>(tmax, n - i);
                CK(cudaMemcpyAsync(tok, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
                for_each([&](Engine& e) { k_set_i32<<<1, 1, 0, e.st>>>(e.pos0, (int32_t) pos); });
                pass_chunk(T, pos, i + T == n ? 1 : 0, slot);
                L.on();
                if (m->has_mtp && mtp_d > 0) {
                    CK(cudaMemcpyAsync(L.mtp_seed(), L.hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
                    CK(cudaMemcpyAsync(L.mtp_seed() + N, L.hmain, (size_t) (T - 1) * N * 4, cudaMemcpyDeviceToDevice, L.st));
                    CK(cudaMemcpyAsync(L.tok_m, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, L.st));
                    k_set_i32<<<1, 1, 0, L.st>>>(L.pos0_m, (int32_t) pos);
                    L.forward_mtp(T, pos, L.mtp_seed(), false, false);
                }
                CK(cudaMemcpyAsync(L.hlast, L.hmain + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
                on();
                advance(T);
                i += T;
                if (!on_chunk(i)) break;
            }
            sync_all();
            return i;
        }
        // with --prompt-group, groups of the chunks that stream (group_step); a short last chunk (<= hybrid_t
        // rows), and every chunk while other slots decode (group_yield: their windows go on between chunks), as before
        in_prompt = m->hybrid;   // the chunks' counts go to pscore until after_prompt
        const bool grouped = group_n > 1 && n > tmax && !img_active;
        int64_t n_groups_ = 0, n_alone = 0;
        std::string sizes;
        for (int64_t i = 0; i < n;) {
            const int gs = grouped && !group_yield ? group_size(n - i) : 0;
            if (gs > 1) {
                const int64_t done = group_step(toks, i, n, gs);
                ++n_groups_;
                sizes += (sizes.empty() ? "" : ",") + std::to_string(gs);
                i += done;
                if (!on_chunk(i)) {
                    group_said_prompt(n, i, n_groups_, n_alone, sizes);
                    after_prompt();
                    state_digest(i);
                    return i;
                }
                continue;
            }
            if (grouped) ++n_alone;
            const int T = (int) std::min<int64_t>(tmax, n - i);
            sync_all();
            CK(cudaMemcpyAsync(tok, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            put_pos(pos);
            pictures(pos, T);
            pass(g1, false, T, pos, i + T == n ? 1 : 0, false);
            L.on();
            if (m->has_mtp && mtp_d > 0) {
                // seeds: h_{q-1} for each row q: hlast, then this chunk's rows 0 .. T - 2 (in `y`, free here)
                CK(cudaMemcpyAsync(L.mtp_seed(), L.hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
                if (T > 1)
                    CK(cudaMemcpyAsync(L.mtp_seed() + N, L.hmain, (size_t) (T - 1) * N * 4, cudaMemcpyDeviceToDevice, L.st));
                CK(cudaMemcpyAsync(L.tok_m, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, L.st));
                CK(cudaMemcpyAsync(L.pos0_m, L.hpin + 1, 4, cudaMemcpyHostToDevice, L.st));
                L.forward_mtp(T, pos, L.mtp_seed(), false, false);
            }
            CK(cudaMemcpyAsync(L.hlast, L.hmain + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
            on();
            advance(T);
            sync_all();
            pictures_off();
            if (!on_chunk(i + T)) {
                if (grouped) group_said_prompt(n, i + T, n_groups_, n_alone, sizes);
                after_prompt();
                state_digest(i + T);
                return i + T;
            }
            i += T;
        }
        if (grouped) group_said_prompt(n, n, n_groups_, n_alone, sizes);
        after_prompt();
        state_digest(n);
        return n;
    }

    // ---- layer-major prompt groups
    /// The prompt groups' buffers, once place_experts knows the prompt path (before the slots take what is left): the
    /// residual rows of a group's chunks past the first, its tokens and positions.  False (said once) when it does not group.
    bool group_alloc() {
        group_n = 0;
        if (group_tokens <= 0) return false;
        group_said = true;
        const int G = group_tokens / tmax;
        const char* why = !m->q4x                              ? "Qwen4 only"
                          : split || nxt != nullptr || l0 != 0 ? "one GPU only (no layer split)"
                          : !main_hybrid || !use_mmq           ? "the hybrid prompt path on MMQ only"
                          : G < 2                              ? "a group is at least two prompt chunks (--chunk)"
                          : hybrid_t >= tmax || hybrid_t < kGemmT
                              ? "--hybrid-rows between 8 and the prompt chunk only"
                              : nullptr;
        if (why != nullptr) {
            std::fprintf(stderr, "lamina: --prompt-group %d ignored: %s\n", group_tokens, why);
            return false;
        }
        group_n = G;
        const size_t RW = (size_t) m->res_width(), bytes = (size_t) (G - 1) * tmax * RW * 4 + (size_t) (G * tmax + G) * 4;
        sup_x = dalloc((size_t) (G - 1) * tmax * RW);
        sup_tok = dalloc_t<int32_t>((size_t) G * tmax);
        sup_pos = dalloc_t<int32_t>((size_t) G);
        std::fprintf(stderr, "lamina: prompt groups: %d chunks of %d tokens (%d) a group, layer by layer, each layer's "
                     "experts streamed once a group (--prompt-group %d); %.0f MiB of VRAM\n", G, tmax, G * tmax,
                     group_tokens, (double) bytes / 1048576.0);
        return true;
    }
    /// The chunks of the next group for `rem` tokens left: the chunks that stream (tmax rows, and a last shorter one
    /// past hybrid_t) in balanced groups of at most group_n, the larger first (17 chunks at 4: 4, 4, 3, 3, 3); 0 or 1:
    /// none (the chunk path).
    int group_size(int64_t rem) const {
        const int64_t part = rem % tmax, n_str = rem / tmax + (part > hybrid_t ? 1 : 0);
        if (n_str < 2) return 0;
        const int64_t n_grp = (n_str + group_n - 1) / group_n;
        return (int) ((n_str + n_grp - 1) / n_grp);
    }
    /// One prompt group: `gs` chunks that all stream, from toks[i] (n: the prompt's length).  The embeddings of every
    /// chunk; then each layer over the chunks in order (its experts' stream taken once: stream_hold), each chunk's
    /// residual in its own rows (x, then sup_x), at its own positions (sup_pos); then hmain and the logits as the chunk
    /// path leaves them (the group's last chunk), and the MTP block over the chunks in order (its stream in the group's
    /// sequence, seeds from the group's rows).  Every step sees what it sees in the chunk path: the same T, p0 and input
    /// rows, the K / V, QSA keys, GDN and PLE state of the chunks before it at that layer; the cross-layer hc fusion is
    /// replaced by the layer's own norm (the same bits, LAMINA_Q4X_FUSE_HC=0's).  Returns the tokens it read.
    int64_t group_step(const int32_t* toks, int64_t i, int64_t n, int gs) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        const size_t RW = (size_t) m->res_width();
        const int64_t gn = std::min<int64_t>((int64_t) gs * tmax, n - i);
        std::vector<int> Ts((size_t) gs);
        for (int s = 0; s < gs; ++s) Ts[(size_t) s] = (int) std::min<int64_t>(tmax, gn - (int64_t) s * tmax);
        float* const x0 = x;
        int32_t* const tok0 = tok;
        auto rows = [&](int s) { return s == 0 ? x0 : sup_x + (size_t) (s - 1) * tmax * RW; };
        auto chunk_tok = [&](int s) { return sup_tok + (size_t) s * tmax; };
        const bool mtp = m->has_mtp && mtp_d > 0;
        sync_all();   // (the chunk path's start: everything before is done)
        CK(cudaMemcpyAsync(sup_tok, toks + i, (size_t) gn * 4, cudaMemcpyHostToDevice, st));
        k_set_seq<<<1, 32, 0, st>>>(sup_pos, (int32_t) pos, tmax, gs);
        std::vector<int> seq;   // every hybrid layer once, then the MTP block's: its copy overlaps the last layers
        for (size_t l = l0; l < l1; ++l)
            if (lhy(l)) seq.push_back((int) l);
        mtp_in_seq = mtp && lhy(m->layers.size());
        if (mtp_in_seq) seq.push_back((int) m->layers.size());
        stream_begin(seq);
        group_on = true;
        for (int s = 0; s < gs; ++s) {   // each chunk's wide residual starts as kHc copies of its embeddings
            K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, m->embd_rows, chunk_tok(s), Ts[(size_t) s], N, y, st);
            q4x::k_hc_init<<<Ts[(size_t) s], kThreads, 0, st>>>(rows(s), y, N);
        }
        xq_ready = false;
        hcn_ready = false;
        for (size_t l = l0; l < l1; ++l) {
            const bool last = l + 1 == m->layers.size();
            const float* wn = last ? m->out_norm : l + 1 < l1 ? m->layers[l + 1].attn_norm : nullptr;
            for (int s = 0; s < gs; ++s) {
                x = rows(s);
                tok = chunk_tok(s);   // (the PLE layer reads the chunk's tokens)
                stream_hold = s + 1 < gs;
                layer(m->layers[l], l, Ts[(size_t) s], pos + (int64_t) s * tmax, sup_pos + s, false, false, wn,
                      last ? hmain : h);
            }
        }
        stream_hold = false;
        group_on = false;
        x = x0;
        tok = tok0;
        // hmain: the last chunk's rows; the prompt's last row's logits (forward's head)
        const int Tl = Ts[(size_t) gs - 1];
        const float* xl = rows(gs - 1);
        CK(cudaMemcpyAsync(hmain, xl, (size_t) Tl * RW * 4, cudaMemcpyDeviceToDevice, st));
        if (i + gn == n) {
            hc_pre(xl + (size_t) (Tl - 1) * RW, m->hc_head_norm, m->hc_head_down, m->hc_head_up, 1,
                   hhead + (size_t) (Tl - 1) * N);
            head_rows(hhead + (size_t) (Tl - 1) * N, 1, logits, pick);
        }
        if (mtp) {   // the MTP block over each chunk (process's seeds: h_{q-1}, hlast then the chunk's rows 0 .. T - 2)
            for (int s = 0; s < gs; ++s) {
                const int T = Ts[(size_t) s];
                const float* xs = rows(s);
                const int64_t p = pos + (int64_t) s * tmax;
                CK(cudaMemcpyAsync(mseed, hlast, RW * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(mseed + RW, xs, (size_t) (T - 1) * RW * 4, cudaMemcpyDeviceToDevice, st));
                // hlast before the block writes x (the first chunk's rows)
                CK(cudaMemcpyAsync(hlast, xs + (size_t) (T - 1) * RW, RW * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(tok_m, chunk_tok(s), (size_t) T * 4, cudaMemcpyDeviceToDevice, st));
                k_set_i32<<<1, 1, 0, st>>>(pos0_m, (int32_t) p);
                stream_hold = mtp_in_seq && s + 1 < gs;
                forward_mtp(T, p, mseed, false, false);
            }
            stream_hold = false;
        } else {
            CK(cudaMemcpyAsync(hlast, xl + (size_t) (Tl - 1) * RW, RW * 4, cudaMemcpyDeviceToDevice, st));
        }
        mtp_in_seq = false;
        advance(gn);
        sync_all();
        return gn;
    }
    /// One line a grouped prompt (the tests check that it grouped): its groups' chunk counts and the chunks read alone.
    void group_said_prompt(int64_t n, int64_t done, int64_t groups, int64_t alone, const std::string& sizes) const {
        if (warming) return;
        std::fprintf(stderr, "lamina: prompt groups: %lld of %lld tokens in %lld group(s) of %s chunks, %lld chunk(s) "
                     "alone%s\n", (long long) done, (long long) n, (long long) groups, sizes.empty() ? "-" : sizes.c_str(),
                     (long long) alone, group_yield ? " (other slots decoding)" : "");
    }
    /// LAMINA_Q36_STATE_DIGEST=1 (tests): after a prompt read, 64-bit digests of the state it leaves on the GPU: the main
    /// layers' K / V and QSA key pools, their GDN state, the PLE state and hlast; the MTP block's K / V and QSA keys
    /// apart.  Two runs whose digests match left the same bytes (pools whole: a fresh process lays them out alike).
    void state_digest(int64_t n) {
        static const bool on = std::getenv("LAMINA_Q36_STATE_DIGEST") != nullptr;
        if (!on || warming || n <= 1 || split) return;
        sync_all();
        std::vector<uint64_t> buf;
        auto add = [&](uint64_t& h, const void* p, size_t bytes) {
            if (p == nullptr || bytes == 0) return;
            buf.assign((bytes + 7) / 8, 0);
            CK(cudaMemcpy(buf.data(), p, bytes, cudaMemcpyDeviceToHost));
            for (const uint64_t w : buf) h = (h ^ w) * 0x100000001b3ull;
        };
        const auto& g = m->g;
        const size_t P = (size_t) pool_cells, kvb = (size_t) g.n_head_kv * P * m->kv_row();
        const size_t pooled = (size_t) pool_pages * (size_t) (m->qsa ? kPage / m->idx_blk : 0);
        const size_t nl = m->layers.size();
        uint64_t kv = 0xcbf29ce484222325ull, rec = kv, mtp = kv;
        for (size_t li = 0; li < kc.size(); ++li) {
            uint64_t& h = li < nl ? kv : mtp;
            add(h, kc[li], kvb);
            add(h, vc[li], kvb);
            if (li < ikr.size()) add(h, ikr[li], P * q4x::kIdxDim * 2);
            if (li < ikp.size()) add(h, ikp[li], pooled * q4x::kIdxDim * 2);
        }
        for (size_t li = 0; li < conv.size(); ++li) {
            add(rec, conv[li], (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4);
            add(rec, S[li], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4);
        }
        if (ple_hist) add(rec, ple_hist, (size_t) q4x::kPleHist * q4x::kHc * g.n_embd * 4);
        if (ple_tok) add(rec, ple_tok, 2 * sizeof(int32_t));
        add(rec, hlast, (size_t) m->res_width() * 4);
        std::fprintf(stderr, "lamina: state digest after %lld tokens (pos %lld): K/V+QSA %016llx, GDN+PLE+hlast %016llx, MTP "
                     "K/V+QSA %016llx\n", (long long) n, (long long) pos, (unsigned long long) kv, (unsigned long long) rec,
                     (unsigned long long) mtp);
    }

    // ---- batch rows: one decode window for the next token of several sessions
    struct Row { int slot; int32_t tok; };
    long long win_count = 0;
    std::map<int, cudaGraphExec_t> row_graphs;   // by (rows, groups, kind): graphs of the batch windows
    /// A slot's rows of one window: `n` consecutive cells from the session's position (1: the next token; 2: also an MTP
    /// proposal the window verifies; with lookup drafts: up to kVerify, the next token and its lookup drafts).
    struct Group { int slot; int n; int32_t tok[kVerify]; };
    int32_t rows_pick[kVerify] = {};
    int rows_G_last = 0;   // groups of the window run last (commit_rows takes their keep counts)

    void run_graph_key(int key, const std::function<void()>& body) {
        if (!use_graph) { body(); return; }
        graph_run(row_graphs[key], body);
    }

    /// One window over the groups' rows.  `verify`: a verify window - the GDN state is read, not written (commit_rows writes
    /// it for the kept rows) and the sessions' positions stay.  The greedy picks end up in rows_pick (one per row), every
    /// row's logits in `logits`.  Without verify the sessions' positions advance by their rows.
    void run_rows(const Group* gr, int G, bool verify) {
        sess[(size_t) cur].pos = pos;
        CK(cudaStreamSynchronize(st));   // the pinned staging is free again
        {   // the cells the rows write, on pages of the pool (no session of the window evicted for another); the sessions
            // are touched now (the eviction's LRU order)
            std::vector<int> keep;
            for (int g = 0; g < G; ++g) keep.push_back(gr[g].slot);
            for (int g = 0; g < G; ++g) need(gr[g].slot, sess[(size_t) gr[g].slot].pos + gr[g].n, keep);
            for (int g = 0; g < G; ++g) sess[(size_t) gr[g].slot].touched = ++touch_clock;
        }
        int64_t pmax = 0;
        int T = 0;
        for (int g = 0; g < G; ++g) {
            const Sess& ss = sess[(size_t) gr[g].slot];
            hrow[40 + g] = gr[g].slot;
            hrow[48 + g] = T;
            hrow[56 + g] = gr[g].n;
            for (int j = 0; j < gr[g].n; ++j) {
                hrow[T] = gr[g].tok[j];
                hrow[8 + T] = (int32_t) (ss.pos + j);
                hrow[16 + T] = gr[g].slot;
                hrow[24 + T] = ss.rdelta;
                hrow[64 + T] = j;
                ++T;
            }
            pmax = std::max<int64_t>(pmax, ss.pos + gr[g].n - 1);
        }
        CK(cudaMemcpyAsync(tok, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        if (d_rj) CK(cudaMemcpyAsync(d_rj, hrow + 64, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gslot, hrow + 40, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_grow0, hrow + 48, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = G;
        rows_deferred = true;
        run_graph_key((verify ? 1000 : 0) + G * 10 + (T - G), [&] { forward(T, pmax, T, use_graph, verify); });
        rows_deferred = false;
        rows_mode = false;
        CK(cudaMemcpyAsync(hrow + 32, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < T; ++r) rows_pick[r] = hrow[32 + r];
        if (!verify)
            for (int g = 0; g < G; ++g) sess[(size_t) gr[g].slot].pos += gr[g].n;
        pos = sess[(size_t) cur].pos;
        rows_G_last = G;
        // (Qwen4: a verify window's routing is counted at commit_rows, its kept rows only; Qwen3.6 counts every row here)
        if (m->hybrid && (!verify || !m->q4x)) {
            count_rows(T);
            if (++win_count % kRebalanceEvery == 0) rebalance_decode();
        }
    }
    /// One window for the next token of each of the rows' sessions (no proposals): the greedy picks in rows_pick.
    void step_rows(const Row* rows, int nb) {
        Group gr[kVerify];
        for (int r = 0; r < nb; ++r) gr[r] = {rows[r].slot, 1, {rows[r].tok, 0}};
        run_rows(gr, nb, false);
    }
    /// After run_rows(.., verify = true): the GDN state of group g takes its first keep[g] rows (the conv history and the
    /// recurrence run again over the rows' kept inputs, as commit() does) and the session advances by keep[g].
    void commit_rows(const Group* gr, const int* keep, int G) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        sess[(size_t) cur].pos = pos;
        for (int i = 0; i < G; ++i) hrow[56 + i] = keep[i];   // (hrow's slot / first-row words are the window's, unchanged)
        CK(cudaMemcpyAsync(d_gcnt, hrow + 56, (size_t) G * 4, cudaMemcpyHostToDevice, st));
        rows_mode = true;
        rows_G = G;
        run_graph_key(2000 + G, [&] {
            if (m->q4x && d_plehist_tab != nullptr && ple_hist != nullptr) {   // the PLE histories take the kept rows
                const int HW = q4x::kHc * (int) g.n_embd;
                q4x::k_ple_commit_rows<<<dim3((HW + 255) / 256, G), 256, 0, st>>>(d_plehist_tab, pnrm, HW, d_gslot, d_grow0,
                                                                                d_gcnt);
                q4x::k_ple_hist_rows<<<G, 32, 0, st>>>(tok, d_pletok_tab, d_gslot, d_grow0, d_gcnt);
            }
            for (size_t l = 0; l < m->layers.size(); ++l) {
                const Layer& L = m->layers[l];
                if (L.attn) continue;
                k_conv_seq<<<dim3(C / 128, G), 128, 0, st>>>(nullptr, v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, 1, true,
                                                             d_conv_tab + l * n_sess, d_gslot, d_grow0, d_gcnt);
                k_gdn_seq<<<dim3(HV, G), dim3(128, 4), 0, st>>>(nullptr, v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm,
                                                                m->eps, nullptr, HK, HV, 1, true, d_S_tab + l * n_sess,
                                                                d_gslot, d_grow0, d_gcnt);
            }
        });
        rows_mode = false;
        CK(cudaStreamSynchronize(st));
        for (int i = 0; i < G; ++i) sess[(size_t) gr[i].slot].pos += keep[i];
        pos = sess[(size_t) cur].pos;
        if (m->hybrid && m->q4x) {   // Qwen4: the window's routing, its kept rows only (a rejected proposal never moves the slots)
            const int Kp = (int) m->top_k;
            for (size_t li = 0; li < row_ids.size() && li < hy.size(); ++li) {
                if (row_ids[li].empty()) continue;
                for (int i = 0, r0 = 0; i < G; r0 += gr[i].n, ++i)
                    for (int e = r0 * Kp; e < (r0 + keep[i]) * Kp; ++e) {
                        const size_t x = (size_t) row_ids[li][(size_t) e];
                        hy[li].score[x] += 1.0;
                        hy[li].heat[x] += 1.0;
                    }
            }
            if (++win_count % kRebalanceEvery == 0) rebalance_decode();
        }
    }

    /// The MTP block over rows of several sessions: row r reads token tok at cell `cell` of session `slot` and the seed
    /// hidden at `seed` (device, res_width() floats: Qwen4's hyper-connection residual, else n_embd); its draft - the
    /// block's greedy pick after that row - ends up in mtp_pick[r], and the block's K / V cells (Qwen4: and its QSA key
    /// caches) are written.  Qwen4 runs forward_mtp's graph_mtp per row: k_mtp_in per stream, eh_proj, the block, its
    /// hyper-connection head and the draft head (--draft-vocab), each row as a one-session draft computes it.
    struct MtpRow { int slot; int32_t tok; int64_t cell; const float* seed; };
    int32_t mtp_pick[kVerify] = {};
    float* logits_mr = nullptr;
    int32_t* pick_mr = nullptr;
    void mtp_rows(const MtpRow* rows, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        const size_t RW = (size_t) m->res_width();
        if (!logits_mr) {
            logits_mr = dalloc((size_t) kVerify * g.n_vocab);
            pick_mr = dalloc_t<int32_t>(kVerify);
        }
        sess[(size_t) cur].pos = pos;
        CK(cudaStreamSynchronize(st));
        {   // the cells the rows write (the MTP block's K / V), on pages of the pool
            std::vector<int> keep;
            for (int r = 0; r < T; ++r) keep.push_back(rows[r].slot);
            for (int r = 0; r < T; ++r) need(rows[r].slot, rows[r].cell + 1, keep);
        }
        int64_t pmax = 0;
        for (int r = 0; r < T; ++r) {
            hrow[r] = rows[r].tok;
            hrow[8 + r] = (int32_t) rows[r].cell;
            hrow[16 + r] = rows[r].slot;
            hrow[24 + r] = sess[(size_t) rows[r].slot].rdelta;
            pmax = std::max<int64_t>(pmax, rows[r].cell);
            CK(cudaMemcpyAsync(mtp_seed() + (size_t) r * RW, rows[r].seed, RW * 4, cudaMemcpyDeviceToDevice, st));
        }
        CK(cudaMemcpyAsync(tok_m, hrow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rcell, hrow + 8, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hrow + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rdelta, hrow + 24, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        mtab_now = nullptr;
        map_on = false;
        rows_mode = true;
        rows_G = T;
        rows_deferred = true;
        // a hybrid MTP layer's host part (the CPU pool's experts) is no graph's: run as it is
        const bool graphed = use_graph && mtp_graph;
        auto body = [&] {
            if (m->q4x) {
                // forward_mtp's rows (graph_mtp): per stream eh_proj([enorm(e) | hnorm(h_s)]), the eh_proj product in
                // pieces of two rows (kHc of them each: a decode batch of at most kGemmT, as a one-session draft's), the
                // block in batch rows, its hyper-connection head over every row, the draft head
                const size_t cat_row = (size_t) 2 * N * q4x::kHc;
                K::iq_embed_rows(m->embd_type, m->embd_mtp, m->embd_row, m->embd_rows, tok_m, T, N, y, st);
                q4x::k_mtp_in<<<dim3(T, q4x::kHc), 256, 0, st>>>(y, mtp_seed(), m->mtp_enorm, m->mtp_hnorm, mtp_cat, N, m->eps);
                for (int r0 = 0; r0 < T; r0 += kGemmT / q4x::kHc) {
                    const int nr = std::min(kGemmT / q4x::kHc, T - r0);
                    mm(m->eh_proj, mtp_cat + (size_t) r0 * cat_row, x + (size_t) r0 * RW, nr * q4x::kHc);
                }
                layer(m->mtp, m->layers.size(), T, pmax, pos0_m, graphed, false, nullptr, nullptr);
                hc_pre(x, m->mtp_hc_head_norm, m->mtp_hc_head_down, m->mtp_hc_head_up, T, hhead_m);
                // the draft head: head_draft's product over the rows (the first draft_n rows of the output matrix, or all)
                const int nv = draft_n > 0 && draft_n < g.n_vocab ? draft_n : (int) g.n_vocab;
                Mat sub = m->head;
                sub.n_out = nv;
                quant(hhead_m, N, T, q8);
                mmq(sub, q8, logits_mr, T);
                k_argmax<<<dim3(kArgBlocks, T), kThreads, 0, st>>>(logits_mr, nv, pick_mr, amv, ami, false);
                k_argmax<<<dim3(1, T), kThreads, 0, st>>>(logits_mr, kArgBlocks, pick_mr, amv, ami, true);
                return;
            }
            K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, m->embd_rows, tok_m, T, N, y, st);
            k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);                 // [e | ...]
            k_rms_ld<<<T, kThreads, 0, st>>>(mtp_seed(), N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);   // [... | h]
            mm(m->eh_proj, mtp_cat, x, T);
            k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
            layer(m->mtp, m->layers.size(), T, pmax, pos0_m, graphed, false, m->mtp_shnorm, hmtp);
            mm(m->head, hmtp, logits_mr, T);
            k_argmax<<<dim3(kArgBlocks, T), kThreads, 0, st>>>(logits_mr, (int) g.n_vocab, pick_mr, amv, ami, false);
            k_argmax<<<dim3(1, T), kThreads, 0, st>>>(logits_mr, kArgBlocks, pick_mr, amv, ami, true);
        };
        if (graphed) run_graph_key(3000 + T, body);
        else body();
        rows_deferred = false;
        rows_mode = false;
        CK(cudaMemcpyAsync(hrow + 32, pick_mr, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < T; ++r) mtp_pick[r] = hrow[32 + r];
    }
    /// mtp_rows over any number of rows: calls of at most kVerify rows, a session's rows in one call (consecutive in
    /// `rows`); picks[r] = row r's draft.
    void mtp_rows_all(const std::vector<MtpRow>& rows, std::vector<int32_t>& picks) {
        picks.assign(rows.size(), 0);
        for (size_t at = 0; at < rows.size();) {
            size_t take = std::min<size_t>(rows.size() - at, kVerify);
            while (take > 1 && at + take < rows.size() && rows[at + take].slot == rows[at + take - 1].slot) --take;
            mtp_rows(rows.data() + at, (int) take);
            for (size_t r = 0; r < take; ++r) picks[at + r] = mtp_pick[r];
            at += take;
        }
    }
    /// Session `slot`'s hidden state after its last kept row: row `r` of the last window's hmain (Qwen4: the whole
    /// hyper-connection residual), the seed of its next first MTP proposal.
    void keep_hlast(int slot, int r) {
        const size_t RW = (size_t) m->res_width();
        CK(cudaMemcpyAsync(sess[(size_t) slot].hlast, hmain + (size_t) r * RW, RW * 4, cudaMemcpyDeviceToDevice, st));
    }
    /// Row r's logits of the last step_rows, on the host.
    void host_logits_row(int r, std::vector<float>& out) {
        out.resize((size_t) m->g.n_vocab);
        CK(cudaMemcpyAsync(out.data(), logits + (size_t) r * m->g.n_vocab, out.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
    /// Rows r0 .. r0 + n - 1 of the last window's logits, on the host (a sampled slot's verify rows: spec_decide).
    void host_logits_rows(int r0, int n, std::vector<float>& out) {
        out.resize((size_t) n * m->g.n_vocab);
        CK(cudaMemcpyAsync(out.data(), logits + (size_t) r0 * m->g.n_vocab, out.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }

    /// Session dst takes session src's state: the recurrent state, the cache's first src.pos cells (copied into pages of
    /// its own), the position, the pictures' offset (for a conversation read in one session that continues in another).
    /// false (nothing changed): the pool has no room for dst's copy (src and dst are never evicted for it).
    bool copy_session(int src, int dst) {
        if (src == dst) return true;
        const int64_t n = sess_pos(src);
        if (pages_of(n) > pool_room(dst, {src})) return false;
        release(dst);   // dst's own cells go: it takes src's
        if (!reserve(dst, n, {src})) return false;
        for_each([&](Engine& e) { e.copy_session_own(src, dst); });
        return true;
    }
    void copy_session_own(int src, int dst) {
        if (src == dst) return;
        sess[(size_t) cur].pos = pos;
        const auto& g = m->g;
        const Sess& a = sess[(size_t) src];
        Sess& b = sess[(size_t) dst];
        const size_t C = (size_t) g.ssm_conv_channels;
        const int np = pages_of(a.pos);   // src's pages in use: copied whole, into dst's pages (reserve gave them)
        for (size_t l = 0; l < a.conv.size(); ++l) {
            if (a.conv[l]) {
                CK(cudaMemcpyAsync(b.conv[l], a.conv[l], C * (g.ssm_d_conv - 1) * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(b.S[l], a.S[l], (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4,
                                   cudaMemcpyDeviceToDevice, st));
            }
        }
        if (np > 0) {
            const size_t row = m->kv_row(), HKV = (size_t) g.n_head_kv;
            for (size_t l = 0; l < kc.size(); ++l)
                if (kc[l])
                    for (__half* p : {kc[l], vc[l]})
                        k_copy_pages<<<dim3((unsigned) np, (unsigned) HKV), 256, 0, st>>>(
                            reinterpret_cast<uint8_t*>(p), (size_t) pool_cells * row, (size_t) kPage * row, pg_of(src),
                            pg_of(dst));
            for (size_t l = 0; l < ikr.size(); ++l)
                if (ikr[l]) {
                    const size_t kb = (size_t) q4x::kIdxDim * sizeof(__half);
                    k_copy_pages<<<dim3((unsigned) np, 1), 256, 0, st>>>(reinterpret_cast<uint8_t*>(ikr[l]), 0,
                                                                         (size_t) kPage * kb, pg_of(src), pg_of(dst));
                    k_copy_pages<<<dim3((unsigned) np, 1), 256, 0, st>>>(reinterpret_cast<uint8_t*>(ikp[l]), 0,
                                                                         (size_t) (kPage / m->idx_blk) * kb, pg_of(src),
                                                                         pg_of(dst));
                }
        }
        CK(cudaMemcpyAsync(b.hlast, a.hlast, (size_t) m->res_width() * 4, cudaMemcpyDeviceToDevice, st));
        if (a.ple_hist && b.ple_hist) {
            CK(cudaMemcpyAsync(b.ple_hist, a.ple_hist, (size_t) q4x::kPleHist * q4x::kHc * g.n_embd * 4,
                               cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(b.ple_tok, a.ple_tok, 2 * sizeof(int32_t), cudaMemcpyDeviceToDevice, st));
        }
        CK(cudaStreamSynchronize(st));
        b.pos = a.pos;
        b.rdelta = a.rdelta;
        b.live = a.live;
        b.imgs = a.imgs;
        if (dst == cur) load_cur();
    }
    int hybrid_swaps_after_prompt = 2048;
    /// the MTP seed rows of a prompt chunk: a buffer the block's own forward does not use (`moe_out`, [tmax][N])
    float* mtp_seed() { return m->q4x ? mseed : moe_out; }

    /// a lookup window's drafts after x (the newest token of `dk`'s history), in `out`: at most spec_lookup_max, at
    /// most `room` (the tokens the answer may still take after x), within the context, cut after a drafted end of turn
    /// (`eos`); none when fewer than spec_lookup_min are left.
    /// `at`: the cell of x (a batch slot's; default the current session's position).
    void lookup_drafts(lamina::spec::SuffixDrafter& dk, int64_t room, std::vector<int32_t>& out, bool (*eos)(int) = nullptr,
                       int64_t at = -1) {
        const int64_t k = std::min<int64_t>({(int64_t) spec_lookup_max, room, ctx - (at >= 0 ? at : pos) - 1});
        out.resize((size_t) kVerify);
        out.resize((size_t) (k > 0 ? dk.propose((int) k, out.data()) : 0));
        if (eos != nullptr)
            for (size_t i = 0; i < out.size(); ++i)
                if (eos(out[i])) { out.resize(i + 1); break; }
        if ((int) out.size() < spec_lookup_min) out.clear();
    }

    /// --spec-lookup-batch (with --batch-mtp and --spec-lookup N): batch windows verify lookup drafts too.
    bool lookup_batch = false;
    long long lk_page_cut = 0;   // drafts cut because the free list had no page for them (the summary)
    /// a batch window's extra rows (`room`: kVerify less one a slot), given out in turn (`order`, indices into
    /// slot_of).  lk[i]: slot i's lookup drafts (empty: none).  First one extra row a slot, in turn, as a window without
    /// lookup gives them: a slot with lookup drafts takes it for its first draft, any other for its MTP proposal when
    /// mtp(i) says it may (mtp reserves the proposal's cell).  Then the rows left, one at a time in turn, to the slots with
    /// more drafts.  Drafts take their K / V pages from the slot's own or the free list only (never an eviction): fewer
    /// while they do not fit; below spec_lookup_min the slot verifies its MTP proposal instead (mtp(i)).  Out: lk[i] cut
    /// to its rows (empty: none); cand[i] = 1 when slot i verifies anything (its lookup drafts, else its MTP proposal).
    void plan_lookup_rows(const std::vector<int>& order, int room, const std::vector<int>& slot_of,
                          std::vector<std::vector<int32_t>>& lk, std::vector<char>& cand,
                          const std::function<bool(int)>& mtp) {
        std::vector<int> share(slot_of.size(), 0);
        int left = room;
        for (int i : order) {
            if (left == 0) break;
            if (!lk[(size_t) i].empty()) {
                share[(size_t) i] = 1;
                --left;
            } else if (mtp(i)) {
                cand[(size_t) i] = 1;
                --left;
            }
        }
        for (bool more = true; more && left > 0;) {
            more = false;
            for (int i : order)
                if (left > 0 && share[(size_t) i] > 0 && share[(size_t) i] < (int) lk[(size_t) i].size()) {
                    ++share[(size_t) i];
                    --left;
                    more = true;
                }
        }
        for (int i : order) {
            std::vector<int32_t>& d = lk[(size_t) i];
            if (share[(size_t) i] == 0) { d.clear(); continue; }
            d.resize((size_t) share[(size_t) i]);
            const int b = slot_of[(size_t) i];
            const int64_t p = sess_pos(b);
            while (!d.empty() && !reserve(b, p + 1 + (int64_t) d.size(), {}, false)) {
                d.pop_back();
                ++lk_page_cut;
            }
            if ((int) d.size() < spec_lookup_min) {
                d.clear();
                if (mtp(i)) cand[(size_t) i] = 1;
            } else {
                cand[(size_t) i] = 1;
            }
        }
    }

    /// One speculative step with D MTP drafts (greedy): `x` is the next token (decided, not processed); `fix` the
    /// tokens of the rows the block must redo first (the drafts the last window accepted, seeded by hmain rows
    /// 0 .. fix.size() - 1 of that window).  Drafts d1 .. dD, then the window [x, d1 .. dD] through the main model;
    /// returns the accepted count a and writes the picks of rows 0 .. a (row a's pick is the token after them).
    /// `cancel`: a stop asked for before the state moves keeps only x (the caller then emits no draft), so that a request
    /// stopped mid-answer leaves the state at the tokens it has shown: a conversation that continues from them (the server's
    /// hand-over of a stopped request to a batch slot) reuses it instead of reading them again.
    ///
    /// `ext` (a lookup window): the drafts are its first D tokens instead.  The MTP block (when there is one) still
    /// takes the redo rows and x, its draft head off, so its caches hold every kept token; no chained drafts.
    int spec_step(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts, int32_t* picks,
                  const std::atomic<bool>* cancel = nullptr, const SpecDecide* decide = nullptr,
                  const std::vector<int32_t>* ext = nullptr) {
        const int N = (int) m->res_width();   // the hidden rows (Qwen4: the hyper-connection residual)
        Engine& L = *lst;   // the MTP block, the picks and hlast are the last stage's
        const bool look = ext != nullptr;
        if (look) D = std::min<int>(D, (int) ext->size());
        if (main_hybrid) D = std::min<int>(D, (int) (kRebalanceEvery - pos % kRebalanceEvery) - 1);
        const int T0 = (int) fix.size() + 1;   // the redo rows and the row of x
        need(cur, pos + D + 1);   // the cells the drafts and the verify window write, on pages of the pool
        sync_all();
        L.on();
        float* seeds = L.mtp_seed();
        if (mtp_d > 0) {   // (a lookup window without MTP: no block to keep in step)
            // rows of the first MTP call: (hmain row i, fix[i]) at positions pos - fix.size() + i, then (hlast, x) at pos
            for (int i = 0; i < (int) fix.size(); ++i) L.hpin[16 + i] = fix[(size_t) i];
            L.hpin[16 + fix.size()] = x_tok;
            L.hpin[1] = (int32_t) (pos - (int64_t) fix.size());
            CK(cudaMemcpyAsync(L.tok_m, L.hpin + 16, (size_t) T0 * 4, cudaMemcpyHostToDevice, L.st));
            CK(cudaMemcpyAsync(L.pos0_m, L.hpin + 1, 4, cudaMemcpyHostToDevice, L.st));
            // seeds: hmain rows 0 .. fix - 1 are the h of the positions before the fixed rows; hlast is that before x
            if (!fix.empty())
                CK(cudaMemcpyAsync(seeds, L.hmain, fix.size() * (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
            CK(cudaMemcpyAsync(seeds + fix.size() * (size_t) N, L.hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
            L.forward_mtp(T0, pos - (int64_t) fix.size(), seeds, D > 0 && !look, false);
            // a lookup window rewrites hpin (tokens, position) next: the copies above read it first (the MTP drafts'
            // take() syncs here)
            if (look) CK(cudaStreamSynchronize(L.st));
        }
        drafts.assign((size_t) D, 0);
        if (look) std::copy(ext->begin(), ext->begin() + D, drafts.begin());
        // a draft's pick, and with --spec-min-p whether the drafts so far are together sure enough (the product of
        // their probabilities under the draft head) to keep it, else the drafts end before it
        float joint = 1.f;
        auto take = [&](int d) {
            CK(cudaMemcpyAsync(L.hpin + 2, L.pick_m, 4, cudaMemcpyDeviceToHost, L.st));
            if (draft_min_p > 0.f) CK(cudaMemcpyAsync(L.hpin + 11, L.p_draft, 4, cudaMemcpyDeviceToHost, L.st));
            CK(cudaStreamSynchronize(L.st));
            drafts[(size_t) d] = L.hpin[2];
            if (draft_min_p <= 0.f) return;
            float p = 0.f;
            std::memcpy(&p, L.hpin + 11, 4);
            joint *= p;
            if (joint < draft_min_p) D = d;
        };
        if (D > 0 && !look) take(0);
        int last_row = T0 - 1;   // the row of the previous MTP call whose output seeds the next draft
        for (int d = 1; d < D && !look; ++d) {   // chained: (the block's own output, the last draft) at the next position
            L.hpin[0] = drafts[(size_t) d - 1];
            L.hpin[1] = (int32_t) (pos + d);
            CK(cudaMemcpyAsync(L.tok_m, L.hpin, 4, cudaMemcpyHostToDevice, L.st));
            CK(cudaMemcpyAsync(L.pos0_m, L.hpin + 1, 4, cudaMemcpyHostToDevice, L.st));
            CK(cudaMemcpyAsync(seeds, L.hmtp + (size_t) last_row * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
            last_row = 0;
            if (L.mtp_graph) L.graph_run(L.gs().gm1, [&] { L.forward_mtp(1, pos + d, seeds, true, L.use_graph); });
            else L.forward_mtp(1, pos + d, seeds, true, false);
            take(d);
        }
        drafts.resize((size_t) D);
        on();
        // the verify window
        const int T = D + 1;
        hpin[16] = x_tok;
        for (int d = 0; d < D; ++d) hpin[17 + d] = drafts[(size_t) d];
        CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        put_pos(pos);
        rows_deferred = true;
        pass([T](Engine& e) -> cudaGraphExec_t& { return e.gs().gv[T]; }, true, T, pos, T, true);
        rows_deferred = false;
        L.on();
        int a = 0;
        if (decide != nullptr && *decide) {   // a sampled request: the window's rows decide (mtp_sampled)
            const size_t V = (size_t) m->g.n_vocab;
            spec_rows.resize((size_t) T * V);
            CK(cudaMemcpyAsync(spec_rows.data(), L.logits, (size_t) T * V * 4, cudaMemcpyDeviceToHost, L.st));
            CK(cudaStreamSynchronize(L.st));
            a = (*decide)(spec_rows.data(), T, drafts, picks);
            if (cancel != nullptr && cancel->load()) a = 0;   // picks[0] stays a draw from row 0 (a kept d1 is one)
        } else {
            CK(cudaMemcpyAsync(L.hpin + 2, L.pick, (size_t) T * 4, cudaMemcpyDeviceToHost, L.st));
            CK(cudaStreamSynchronize(L.st));
            while (a < D && L.hpin[2 + a] == drafts[(size_t) a]) ++a;
            if (cancel != nullptr && cancel->load()) a = 0;
            for (int i = 0; i <= a; ++i) picks[i] = L.hpin[2 + i];
        }
        on();
        commit(a + 1);
        L.on();
        CK(cudaMemcpyAsync(L.hlast, L.hmain + (size_t) a * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, L.st));
        on();
        advance(a + 1);
        after_rows(a + 1);
        return a;
    }

    /// The first prompt after load ran at about half speed (pp4096 rep 0: ~1770 tok/s against ~3290): the GPU's code
    /// objects, the BLAS handles' kernels and the decode graph are made on first use.  A throw-away prompt of one
    /// chunk, a decode step and (with drafts) a speculative step at load do that before the first request; then the
    /// state, the cache position and the hybrid counters are as after load.
    bool warming = false;
    void warmup() {
        const auto t0 = Clock::now();
        for_each([](Engine& e) { e.warming = true; });   // every stage (the layer dumps skip the warm-up)
        const int32_t filler = 198;   // a newline: any token works
        // one prompt chunk (shorter when the context is: Qwen4's dense-exact cap), a GEMM chunk and a decode step (and a
        // speculative step: every cell of them within the context, so on the pooled cache's pages of one session)
        std::vector<int32_t> toks(
            (size_t) std::max<int64_t>(kGemmT + 1, std::min<int64_t>(tmax, ctx - 2 * kGemmT - kVerify - 4)), filler);
        process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
        if (tmax > kGemmT + 1) process(toks.data(), kGemmT + 1, [](int64_t) {});   // the smallest GEMM chunk too
        process(&filler, 1, [](int64_t) {});
        if (mtp_d > 0) {
            std::vector<int32_t> fix, drafts;
            int32_t picks[16];
            spec_step(filler, fix, mtp_d, drafts, picks);
        }
        sync_all();
        for_each([](Engine& e) { e.warming = false; });
        for (Hy& H : hy) {
            std::fill(H.score.begin(), H.score.end(), 0.0);
            std::fill(H.pscore.begin(), H.pscore.end(), 0.0);   // the warm-up's counts and counters go
            std::fill(H.heat.begin(), H.heat.end(), 0.0);
            H.st_gpu = H.st_cpu = H.st_dgpu = H.st_dcpu = H.st_swaps = H.st_decays = 0;
            H.rq_dgpu = H.rq_dcpu = H.rq_swaps = 0;
        }
        rb_calls = 0;
        hy_cpu = hy_gpu = hy_swaps = 0;
        hy_cpu_ms = 0;
#if defined(LAMINA_Q36_CPU_POOL)
        if (pool) {   // the pool's phase times and NUMA counts from here on (the end-of-run report)
            pool->ms_multi_gu = pool->ms_multi_q = pool->ms_multi_down = 0;
            pool_parts0 = pool->numa_parts();
            pool_stolen0 = pool->numa_stolen();
            pool_dup0[0] = pool->dup_parts(0);
            pool_dup0[1] = pool->dup_parts(1);
        }
#endif
        reset();
        std::fprintf(stderr, "lamina: warmed up in %.1f s (one prompt chunk, a decode step%s)\n",
                     ms_since(t0) / 1000.0, mtp_d > 0 ? ", a speculative step" : "");
    }

    int greedy() {
        Engine& L = *lst;
        L.on();
        CK(cudaMemcpyAsync(L.hpin + 2, L.pick, 4, cudaMemcpyDeviceToHost, L.st));
        CK(cudaStreamSynchronize(L.st));
        on();
        return L.hpin[2];
    }
    void host_logits(std::vector<float>& out) {
        Engine& L = *lst;
        out.resize((size_t) m->g.n_vocab);
        L.on();
        CK(cudaMemcpyAsync(out.data(), L.logits, out.size() * 4, cudaMemcpyDeviceToHost, L.st));
        CK(cudaStreamSynchronize(L.st));
        on();
    }
};

// ------------------------------------------------------------------------------------------------ the experts' host arena
#if defined(LAMINA_Q36_CPU_POOL)
/// An on/off environment switch: unset (or empty) gives `def`, "0" off, any other number on.
bool env_switch(const char* name, bool def) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def;
    return std::atoi(v) != 0;
}

/// The host's transparent huge page mode ("always", "madvise" or "never"), empty where unknown (not Linux).
std::string thp_mode() {
    std::ifstream f("/sys/kernel/mm/transparent_hugepage/enabled");
    std::string s;
    if (!(f && std::getline(f, s))) return "";
    const size_t a = s.find('['), b = s.find(']');
    return a != std::string::npos && b != std::string::npos && b > a ? s.substr(a + 1, b - a - 1) : "";
}

/// The bytes of [lo, hi) that the kernel maps with 2 MiB pages (AnonHugePages of /proc/self/smaps), -1 where unknown.
long long anon_huge_bytes(const uint8_t* lo, const uint8_t* hi) {
    std::ifstream f("/proc/self/smaps");
    if (!f) return -1;
    std::string line;
    bool in = false;
    long long kb = 0;
    while (std::getline(f, line)) {
        unsigned long long a = 0, b = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx ", &a, &b) == 2 && line.find(' ') > line.find('-')) {   // a mapping's header
            in = a < (unsigned long long) (uintptr_t) hi && b > (unsigned long long) (uintptr_t) lo;
            continue;
        }
        if (in && line.compare(0, 14, "AnonHugePages:") == 0) kb += std::atoll(line.c_str() + 14);
    }
    return kb * 1024;
}

/// The hybrid layers' experts into their host blocks `base` (each: the experts `stride` apart, kMmqTail zero bytes
/// after the last): every byte zeroed, then each expert's blob, as one loop did before; split by expert ranges over
/// `threads` threads (LAMINA_LOAD_THREADS, default the cores this process may run on, at most 16).  The same bytes in
/// any order; the first touch of the anonymous arena's pages happens here, after their NUMA binding.
void fill_arena(const std::vector<Layer*>& ls, const std::vector<uint8_t*>& base, int64_t ne) {
    int threads = (int) std::min<size_t>(16, lamina::kernels::cpu::physical_cores().size());
    if (const char* v = std::getenv("LAMINA_LOAD_THREADS"); v != nullptr && std::atoi(v) > 0) threads = std::atoi(v);
    constexpr int64_t kPer = 16;   // experts a task
    struct Task {
        size_t l;
        int64_t e0, e1;
    };
    std::vector<Task> tasks;
    for (size_t l = 0; l < ls.size(); ++l)
        for (int64_t e = 0; e < ne; e += kPer) tasks.push_back({l, e, std::min(ne, e + kPer)});
    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < tasks.size();) {
            const Task& t = tasks[i];
            const Layer& L = *ls[t.l];
            uint8_t* b = base[t.l];
            std::memset(b + (size_t) t.e0 * L.stride, 0, (size_t) (t.e1 - t.e0) * L.stride + (t.e1 == ne ? kMmqTail : 0));
            for (int64_t e = t.e0; e < t.e1; ++e) expert_blob(L, e, b + (size_t) e * L.stride);
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(work);
    work();
    for (std::thread& t : pool) t.join();
}

/// Where the hybrid layers' experts live in host memory.
///  - Default: one cudaHostAlloc block (4 KiB pages, placed by the process's NUMA policy), as before.
///  - LAMINA_ARENA_HUGEPAGES (default on for Qwen4 where the host has transparent huge pages, `madvise` or `always`;
///    =0 off, =1 on for Qwen3.6 too): one anonymous mapping, each layer on a 2 MiB boundary, advised to 2 MiB pages
///    (MADV_HUGEPAGE), filled, then page-locked layer by layer (cudaHostRegister).  The GPU's copies of a prompt's
///    experts read physically contiguous 2 MiB pages, and the CPU pool's streams cross fewer page boundaries.
///  - LAMINA_ARENA_NUMA_SPLIT=1 (opt-in, two NUMA nodes): the same mapping; before the first touch each layer's first
///    half of experts prefers node 0 and the rest node 1, on whole 2 MiB pages (numa.hpp).  The node ranges go to the
///    pool (ExpertPool::set_numa), whose fused layer (LAMINA_POOL_FUSED=1) gives each thread its own node's experts
///    first.
///  - LAMINA_ARENA_NUMA_DUP=1 (opt-in, two NUMA nodes): the same mapping twice as long; the first copy prefers
///    node 0 and is the one page-locked (the GPU's copies and slots read it), the second, filled with the same bytes,
///    prefers node 1 and is read only by the CPU pool: each pool thread reads its own node's copy
///    (ExpertPool::set_numa_dup), so no expert row crosses the socket link and no thread steals.  It takes the arena's
///    size again in host memory (not page-locked).  It replaces LAMINA_ARENA_NUMA_SPLIT where both are set.
/// Only the place and paging of the bytes change: the same bytes at the same offsets within each layer.  Where the
/// mapping, the advice, the binding or a page-lock fails, the arena falls back (said on stderr): no advice keeps 4 KiB
/// pages, no binding keeps the process policy, no mapping or page-lock the cudaHostAlloc block.
struct HostArena {
    std::vector<uint8_t*> base;   // each hybrid layer's block
    std::vector<lamina::kernels::cpu::BlobNodeRange> ranges;   // LAMINA_ARENA_NUMA_SPLIT: each layer half's node
    bool pinned = false, anon = false;
    long long sampled = 0, on_node = 0;   // the split's page sample: pages read, pages on their range's node
    // LAMINA_ARENA_NUMA_DUP: the node-0 copy [dup_lo, dup_hi) and the node-1 copy's offset (0: no duplicate); every
    // 2 MiB page of each copy checked: pages on node 0 / node 1 / elsewhere or unknown
    const uint8_t* dup_lo = nullptr;
    const uint8_t* dup_hi = nullptr;
    std::ptrdiff_t dup_delta = 0;
    long long dup_pages[2][3] = {{0, 0, 0}, {0, 0, 0}};
};

bool host_arena(const Model& m, const std::vector<Layer*>& ls, int64_t ne, size_t host, HostArena& A, std::string& err) {
    namespace C = lamina::kernels::cpu;
    const auto t0 = Clock::now();
    const std::string thp = thp_mode();
    const bool huge = env_switch("LAMINA_ARENA_HUGEPAGES", m.q4x && (thp == "always" || thp == "madvise"));
    bool split = env_switch("LAMINA_ARENA_NUMA_SPLIT", false);
    bool dup = env_switch("LAMINA_ARENA_NUMA_DUP", false);
    if (dup && C::numa_nodes() != 2) {
        std::fprintf(stderr, "lamina: LAMINA_ARENA_NUMA_DUP needs two NUMA nodes (%d here): one copy of the experts\n",
                     C::numa_nodes());
        dup = false;
    }
    if (dup && split) {
        std::fprintf(stderr, "lamina: LAMINA_ARENA_NUMA_DUP replaces LAMINA_ARENA_NUMA_SPLIT: a copy of the experts on each "
                     "node, no split\n");
        split = false;
    }
#if !defined(_WIN32)
    if (huge || split || dup) {
        constexpr size_t kAlign = (size_t) 2 << 20;
        std::vector<size_t> at, size;
        size_t total = 0;
        for (const Layer* L : ls) {
            at.push_back(total);
            size.push_back((L->stride * (size_t) ne + kMmqTail + kAlign - 1) / kAlign * kAlign);
            total += size.back();
        }
        const size_t span = dup ? 2 * total : total;   // LAMINA_ARENA_NUMA_DUP: the second copy right after the first
        void* mp = mmap(nullptr, span + kAlign, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mp == MAP_FAILED && dup) {
            std::fprintf(stderr, "lamina: LAMINA_ARENA_NUMA_DUP: no anonymous mapping of %.1f GiB: one copy of the "
                         "experts\n", (double) span / 1073741824.0);
            dup = false;
            mp = mmap(nullptr, total + kAlign, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        }
        const size_t mapped = (dup ? 2 * total : total) + kAlign;
        if (mp == MAP_FAILED) {
            std::fprintf(stderr, "lamina: expert arena: no anonymous mapping of %.1f GiB: one cudaHostAlloc block instead\n",
                         (double) total / 1073741824.0);
        } else {
            // not into a child: the server forks (popen, tools) after loading, and a fork copies page-locked anonymous
            // pages at once (here 20 GiB: lamina-server's start took 27 s longer); cudaHostAlloc's block is not inherited
            // either
            if (madvise(mp, mapped, MADV_DONTFORK) != 0)
                std::fprintf(stderr, "lamina: expert arena: MADV_DONTFORK refused: a fork of this process copies the arena\n");
            uint8_t* base = (uint8_t*) (((uintptr_t) mp + kAlign - 1) & ~(uintptr_t) (kAlign - 1));
            std::string pages = "4 KiB pages";
            if (huge) {
                if (thp == "never")
                    std::fprintf(stderr, "lamina: expert arena: this host's transparent huge pages are off (never): 4 KiB pages\n");
                else if (madvise(base, mapped - kAlign, MADV_HUGEPAGE) != 0)
                    std::fprintf(stderr, "lamina: expert arena: the kernel refused huge pages (MADV_HUGEPAGE): 4 KiB pages\n");
                else
                    pages = "2 MiB pages advised (THP " + (thp.empty() ? std::string("unknown") : thp) + ")";
            }
            std::vector<C::BlobNodeRange> ranges;
            if (split) {
                if (C::numa_nodes() != 2) {
                    std::fprintf(stderr, "lamina: LAMINA_ARENA_NUMA_SPLIT needs two NUMA nodes (%d here): the arena keeps "
                                 "the process policy\n", C::numa_nodes());
                } else {
                    bool ok = true;
                    for (size_t i = 0; i < ls.size() && ok; ++i) {
                        uint8_t* lo = base + at[i];
                        const size_t half = (size_t) (ne / 2) * ls[i]->stride;
                        const size_t cut = std::min(size[i], (half + kAlign - 1) / kAlign * kAlign);
                        ok = (cut == 0 || C::numa_prefer(lo, cut, 0)) &&
                             (cut == size[i] || C::numa_prefer(lo + cut, size[i] - cut, 1));
                        if (cut > 0) ranges.push_back({lo, lo + cut, 0});
                        if (cut < size[i]) ranges.push_back({lo + cut, lo + size[i], 1});
                    }
                    if (!ok) {
                        ranges.clear();
                        std::fprintf(stderr, "lamina: the kernel refused the expert arena's NUMA binding: it keeps the "
                                     "process policy\n");
                    }
                }
            }
            if (dup && !(C::numa_prefer(base, total, 0) && C::numa_prefer(base + total, total, 1))) {
                // both copies keep the process policy: no gain, so no second copy either
                std::fprintf(stderr, "lamina: the kernel refused the expert arena's NUMA binding: one copy of the experts "
                             "(LAMINA_ARENA_NUMA_DUP off)\n");
                dup = false;   // the second half stays mapped and untouched: no memory (unmapped with the rest)
            }
            std::vector<uint8_t*> bases;
            for (size_t i = 0; i < ls.size(); ++i) bases.push_back(base + at[i]);
            fill_arena(ls, bases, ne);
            if (dup) {   // the same bytes again, first touched under node 1's binding
                std::vector<uint8_t*> bases1;
                for (size_t i = 0; i < ls.size(); ++i) bases1.push_back(base + total + at[i]);
                fill_arena(ls, bases1, ne);
                for (int c = 0; c < 2; ++c)
                    for (size_t o = 0; o < total; o += kAlign) {
                        const int nd = C::numa_node_of(base + (size_t) c * total + o);
                        ++A.dup_pages[c][nd == 0 ? 0 : nd == 1 ? 1 : 2];
                    }
            }
            const long long hp = anon_huge_bytes(base, base + (dup ? 2 * total : total));   // before the page-lock splits the mappings
            long long sampled = 0, on_node = 0;
            for (const C::BlobNodeRange& r : ranges)
                for (const uint8_t* p : {r.lo, r.lo + (r.hi - r.lo) / 2, r.hi - 4096}) {
                    ++sampled;
                    on_node += C::numa_node_of(p) == r.node;
                }
            // page-lock each layer (the copies of a prompt's experts and the slots' need it); on a refusal, back to the
            // cudaHostAlloc block
            std::vector<void*> locked;
            cudaError_t ce = cudaSuccess;
            for (size_t i = 0; i < ls.size(); ++i) {
                ce = cudaHostRegister(bases[i], ls[i]->stride * (size_t) ne + kMmqTail, cudaHostRegisterPortable);
                if (ce != cudaSuccess) break;
                locked.push_back(bases[i]);
            }
            if (ce != cudaSuccess) {
                (void) cudaGetLastError();
                for (void* p : locked) cudaHostUnregister(p);
                munmap(mp, mapped);
                A.dup_pages[0][0] = A.dup_pages[0][1] = A.dup_pages[0][2] = 0;
                A.dup_pages[1][0] = A.dup_pages[1][1] = A.dup_pages[1][2] = 0;
                std::fprintf(stderr, "lamina: expert arena: page-locking layer %zu of %zu failed (%s): one cudaHostAlloc "
                             "block instead\n", locked.size() + 1, ls.size(), cudaGetErrorString(ce));
            } else {
                own(&Owned::maps, std::make_pair(mp, mapped));
                for (void* p : locked) own(&Owned::registered, p);
                A.base = std::move(bases);
                A.ranges = std::move(ranges);
                A.pinned = A.anon = true;
                A.sampled = sampled;
                A.on_node = on_node;
                if (dup) {
                    A.dup_lo = base;
                    A.dup_hi = base + total;
                    A.dup_delta = (std::ptrdiff_t) total;
                }
                std::fprintf(stderr, "lamina: expert arena: %.2f GiB anonymous, %s, %s on 2 MiB pages before page-locking"
                             "%s; filled and page-locked in %.1f s\n", (double) total / 1073741824.0, pages.c_str(),
                             hp < 0 ? "unknown" : (std::to_string(hp >> 20) + " MiB").c_str(),
                             A.ranges.empty() ? (dup ? ", a second copy (not page-locked) for NUMA node 1" : "")
                                              : ", each layer's halves on NUMA nodes 0 and 1",
                             ms_since(t0) / 1000.0);
                if (dup)
                    std::fprintf(stderr, "lamina: NUMA duplicate arena: 2 x %.2f GiB; copy 0: %lld of %lld 2 MiB pages on node "
                                 "0 (%lld on node 1, %lld unknown); copy 1: %lld on node 1 (%lld on node 0, %lld unknown)\n",
                                 (double) total / 1073741824.0, A.dup_pages[0][0], (long long) (total / kAlign),
                                 A.dup_pages[0][1], A.dup_pages[0][2], A.dup_pages[1][1], A.dup_pages[1][0],
                                 A.dup_pages[1][2]);
                return true;
            }
        }
    }
#else
    if (huge || split || dup)
        std::fprintf(stderr, "lamina: LAMINA_ARENA_HUGEPAGES / LAMINA_ARENA_NUMA_SPLIT / LAMINA_ARENA_NUMA_DUP: Linux only; "
                     "one cudaHostAlloc block\n");
#endif
    uint8_t* arena = nullptr;
    A.pinned = hmalloc((void**) &arena, host, cudaHostAllocDefault) == cudaSuccess;
    if (!A.pinned) {
        (void) cudaGetLastError();
        arena = (uint8_t*) heap_new(host);
        if (!arena) {
            err = "no host memory for the experts (" + std::to_string(host >> 20) + " MiB)";
            return false;
        }
    }
    size_t off = 0;
    for (const Layer* L : ls) {
        A.base.push_back(arena + off);
        off += L->stride * (size_t) ne + kMmqTail;
    }
    fill_arena(ls, A.base, ne);
    return true;
}
#endif

// ------------------------------------------------------------------------------------------------ expert placement
/// The routed experts after the engine's buffers: all in VRAM when they fit in `vram_gib` (< 0: the free VRAM less a
/// reserve), else the hybrid mode - every expert in host memory, the same number of VRAM slots per layer, a decode
/// batch's other experts on the CPU pool and a prompt chunk's streamed through two staging buffers.  `serve`: --serve
/// (a warning that RAM is tight goes to the server's window too).
bool place_experts(Model& m, Engine& E, double vram_gib, int threads, int hybrid_t, int slots, bool serve,
                   std::string& err) {
    if (!m.moe) return true;   // a dense FFN: no experts to place
    const auto t0 = Clock::now();
    const auto& g = m.g;
    const int64_t ne = g.n_expert;
    std::vector<Layer*> all;   // the stage's layers (and the MTP block on the last)
    for (size_t l = E.l0; l < E.l1; ++l) all.push_back(&m.layers[l]);
    if (m.has_mtp && E.lst == &E) all.push_back(&m.mtp);
    size_t total = 0, per_slot = 0, max_layer = 0;
    for (Layer* L : all) {
        total += L->stride * (size_t) ne + kMmqTail;
        per_slot += L->stride;
        max_layer = std::max(max_layer, L->stride * (size_t) ne);
    }
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const size_t reserve = (size_t) 768 << 20;
    const size_t budget = vram_gib >= 0 ? (size_t) (vram_gib * (double) (1ull << 30))
                                        : (fr > reserve ? fr - reserve : 0);
    size_t budget2 = vram_gib >= 0 ? budget : (fr > reserve ? fr - reserve : 0);
    // the MAIN layers' experts fit, the MTP block's not all (UD-Q6_K_XL on 32 GB): the main layers all in VRAM - the
    // text is the all-in-VRAM text, the decode graph stays - and the MTP block's experts on slots + the CPU pool (its
    // drafts only).  When that needs it: the reserve at 256 MiB instead of 768 (said in the log; --expert-vram sets the
    // budget instead).  LAMINA_Q36_NO_MTP_CPU=1: the plain hybrid mode for every layer.
    size_t total_main = 0;
    for (size_t l = E.l0; l < E.l1; ++l) total_main += m.layers[l].stride * (size_t) ne + kMmqTail;
    bool mtp_only = false;
    if (slots <= 0 && vram_gib < 0 && m.has_mtp && total > budget2 && std::getenv("LAMINA_Q36_NO_MTP_CPU") == nullptr) {
        const size_t small_reserve = (size_t) 256 << 20;
        const size_t room = fr > small_reserve ? fr - small_reserve : 0;
        if (total_main + ((size_t) 64 << 20) <= budget2) {
            mtp_only = true;
        } else if (total_main + ((size_t) 64 << 20) <= room) {
            budget2 = room;
            mtp_only = true;
            std::fprintf(stderr, "lamina: the experts nearly fit: the VRAM reserve at 256 MiB (instead of 768) so that "
                         "every main layer's experts fit; a driver or another program needing more VRAM later can make it "
                         "fail - --expert-vram GiB sets the experts' budget instead\n");
        }
    }
    if (slots <= 0 && total <= budget2 && total + ((size_t) 256 << 20) <= fr) {
        std::vector<uint8_t> blob;
        for (Layer* L : all) {
            CK(dmalloc(&L->blobs, L->stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L->blobs, 0, L->stride * (size_t) ne + kMmqTail));
            blob.assign(L->L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(*L, e, blob.data());
                CK(cudaMemcpy(L->blobs + (size_t) e * L->stride, blob.data(), L->L.bytes, cudaMemcpyHostToDevice));
            }
            L->n_slots = (int) ne;
        }
        std::fprintf(stderr, "lamina: every routed expert in VRAM (%.2f GiB) in %.1f s\n", (double) total / (1 << 30),
                     ms_since(t0) / 1000.0);
        return true;
    }
#if !defined(LAMINA_Q36_CPU_POOL)
    (void) threads;
    (void) hybrid_t;
    (void) serve;
    err = "the routed experts (" + std::to_string(total >> 20) + " MiB) do not fit in VRAM, and this build has no CPU "
          "expert pool (LAMINA_NATIVE_EXPERTS=OFF)";
    return false;
#else
    namespace C = lamina::kernels::cpu;
    m.hybrid = true;
    E.main_hybrid = !mtp_only;
    if (E.main_hybrid) E.use_graph = false;   // the host takes part in every layer
    E.mtp_graph = false;                      // the MTP block's layer is hybrid either way
    E.hybrid_t = std::max(1, std::min(hybrid_t, E.use_mmq ? E.tmax : E.tmax));
    if (!E.use_mmq) E.hybrid_t = E.tmax;   // no streamed prompt path: every batch on slots + the pool
    // the prompt groups' buffers (--prompt-group), before the slots take what is left
    if (E.group_tokens > 0 && E.group_alloc()) {
        CK(cudaMemGetInfo(&fr, &tot));
        budget2 = vram_gib >= 0 ? budget : (fr > reserve ? fr - reserve : 0);
    }
    const size_t staging = E.use_mmq && E.main_hybrid ? 2 * (max_layer + kMmqTail) : 0;
    size_t slot_bytes = budget2 > staging ? budget2 - staging : 0;
    if (slot_bytes + staging + ((size_t) 256 << 20) > fr) slot_bytes = fr > staging + ((size_t) 512 << 20) ? fr - staging - ((size_t) 512 << 20) : 0;
    // --expert-slots: that many per layer (tests: the same split with and without the MTP block)
    int S = slots > 0 ? (int) std::min<int64_t>(ne, slots) : (int) std::min<size_t>((size_t) ne, slot_bytes / per_slot);
    if (mtp_only) {   // the main layers all, the MTP block what is left
        const size_t left = budget2 > total_main ? budget2 - total_main : 0;
        S = (int) std::min<size_t>((size_t) ne, left / m.mtp.stride);
    }
    // the staging loan (LAMINA_Q36_STAGE_LOAN=1).  The staging pair becomes C chunks of the VMM granularity; each
    // layer's slots are a VMM range whose chunks past its first loan_base slots are staging chunks (each lent to one
    // layer).  Auto slots: S as before on own chunks, plus the most slots every layer can add on the staging's chunks
    // (at most ne - 1 a layer).  --expert-slots N: N in all, the fewest own (the most lent) that fit.
    bool loan = false;
    int loan_base = S;
    size_t lG = 0, lSB = 0;
    int64_t lC = 0;
    auto lchunks = [&](size_t b) { return (int64_t) ((b + lG - 1) / lG); };
    auto lneed = [&](int tot, int base) {
        int64_t n = 0;
        for (Layer* L : all) n += lchunks((size_t) tot * L->stride + kMmqTail) - lchunks((size_t) base * L->stride);
        return n;
    };
    if (env_switch("LAMINA_Q36_STAGE_LOAN", false)) {
        const char* why = !E.main_hybrid || mtp_only                     ? "the main layers are not hybrid"
                          : staging == 0                                 ? "no staging pair (the hybrid prompt path on MMQ only)"
                          : m.stage_dev.size() > 1 || E.nxt != nullptr   ? "one GPU only (no layer split)"
                          : !lamina::core::vmm_available()               ? "no CUDA VMM on this GPU"
                          : S <= 0                                       ? "no expert slots"
                                                                         : nullptr;
        int tot = S, base = S;
        if (why == nullptr) {
            lG = (size_t) lamina::core::vmm_granularity();
            lSB = (max_layer + kMmqTail + lG - 1) / lG * lG;
            lC = (int64_t) (2 * lSB / lG);
            if (slots > 0) {
                while (base > 0 && lneed(tot, base - 1) <= lC) --base;
            } else {
                while (tot + 1 < ne && lneed(tot + 1, base) <= lC) ++tot;
            }
            if (tot == base) why = "the staging pair holds no slot";
        }
        if (why != nullptr) {
            std::fprintf(stderr, "lamina: LAMINA_Q36_STAGE_LOAN ignored: %s\n", why);
        } else {
            loan = true;
            loan_base = base;
            std::fprintf(stderr, "lamina: staging loan (LAMINA_Q36_STAGE_LOAN=1): %d slots per layer, %d on own VRAM and %d "
                         "on the staging pair's chunks (%lld of %lld chunks of %zu KiB lent); a streamed prompt takes them, "
                         "the first batch after it puts the same experts back\n", tot, base, tot - base,
                         (long long) lneed(tot, base), (long long) lC, lG >> 10);
            S = tot;
        }
    }
    {   // what the hybrid mode allocates next (the staging pair, the CPU part's outputs, the slots) against the VRAM the
        // sessions and the context left: said with the numbers instead of a cudaMalloc failure (8 slots on a 12 GB card)
        const size_t Tn = (size_t) E.tmax, Nn = (size_t) g.n_embd, Kn = (size_t) m.top_k;
        size_t need = staging + Tn * Kn * Nn * 4 + Tn * Kn * 4;
        for (Layer* L : all) {
            if (mtp_only && L != &m.mtp) need += L->stride * (size_t) ne + kMmqTail;
            else need += (S > 0 ? (size_t) (loan ? loan_base : S) * L->stride + kMmqTail : 0);
        }
        if (need > fr) {
            err = "not enough VRAM left for the hybrid experts' buffers and slots (" + std::to_string((need >> 20)) +
                  " MiB needed, " + std::to_string(fr >> 20) + " MiB free after the weights, the context and the sessions): use "
                  "fewer slots (\"parallel\" / --batch), a shorter --max-context" +
                  (slots > 0 ? ", or fewer --expert-slots" : "");
            return false;
        }
    }
    // host memory: every expert, pinned where the driver allows it (the prompt's stream and the slot copies), first
    // checked against the RAM
    size_t host = 0;
    for (Layer* L : all)
        if (!mtp_only || L == &m.mtp) host += L->stride * (size_t) ne + kMmqTail;
    {
        const lamina::platform::RamFit ram = lamina::platform::ram_fit(host);
        const std::string what = mtp_only ? "the MTP block's routed experts" : "the routed experts (in RAM, every one)";
        if (ram.total > 0)
            std::fprintf(stderr, "lamina: RAM: %s take %.1f GiB, %.1f of this PC's %.1f GiB available\n", what.c_str(),
                         (double) host / 1073741824.0, (double) ram.available / 1073741824.0,
                         (double) ram.total / 1073741824.0);
        if (ram.too_much()) {
            err = ram.say(what, "with the layers over more GPUs (--second-gpu) or a shorter --max-context, every expert "
                                "fits in VRAM and none takes RAM");
            return false;
        }
        if (ram.tight())
            lamina::program::serve_warn(serve, ram.say(what, "close other programs, or fit every expert in VRAM (more "
                                                             "GPUs through --second-gpu, a shorter --max-context)"));
    }
    std::vector<Layer*> hyl;   // the layers whose experts live in host memory, in order
    for (Layer* L : all)
        if (!mtp_only || L == &m.mtp) hyl.push_back(L);
    HostArena arena;
    if (!host_arena(m, hyl, ne, host, arena, err)) return false;
    const bool pinned = arena.pinned;
    size_t hi = 0;   // the next hybrid layer's block
    long long prof_hits = 0;   // slots filled from --expert-profile's ranking
    // the staging pair's chunks, mapped as the two buffers (zeroed), lent to the layers' last slots below.  The
    // ranges live as long as the process (never released: a chunk is mapped twice).
    std::vector<lamina::core::VmmChunk> lpool;
    int64_t lnext = 0;
    if (loan) {
        for (int64_t c = 0; c < lC; ++c) {
            const lamina::core::VmmChunk h = lamina::core::vmm_chunk_new();
            if (h == 0) {
                err = "the staging loan: no VRAM for the staging pair's chunks";
                return false;
            }
            lpool.push_back(h);
        }
        auto* R = new lamina::core::VmmRange;
        int64_t k = 0;
        if (!R->reserve((uint64_t) (2 * lSB)) || !R->map_range(0, lC, [&] { return lpool[(size_t) k++]; })) {
            err = "the staging loan: mapping the staging pair failed";
            return false;
        }
        E.stage[0] = R->base();
        E.stage[1] = R->base() + lSB;
        CK(cudaMemset(R->base(), 0, 2 * lSB));
    }
    E.hy.resize(all.size());
    for (size_t li = 0; li < all.size(); ++li) {
        Layer& L = *all[li];
        if (mtp_only && &L != &m.mtp) {   // a main layer: every expert in VRAM, as in the all-in-VRAM placement
            CK(dmalloc(&L.blobs, L.stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) ne + kMmqTail));
            std::vector<uint8_t> blob(L.L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(L, e, blob.data());
                CK(cudaMemcpy(L.blobs + (size_t) e * L.stride, blob.data(), L.L.bytes, cudaMemcpyHostToDevice));
            }
            L.n_slots = (int) ne;
            continue;
        }
        L.hblobs = arena.base[hi++];   // filled by host_arena
        L.n_slots = S;
        // --expert-profile: the layer's S highest-ranked experts (the MTP block is the profile's layer n_layers),
        // then the lowest ids not ranked; in slots by id.  Without one: experts 0 .. S-1, as before.
        std::vector<int> pick;
        if (!E.prof_ranked.empty() && S > 0) {
            const int32_t pl = &L == &m.mtp ? (int32_t) m.layers.size() : (int32_t) (E.l0 + li);
            std::vector<char> taken((size_t) ne, 0);
            for (const auto& [l, e] : E.prof_ranked)
                if (l == pl && (int) pick.size() < S && !taken[(size_t) e]) {
                    taken[(size_t) e] = 1;
                    pick.push_back(e);
                }
            prof_hits += (long long) pick.size();
            for (int e = 0; e < ne && (int) pick.size() < S; ++e)
                if (!taken[(size_t) e]) {
                    taken[(size_t) e] = 1;
                    pick.push_back(e);
                }
            std::sort(pick.begin(), pick.end());
        }
        if (S > 0 && loan) {   // own chunks for the first loan_base slots, the staging's for the rest
            auto* R = new lamina::core::VmmRange;
            const int64_t nl = lchunks(L.stride * (size_t) S + kMmqTail), own = lchunks(L.stride * (size_t) loan_base);
            bool ok = R->reserve((uint64_t) nl * lG) && R->map_range(0, own, [] { return (lamina::core::VmmChunk) 0; });
            ok = ok && lnext + (nl - own) <= lC && R->map_range(own, nl, [&] { return lpool[(size_t) lnext++]; });
            if (!ok) {
                err = "the staging loan: mapping layer slots failed";
                return false;
            }
            L.blobs = R->base();
        }
        if (S > 0) {
            if (!loan) CK(dmalloc(&L.blobs, L.stride * (size_t) S + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) S + kMmqTail));
            if (pick.empty()) CK(cudaMemcpy(L.blobs, L.hblobs, L.stride * (size_t) S, cudaMemcpyHostToDevice));
            else
                for (int s = 0; s < S; ++s)
                    CK(cudaMemcpy(L.blobs + (size_t) s * L.stride, L.hblobs + (size_t) pick[(size_t) s] * L.stride,
                                  L.L.bytes, cudaMemcpyHostToDevice));
        }
        Engine::Hy& H = E.hy[li];
        H.slot_of.assign((size_t) ne, -1);
        H.exp_in_slot.assign((size_t) S, 0);
        for (int s = 0; s < S; ++s) {
            const int ex = pick.empty() ? s : pick[(size_t) s];
            H.slot_of[(size_t) ex] = s;
            H.exp_in_slot[(size_t) s] = ex;
        }
        H.score.assign((size_t) ne, 0.0);
        H.pscore.assign((size_t) ne, 0.0);
        H.heat.assign((size_t) ne, 0.0);
        CK(dmalloc(&H.slot_of_d, (size_t) ne * 4));
        CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        if (!C::native_fmt(L.L.gu_type, L.L.d_type, g.n_embd, g.n_ff, H.fmt, err)) return false;
        if (H.fmt.up_off != L.L.up_off || H.fmt.down_off != L.L.down_off || H.fmt.bytes != L.L.bytes) {
            err = "the CPU and GPU expert layouts differ";
            return false;
        }
    }
    const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
    CK(hmalloc((void**) &E.h_h, T * N * 4, cudaHostAllocDefault));
    CK(hmalloc((void**) &E.cpu_out, T * Kp * N * 4, cudaHostAllocDefault));
    CK(hmalloc((void**) &E.h_ids, T * Kp * 4, cudaHostAllocDefault));
    CK(hmalloc((void**) &E.h_miss, T * Kp * 4, cudaHostAllocDefault));
    CK(hmalloc((void**) &E.h_cnt, all.size() * (size_t) ne * 4, cudaHostAllocDefault));
    CK(dmalloc(&E.ecpu, T * Kp * N * 4));
    CK(dmalloc(&E.d_miss, T * Kp * 4));
    E.acts = (uint8_t*) heap_new(T * C::kNativeActBytes + 64);
    CK(event_new(&E.ev_route, cudaEventDisableTiming));
    if (staging) {
        CK(stream_new(&E.cst, cudaStreamNonBlocking));
        for (int b = 0; b < 2; ++b) {
            if (!loan) {   // (the loan mapped them above)
                CK(dmalloc(&E.stage[b], max_layer + kMmqTail));
                CK(cudaMemset(E.stage[b], 0, max_layer + kMmqTail));
            }
            CK(event_new(&E.ev_copy[b], cudaEventDisableTiming));
            CK(event_new(&E.ev_used[b], cudaEventDisableTiming));
            CK(cudaEventRecord(E.ev_used[b], E.st));
        }
    }
    if (loan) {
        if (lnext != lneed(S, loan_base)) {
            err = "the staging loan: lent chunks do not add up";
            return false;
        }
        CK(event_new(&E.ev_loan, cudaEventDisableTiming));
        E.loan_on = true;
        E.loan_base = loan_base;
        E.loan_tail_at = max_layer;
    }
    // the pool: one worker per core this process may run on (sched_getaffinity, one per physical core), except the last,
    // which the host thread takes (CorePlacement).  --cpu-threads above those cores is clamped to them on Qwen4
    // (before, worker 16 of `--cpu-threads 16` on 16 cores had no core and floated unpinned: 17 threads on 16 cores);
    // LAMINA_Q36_POOL_CLAMP=0 keeps the asked count, =1 clamps on Qwen3.6 too.  Any worker count gives the same bytes:
    // a CPU expert row is one kernel call over the whole row whichever thread takes it.
    const C::CorePlacement place(false);
    const int n_cores = (int) place.workers().size();
    int n_workers = threads > 0 ? threads : n_cores;
    if (n_cores > 0 && n_workers > n_cores && env_switch("LAMINA_Q36_POOL_CLAMP", m.q4x)) {
        std::fprintf(stderr, "lamina: CPU pool: --cpu-threads %d is more than the %d cores left beside the host thread's: %d "
                     "workers (LAMINA_Q36_POOL_CLAMP=0 keeps %d, %d of them unpinned)\n", n_workers, n_cores, n_cores,
                     n_workers, n_workers - n_cores);
        n_workers = n_cores;
    }
    E.pool = std::make_unique<C::ExpertPool>(n_workers, /*pin=*/true, /*host_works=*/true, place.workers());
    E.host_pin = std::make_unique<C::HostPin>(place.host());
    E.pool_fused = env_switch("LAMINA_POOL_FUSED", false);
    {
        std::string list;
        for (int i = 0; i < E.pool->workers(); ++i)
            list += (i ? "," : "") + (i < n_cores ? std::to_string(place.workers()[(size_t) i]) : std::string("-"));
        std::fprintf(stderr, "lamina: CPU pool: %d workers on cores %s (- unpinned), the host thread on core %d; %s\n",
                     E.pool->workers(), list.c_str(), place.host(),
                     E.pool_fused ? "one fused phase a layer (LAMINA_POOL_FUSED=1)" : "two phases a layer");
    }
    // LAMINA_ARENA_NUMA_SPLIT: the arena's node ranges and each thread's node to the pool, whose fused layer then drains
    // each thread's own node's experts first; the pages' actual nodes were sampled after the fill
    if (!arena.ranges.empty()) {
        std::vector<int> nodes;
        int per[2] = {0, 0};
        for (int i = 0; i < E.pool->workers(); ++i) {
            nodes.push_back(C::cpu_numa_node(i < n_cores ? place.workers()[(size_t) i] : -1));
            if (nodes.back() == 0 || nodes.back() == 1) ++per[nodes.back()];
        }
        const int host_node = C::cpu_numa_node(place.host());
        E.pool->set_numa(arena.ranges, std::move(nodes), host_node);
        std::fprintf(stderr, "lamina: NUMA split: %d pool workers on node 0, %d on node 1, the host thread on node %d; "
                     "%lld of %lld sampled arena pages on their node%s\n", per[0], per[1], host_node,
                     arena.on_node, arena.sampled,
                     E.pool_fused ? "" : "; the pool uses the split only with LAMINA_POOL_FUSED=1");
    }
    // LAMINA_ARENA_NUMA_DUP: each thread's node to the pool, which then reads every CPU expert from the copy on the
    // reading thread's node (unpinned workers: node -1, the node-0 copy)
    if (arena.dup_delta != 0) {
        std::vector<int> nodes;
        int per[3] = {0, 0, 0};
        for (int i = 0; i < E.pool->workers(); ++i) {
            nodes.push_back(C::cpu_numa_node(i < n_cores ? place.workers()[(size_t) i] : -1));
            ++per[nodes.back() == 0 ? 0 : nodes.back() == 1 ? 1 : 2];
        }
        const int host_node = C::cpu_numa_node(place.host());
        E.pool->set_numa_dup(arena.dup_lo, arena.dup_hi, arena.dup_delta, std::move(nodes), host_node);
        std::fprintf(stderr, "lamina: NUMA duplicate arena: %d pool workers read the node-0 copy, %d the node-1 copy (%d "
                     "on no node: the node-0 copy), the host thread node %d's\n", per[0], per[1], per[2],
                     host_node == 1 ? 1 : 0);
    }
    CK(cudaDeviceSynchronize());
    if (mtp_only)
        std::fprintf(stderr, "lamina: every main layer's routed experts in VRAM (%.2f GiB); the MTP block's: %d of "
                     "%lld in VRAM, the rest on the CPU pool (its drafts only)\n", (double) total_main / (1 << 30), S,
                     (long long) ne);
    else
    std::fprintf(stderr, "lamina: hybrid experts: %d of %lld per layer in VRAM (%.2f GiB), all %.2f GiB in %s host "
                 "memory, the rest of a batch of <= %d rows on %d CPU threads, bigger prompt chunks streamed (%.2f GiB "
                 "staging); %.1f s\n", S, (long long) ne, (double) S * per_slot / (1 << 30), (double) host / (1 << 30),
                 pinned ? "pinned" : "pageable", E.hybrid_t, E.pool->workers() + (E.pool->host_works() ? 1 : 0),
                 (double) staging / (1 << 30), ms_since(t0) / 1000.0);
    if (!E.prof_ranked.empty())
        std::fprintf(stderr, "lamina: expert profile: %lld of %lld slots from its ranking, the rest by id\n", prof_hits,
                     (long long) S * (long long) all.size());
    return true;
#endif
}

// ------------------------------------------------------------------------------------------------ sampling
struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f, repeat = 1.f, freq = 0.f, present = 0.f;
    int top_k = 20, last_n = 0;
    unsigned long long seed = 0;
    bool needs_logits() const { return temperature > 0.f || repeat != 1.f || freq != 0.f || present != 0.f; }
};

/// The distribution a row is sampled from: the penalties applied to lg (n logits), then the kept candidates idx[0 .. keep)
/// with weights p (their sum tot).  -1: a non-finite logit; 0: greedy (temperature 0: idx = {the pick}, p = {1}); 1: sampled.
int sample_dist(float* lg, size_t n, const Sampling& s, const std::vector<int32_t>& hist, std::vector<int>& idx,
                std::vector<double>& p, size_t& keep, double& tot) {
    if (!std::all_of(lg, lg + n, [](float v) { return std::isfinite(v); })) return -1;
    if (s.last_n != 0 && (s.repeat != 1.f || s.freq != 0.f || s.present != 0.f)) {
        std::map<int, int> cnt;
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= hist.size() ? 0 : hist.size() - (size_t) s.last_n;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto& [id, c] : cnt) {
            float& v = lg[(size_t) id];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) c * s.freq + s.present;
        }
    }
    if (s.temperature <= 0.f) {
        idx.assign(1, (int) (std::max_element(lg, lg + n) - lg));
        p.assign(1, 1.0);
        keep = 1;
        tot = 1.0;
        return 0;
    }
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) n));
    idx.resize(n);
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);
    p.resize(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    return 1;
}

/// -1 when the row holds a non-finite logit (the request ends "nonfinite")
int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    std::vector<int> idx;
    std::vector<double> p;
    size_t keep = 0;
    double tot = 0;
    const int k = sample_dist(lg.data(), lg.size(), s, hist, idx, p, keep, tot);
    if (k <= 0) return k < 0 ? -1 : idx[0];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

/// A sampled request's verify window (--mtp-sampled): rows 0 .. T - 1 of logits (row i follows draft i - 1), drafts[i]
/// tested on row i.  Draft d is kept with probability p(d) (its weight over tot; 0 outside the kept candidates); the
/// first one not kept is replaced by a draw from the row's distribution without d; with every draft kept, the last row
/// draws the next token.  picks[0 .. a] get the kept drafts and the drawn token; returns a (-1 in picks[a]: a non-finite
/// row).  hist: the tokens so far (the penalties); the kept drafts join it as the rows go.
int spec_decide(const float* rows, int T, size_t V, const std::vector<int32_t>& drafts, int32_t* picks,
                const Sampling& s, std::vector<int32_t> hist, std::mt19937_64& rng) {
    std::vector<float> row;
    std::vector<int> idx;
    std::vector<double> p;
    for (int i = 0; i < T; ++i) {
        row.assign(rows + (size_t) i * V, rows + (size_t) (i + 1) * V);
        size_t keep = 0;
        double tot = 0;
        const int k = sample_dist(row.data(), V, s, hist, idx, p, keep, tot);
        if (k < 0) {
            picks[i] = -1;
            return i;
        }
        if (i + 1 < T) {
            const int d = drafts[(size_t) i];
            double pd = 0;
            for (size_t j = 0; j < keep; ++j)
                if (idx[j] == d) pd = p[j];
            bool kept = pd >= tot;   // the only candidate (greedy: the pick)
            if (!kept && pd > 0) kept = std::uniform_real_distribution<double>(0.0, tot)(rng) < pd;
            if (kept) {
                picks[i] = d;
                hist.push_back(d);
                continue;
            }
            if (k == 0) {   // greedy (temperature 0): the pick, no draw
                picks[i] = idx[0];
                return i;
            }
            // not kept: a draw from the candidates without d (their weights sum to tot - pd > 0)
            int last = -1;
            double r = std::uniform_real_distribution<double>(0.0, tot - pd)(rng);
            for (size_t j = 0; j < keep; ++j) {
                if (idx[j] == d) continue;
                last = idx[j];
                if ((r -= p[j]) <= 0) break;
            }
            picks[i] = last;
            return i;
        }
        if (k == 0) {
            picks[i] = idx[0];
            return i;
        }
        double r = std::uniform_real_distribution<double>(0.0, tot)(rng);
        int pick = idx[keep - 1];
        for (size_t j = 0; j < keep; ++j) {
            if ((r -= p[j]) <= 0) { pick = idx[j]; break; }
        }
        picks[i] = pick;
        return i;
    }
    return 0;
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
    return v;
}

bool is_eos(int t) { return t == 248044 || t == 248046; }

// ------------------------------------------------------------------------------------------------ pictures
constexpr int32_t kImagePad = 248056;   // <|image_pad|>

/// A request's pictures: the encoder's rows in prompt order, each picture's cell run, and the positions.
struct ImgReq {
    std::vector<float> rows;
    std::vector<ImgKey> imgs;
    std::vector<int32_t> cell_row;   // per prompt cell: its row in `rows`, or -1 (text)
    std::vector<int32_t> mrope;      // [cell][3] t, h, w of every prompt cell (llama.cpp's mtmd positions)
    int32_t delta = 0;               // the text after the prompt: rotary position = cell + delta
};

/// Reads a lamina-vision file (one or more records: int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats, in prompt
/// order) and lays the pictures over the prompt's <|image_pad|> runs.  Positions as mtmd's: text counts up by one; a
/// picture's cells take (t, h, w) = (p, p + row, p + column) and the text after it continues at p + max(nx, ny).  "" or
/// the error.  `keys`: the server's key for each picture (img_keys=), else the embeddings' hash.
std::string build_images(const std::string& path, const std::vector<int32_t>& ids, int64_t n_embd,
                         const std::vector<uint64_t>& keys, ImgReq& r) {
    std::vector<lamina::program::VisionImage> imgs;
    if (std::string ve = lamina::program::read_vision_records(path, n_embd, r.rows, imgs); !ve.empty()) return ve;
    const int64_t n = (int64_t) ids.size();
    r.cell_row.assign((size_t) n, -1);
    r.mrope.assign((size_t) n * 3, 0);
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        r.mrope[(size_t) c * 3] = (int32_t) t;
        r.mrope[(size_t) c * 3 + 1] = (int32_t) h;
        r.mrope[(size_t) c * 3 + 2] = (int32_t) w;
    };
    int64_t p = 0, i = 0;
    size_t k = 0;
    while (i < n) {
        if (ids[(size_t) i] != kImagePad) { put(i, p, p, p); ++p; ++i; continue; }
        if (k >= imgs.size()) return "the prompt has more images than the embeddings file";
        const lamina::program::VisionImage& im = imgs[k++];
        const uint64_t h = lamina::program::vision_image_key(im, keys.size() == imgs.size() ? &keys[k - 1] : nullptr,
                                                             r.rows.data(), n_embd);
        r.imgs.push_back({i, im.n, h});
        for (int64_t j = 0; j < im.n; ++j)
            if (i + j >= n || ids[(size_t) (i + j)] != kImagePad)
                return "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) +
                       " rows but fewer <|image_pad|> tokens";
        for (int64_t j = 0; j < im.n; ++j) {
            const int64_t y = j / im.nx, x = j % im.nx;
            put(i + j, p, p + y, p + x);
            r.cell_row[(size_t) (i + j)] = (int32_t) ((im.off / (size_t) n_embd) + (size_t) j);
        }
        i += im.n;
        p += std::max(im.nx, im.ny);
    }
    if (k != imgs.size()) return "the embeddings file has more images than the prompt";
    if (n > 0 && ids[(size_t) (n - 1)] == kImagePad) return "the prompt cannot end in an image";
    r.delta = (int32_t) (p - n);
    return "";
}

// ------------------------------------------------------------------------------------------------ serve
/// A batch slot: a session decoding (its next token is `x`, not yet in the state).
struct Slot {
    bool active = false, stop = false;
    int32_t x = 0;
    int64_t produced = 0, max_new = 0;
    Sampling smp;
    std::mt19937_64 rng;
    std::vector<int32_t> hist;
    Clock::time_point t0;
    int32_t draft = 0;            // --batch-mtp: the MTP block's proposal for the token after `x`
    bool draft_ready = false;
    long long offered = 0, accepted = 0;
    bool look = false;            // --spec-lookup-batch: the session's drafter holds the prompt and every token emitted
    long long lk_windows = 0, lk_offered = 0, lk_accepted = 0;
};

/// The engine protocol (serve/server.py).  One request at a time on the control lines: GEN / GENI (alone: speculative
/// steps with the MTP block), or with --batch N BGEN / BGENI <slot> (the request's prompt is read into that slot's
/// session - the decode windows of the other slots go on between its chunks - then its tokens come as BT lines, one
/// window for every slot decoding, until BDONE).  BSTOP <slot> ends a slot at its next window; STOP the request on the
/// control lines.
struct Serve {
    Engine& E;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop{false};
    std::vector<Slot> slots;
    int n_active = 0;
    std::vector<float> lg;
    // decode windows of the other slots between two chunks of a prompt read: LAMINA_Q36_READ_WINDOWS (default 1; a chunk
    // takes ~0.15 s at 512 tokens, a window ~0.012 s: more windows give the decoding slots more of the time a read takes)
    int read_windows = 1;
    // --spec-lookup: a prompt-lookup drafter per session (made at its first such request); a request makes its
    // history the request's prompt (the common prefix kept), then appends every token it emits
    std::vector<std::unique_ptr<lamina::spec::SuffixDrafter>> lookup;

    explicit Serve(Engine& e) : E(e), slots((size_t) e.n_sess), lookup((size_t) e.n_sess) {
        if (const char* v = std::getenv("LAMINA_Q36_READ_WINDOWS")) read_windows = std::max(0, std::min(64, std::atoi(v)));
    }

    /// BSTOP / BYIELD lines among the queued ones: applied now (a window is a moment away at most).
    void poll_control() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lines.begin(); it != lines.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(it->c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
                it = lines.erase(it);
            } else if (it->rfind("BYIELD", 0) == 0) {   // (a read here does not give way: the server then goes on)
                it = lines.erase(it);
            } else {
                ++it;
            }
        }
    }

    /// --batch-mtp: whether a slot drafts in the batch windows - a greedy one, and on Qwen4 a sampled one with --mtp-sampled
    /// (its verify rows decide with spec_decide, as a request alone's speculative steps do); any other decodes a row a
    /// window.  (Qwen3.6: greedy slots only, as before Qwen4's batch MTP.)
    bool drafting(const Slot& sl) const { return !sl.smp.needs_logits() || (E.m->q4x && E.mtp_sampled); }
    long long mtp_offered = 0, mtp_accepted = 0;   // --batch-mtp: every slot's proposals so far (the summary at the end)
    long long lk_windows = 0, lk_offered = 0, lk_accepted = 0;   // every slot's lookup drafts in windows so far
    /// Slot b's answer ends here (`fin`): BDONE, and with Qwen4's --batch-mtp its tokens and proposals on stderr.
    void slot_end(int b, const char* fin) {
        Slot& sl = slots[(size_t) b];
        const double ms = ms_since(sl.t0);
        serve_print("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms);
        if (E.bmtp && E.m->q4x)
            std::fprintf(stderr, "lamina batch: slot %d: %lld tokens in %.0f ms (%.1f tok/s), MTP proposals accepted %lld of "
                         "%lld (%s)\n", b, (long long) sl.produced, ms, ms > 0 ? 1000.0 * (double) sl.produced / ms : 0.0,
                         sl.accepted, sl.offered, fin);
        if (sl.look)
            std::fprintf(stderr, "lamina batch: slot %d: lookup windows %lld, their drafts accepted %lld of %lld\n", b,
                         sl.lk_windows, sl.lk_accepted, sl.lk_offered);
        {   // LAMINA_Q36_HY_STATS=1 (the window's rows since the last line: every slot's)
            char what[48];
            std::snprintf(what, sizeof what, "slot %d request", b);
            E.hy_stats_line(what);
        }
        sl.active = false;
        E.sess[(size_t) b].active = false;
        --n_active;
    }

    /// One decode window with MTP proposals (--batch-mtp, MTP depth 1): every active slot's next token, and for up to
    /// kVerify - S of the slots that draft (drafting(); in turn) also the proposal its MTP block made: the window verifies
    /// both at once.  A slot whose proposal the window accepts moves two tokens: a greedy slot when the proposal is the
    /// pick of its first row, a sampled one (--mtp-sampled) when spec_decide keeps it.  Every row is the row a window
    /// without proposals computes for that session and cell, and a rejected proposal's row leaves nothing behind: its K / V
    /// and QSA key cells lie past the session's position (the next window's row there overwrites them, and re-pools the
    /// QSA block they end, before anything reads them), and the recurrent and PLE state take the kept rows only
    /// (commit_rows).  So a greedy slot's text is its text without proposals.  The proposals for the next window come right
    /// after it, from the hidden states the window produced (a slot's first one from the state its prompt or its last
    /// window left: hlast; Qwen4's the whole hyper-connection residual).
    int mtp_turn = 0;
    std::vector<float> spec_lg;   // a sampled slot's two verify rows (host)
    void window_mtp() {
        poll_control();
        const size_t RW = (size_t) E.m->res_width();   // a hidden row (Qwen4: the hyper-connection residual)
        std::vector<int> act;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) act.push_back(b);
        const int S = (int) act.size();
        if (S == 0) return;
        // who verifies a proposal this window: the slots that draft, in turn, as many as fit beside one row per slot.  A
        // proposal's row writes the cell after the next one: within the context (both models), on a page of the pool -
        // Qwen4's from the free list only (a proposal never evicts an idle session's cached conversation)
        const int room = Engine::kVerify - S;
        std::vector<char> cand((size_t) S, 0);
        // --spec-lookup-batch: a slot's lookup drafts (empty: none), its rows given out with the MTP proposals'
        std::vector<std::vector<int32_t>> lkd((size_t) S);
        if (!E.lookup_batch) {
            int nc = 0;
            for (int k = 0; k < S && nc < room; ++k) {
                const int i = (mtp_turn + k) % S;
                const int b = act[(size_t) i];
                const int64_t p = E.sess_pos(b);
                if (drafting(slots[(size_t) b]) && p + 2 <= E.ctx && E.reserve(b, p + 2, {}, !E.m->q4x)) { cand[(size_t) i] = 1; ++nc; }
            }
        } else {
            std::vector<int> order;
            for (int k = 0; k < S; ++k) order.push_back((mtp_turn + k) % S);
            for (int i : order) {
                const int b = act[(size_t) i];
                const Slot& sl = slots[(size_t) b];
                if (sl.look && drafting(sl) && !sl.stop)
                    E.lookup_drafts(*lookup[(size_t) b], (int64_t) (sl.max_new - sl.produced), lkd[(size_t) i], is_eos,
                                    E.sess_pos(b));
            }
            E.plan_lookup_rows(order, room, act, lkd, cand, [&](int i) {
                const int b = act[(size_t) i];
                const int64_t p = E.sess_pos(b);
                return drafting(slots[(size_t) b]) && p + 2 <= E.ctx && E.reserve(b, p + 2, {}, !E.m->q4x);
            });
        }
        ++mtp_turn;
        // a candidate without a proposal gets its first one from the state its last row left (a slot verifying lookup
        // drafts needs none this window)
        std::vector<Engine::MtpRow> first;
        std::vector<int> first_of;
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Slot& sl = slots[(size_t) b];
            if (cand[(size_t) i] && !sl.draft_ready && lkd[(size_t) i].empty()) {
                first.push_back({b, sl.x, E.sess_pos(b), E.sess[(size_t) b].hlast});
                first_of.push_back(i);
            }
        }
        if (!first.empty()) {
            std::vector<int32_t> pk;
            E.mtp_rows_all(first, pk);
            for (size_t k = 0; k < first.size(); ++k) {
                Slot& sl = slots[(size_t) act[(size_t) first_of[k]]];
                sl.draft = pk[k];
                sl.draft_ready = true;
            }
        }
        std::vector<Engine::Group> gr((size_t) S);
        std::vector<int> row0((size_t) S);
        int T = 0;
        for (int i = 0; i < S; ++i) {
            const Slot& sl = slots[(size_t) act[(size_t) i]];
            gr[(size_t) i] = {act[(size_t) i], cand[(size_t) i] ? 2 : 1, {sl.x, sl.draft}};
            const std::vector<int32_t>& d = lkd[(size_t) i];
            if (!d.empty()) {   // [x, d1 .. dn]
                gr[(size_t) i].n = 1 + (int) d.size();
                std::copy(d.begin(), d.end(), gr[(size_t) i].tok + 1);
            }
            row0[(size_t) i] = T;
            T += gr[(size_t) i].n;
        }
        E.run_rows(gr.data(), S, true);
        // each slot's tokens of the window, and how many of its rows it keeps
        std::vector<int> keep((size_t) S, 1);
        std::vector<int32_t> last((size_t) S, 0);
        std::vector<char> alive((size_t) S, 0);
        const size_t V = (size_t) E.m->g.n_vocab;
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int n = gr[(size_t) i].n, r0 = row0[(size_t) i];
            const int32_t* fed = gr[(size_t) i].tok;   // the window's tokens of the slot: x, then its proposal or drafts
            const bool lw = !lkd[(size_t) i].empty();  // a lookup window of the slot (n - 1 drafts)
            const int64_t p = E.sess_pos(b);   // the cell of the slot's next token x (the window did not move it)
            int32_t pk[Engine::kVerify] = {};  // the window's tokens: pk[j] after fed[j] (j <= a)
            int a = 0;                         // the drafts accepted (MTP: 1 when the proposal is)
            if (sl.smp.needs_logits()) {
                if (n >= 2) {   // --mtp-sampled: each draft kept with probability p(d), else a draw without it
                    E.host_logits_rows(r0, n, spec_lg);
                    a = spec_decide(spec_lg.data(), n, V, std::vector<int32_t>(fed + 1, fed + n), pk, sl.smp, sl.hist,
                                    sl.rng);
                } else {
                    E.host_logits_row(r0, lg);
                    pk[0] = sample(lg, sl.smp, sl.hist, sl.rng);
                }
            } else {   // greedy: a draft stands while it is the pick of the row before (the token a window without it decodes)
                pk[0] = E.rows_pick[r0];
                while (a < n - 1 && pk[a] == fed[a + 1]) {
                    ++a;
                    pk[a] = E.rows_pick[r0 + a];
                }
            }
            // an accepted draft's row is kept when the answer goes on past it (not after an end of turn, a stop, max_new
            // or the context's end)
            int rows_kept = 1;
            if (!sl.stop)
                for (int j = 1; j <= a; ++j) {
                    if (is_eos(fed[j]) || sl.produced + j + 1 > sl.max_new || p + j + 2 > E.ctx) break;
                    rows_kept = j + 1;
                }
            if (lw) {
                ++sl.lk_windows;
                ++lk_windows;
                sl.lk_offered += n - 1;
                lk_offered += n - 1;
                sl.lk_accepted += a;
                lk_accepted += a;
            } else if (n == 2) {   // (accepted: Qwen4 counts the proposals verified, Qwen3.6 those kept, as before)
                const int got = E.m->q4x ? a : rows_kept == 2 ? 1 : 0;
                ++sl.offered;
                ++mtp_offered;
                sl.accepted += got;
                mtp_accepted += got;
            }
            keep[(size_t) i] = rows_kept;
            bool done = false;
            int y = pk[0];
            for (int j = 0; j < rows_kept; ++j) {
                y = pk[j];
                if (y < 0) {   // no finite logit: the slot ends, and its state is not continued
                    ss.live.clear();
                    ss.imgs.clear();
                    slot_end(b, "nonfinite");
                    std::fprintf(stderr, "lamina batch: slot %d: non-finite logits: the request ends\n", b);
                    done = true;
                    break;
                }
                ss.live.push_back(fed[j]);
                serve_print("BT %d %d\n", b, y);
                ++sl.produced;
                sl.hist.push_back(y);
                if (sl.look) lookup[(size_t) b]->append(y);
                const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                  : p + j + 2 > E.ctx ? "length" : nullptr;
                if (fin) {
                    slot_end(b, fin);
                    if (!E.m->q4x && sl.offered > 0)   // (Qwen3.6: its line as before)
                        std::fprintf(stderr, "lamina batch: slot %d: %lld of %lld MTP proposals accepted\n", b, sl.accepted,
                                     sl.offered);
                    done = true;
                    break;
                }
            }
            last[(size_t) i] = y;
            alive[(size_t) i] = !done;
            if (!done) sl.x = y;
        }
        E.commit_rows(gr.data(), keep.data(), S);
        // the hidden state after each slot's last kept row (the seed of a later first proposal), and the next proposals:
        // the MTP block over the slot's kept rows past x (the accepted proposal's, then the new token's), each seeded by
        // the window's hidden state of the cell before it
        std::vector<Engine::MtpRow> nx;
        std::vector<int> nx_of, nx_last;
        for (int i = 0; i < S; ++i) {
            const int b = act[(size_t) i];
            const int r0 = row0[(size_t) i];
            E.keep_hlast(b, r0 + keep[(size_t) i] - 1);
            Slot& sl = slots[(size_t) b];
            sl.draft_ready = false;
            if (!alive[(size_t) i] || !cand[(size_t) i]) continue;
            const int64_t p_new = E.sess_pos(b);   // commit_rows moved it: the cell of the token the next window feeds
            if (!E.reserve(b, p_new + 1)) continue;   // (the proposal's rows write up to p_new: no page, no proposal)
            const int kk = keep[(size_t) i];        // (kept rows x, then kk - 1 drafts at cells p_new - kk + 1 ..)
            for (int j = 1; j < kk; ++j)
                nx.push_back({b, gr[(size_t) i].tok[j], p_new - kk + j, E.hmain + (size_t) (r0 + j - 1) * RW});
            nx.push_back({b, last[(size_t) i], p_new, E.hmain + (size_t) (r0 + kk - 1) * RW});
            nx_last.push_back((int) nx.size() - 1);
            nx_of.push_back(i);
        }
        if (!nx.empty()) {
            std::vector<int32_t> pk;
            E.mtp_rows_all(nx, pk);   // (more rows than a window holds: in several calls, a slot's rows together)
            for (size_t k = 0; k < nx_last.size(); ++k) {
                Slot& sl = slots[(size_t) act[(size_t) nx_of[k]]];
                sl.draft = pk[(size_t) nx_last[k]];
                sl.draft_ready = true;
            }
        }
    }

    /// The pooled K / V cache: every decoding slot's next cell on a page.  A slot that cannot have one (the pool's pages
    /// all held by decoding slots and the request being read, no idle session left to evict) ends here, as at the end of
    /// its context ("length"; its session keeps what it holds), the first in slot order; its pages may then go to the next.
    void pool_slots() {
        for (int b = 0; b < E.n_sess; ++b) {
            Slot& sl = slots[(size_t) b];
            if (!sl.active || E.reserve(b, E.sess_pos(b) + 1)) continue;
            std::fprintf(stderr, "lamina batch: slot %d: the K/V pool is full (%d cells: no free page, no idle session to "
                         "evict): the answer ends at %lld tokens (%lld cells)\n", b, E.pool_cells, (long long) sl.produced,
                         (long long) E.sess_pos(b));
            slot_end(b, "length");
        }
    }

    /// One decode window over every active slot: one token each.
    void window() {
        poll_control();
        pool_slots();
        if (n_active == 0) return;
        if (E.bmtp && E.mtp_d > 0) {   // proposals need a row to spare and a slot that drafts
            int act = 0, dr = 0;
            for (const Slot& sl : slots)
                if (sl.active) { ++act; dr += drafting(sl) ? 1 : 0; }
            if (dr > 0 && Engine::kVerify - act > 0) { window_mtp(); return; }
        }
        window_plain();
    }

    /// One token of every active slot, no proposals.
    void window_plain() {
        std::vector<Engine::Row> rows;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) rows.push_back({b, slots[(size_t) b].x});
        if (rows.empty()) return;
        E.step_rows(rows.data(), (int) rows.size());
        for (size_t r = 0; r < rows.size(); ++r) {
            const int b = rows[r].slot;
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            if (E.bmtp) E.keep_hlast(b, (int) r);   // (the hidden state a later first proposal starts from)
            sl.draft_ready = false;
            ss.live.push_back(sl.x);
            int y;
            if (sl.smp.needs_logits()) {
                E.host_logits_row((int) r, lg);
                y = sample(lg, sl.smp, sl.hist, sl.rng);
            } else {
                y = E.rows_pick[r];
            }
            serve_print("BT %d %d\n", b, y);
            ++sl.produced;
            sl.hist.push_back(y);
            if (sl.look) lookup[(size_t) b]->append(y);
            const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                              : ss.pos + 1 > E.ctx ? "length" : nullptr;
            if (fin) slot_end(b, fin);
            else sl.x = y;
        }
    }

    /// The length of session ss's held tokens when they are a proper start of `ids` with the same pictures, else 0.
    size_t match_len(const Engine::Sess& ss, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        const size_t L = ss.live.size();
        if (L == 0 || L >= ids.size() || !std::equal(ss.live.begin(), ss.live.end(), ids.begin())) return 0;
        std::vector<ImgKey> in_live;
        for (const ImgKey& k : imgs) {
            if (k.cell + k.n <= (int64_t) L) in_live.push_back(k);
            else if (k.cell < (int64_t) L) return 0;   // the held tokens end inside a picture
        }
        return in_live == ss.imgs ? L : 0;
    }

    /// The session a request alone takes: the one holding the longest start of its prompt, else an empty one, else the
    /// least recently used (never a decoding slot).
    int pick_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        int best = -1, free_empty = -1, lru = -1;
        size_t bl = 0;
        for (int i = 0; i < E.n_sess; ++i) {
            const Engine::Sess& ss = E.sess[(size_t) i];
            if (ss.active) continue;
            const size_t l = match_len(ss, ids, imgs);
            if (l > bl) { bl = l; best = i; }
            if (ss.live.empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.used < E.sess[(size_t) lru].used) lru = i;
        }
        return best >= 0 ? best : free_empty >= 0 ? free_empty : lru;
    }

    void request(const std::string& line) {
        const bool adm = line[0] == 'B';
        const bool geni = line.rfind(adm ? "BGENI " : "GENI ", 0) == 0;
        if (!adm && !geni && line.rfind("GEN ", 0) != 0) {
            serve_print("ERR expected: GEN <max_new> [key=value ...] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
            return;
        }
        char* p = const_cast<char*>(line.c_str()) + (adm ? (geni ? 6 : 5) : (geni ? 5 : 4));
        int slot = -1;
        if (adm) {
            char* e1 = nullptr;
            const long b = std::strtol(p, &e1, 10);
            p = e1;
            slot = (int) b;
            if (e1 == line.c_str() || b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || E.n_sess < 2) {
                serve_print("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", E.n_sess < 2 ? 0 : E.n_sess);
                return;
            }
        }
        const long long max_new = std::strtoll(p, &p, 10);
        Sampling smp;
        std::vector<uint64_t> img_keys;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t) (p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) { p = const_cast<char*>(st0); break; }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtof(v, nullptr);
            else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);
            else if (key == "top_k") smp.top_k = std::atoi(v);
            else if (key == "min_p") smp.min_p = std::strtof(v, nullptr);
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);
            else if (key == "penalty_repeat") smp.repeat = std::strtof(v, nullptr);
            else if (key == "penalty_freq") smp.freq = std::strtof(v, nullptr);
            else if (key == "penalty_present") smp.present = std::strtof(v, nullptr);
            else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);
            else if (key == "img_keys") {
                const char* q = v;
                img_keys.clear();
                while (*q) {
                    char* qe = nullptr;
                    const unsigned long long x = std::strtoull(q, &qe, 16);
                    if (qe == q) { img_keys.clear(); break; }
                    img_keys.push_back((uint64_t) x);
                    q = *qe == ',' ? qe + 1 : qe;
                    if (*qe != ',' && *qe != '\0') { img_keys.clear(); break; }
                }
            }
        }
        std::string emb;
        if (geni) {
            while (*p == ' ') ++p;
            const char* e = p;
            while (*e && *e != ' ') ++e;
            emb.assign(p, (size_t) (e - p));
            p = const_cast<char*>(e);
        }
        const std::vector<int32_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty() || (geni && emb.empty())) {
            serve_print("ERR bad request: max_new or the ids\n");
            return;
        }
        if (geni && !E.vision) {
            serve_print("ERR this engine was started without --vision\n");
            return;
        }
        if ((int64_t) ids.size() > E.ctx || max_new > (long long) E.ctx - (long long) ids.size()) {
            serve_print("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%d)\n", ids.size(), max_new, E.ctx);
            return;
        }
        bool bad = false;
        for (int32_t t : ids) bad |= t < 0 || t >= (int32_t) E.m->g.n_vocab;
        if (bad) { serve_print("ERR a token id is outside the vocabulary\n"); return; }
        ImgReq ir;
        if (geni) {
            const std::string ve = build_images(emb, ids, E.m->g.n_embd, img_keys, ir);
            if (!ve.empty()) { serve_print("ERR %s\n", ve.c_str()); return; }
        }
        stop.store(false);
        // ---- the session: the held state continues when the request extends it (the recurrent state cannot step back)
        const int s = adm ? slot : pick_session(ids, ir.imgs);
        if (s < 0) {   // every session decodes in a slot: a request alone has none to run in
            serve_print("ERR every session is busy (batch slots decoding)\n");
            return;
        }
        Engine::Sess& ss = E.sess[(size_t) s];
        // the request's session is its own while it runs here: its pages are never evicted for another session's
        struct HoldGuard {
            Engine::Sess& x;
            ~HoldGuard() { x.hold = false; }
        } hold_guard{ss};
        ss.hold = true;
        // the pooled K / V cache: the prompt's cells must fit on the session's own pages, the free ones and those of idle
        // sessions it may evict (not the decoding slots'), else the request is refused before anything changes
        const int pg_need = Engine::pages_of((int64_t) ids.size()), pg_room = E.pool_room(s);
        if (pg_need > pg_room) {
            std::fprintf(stderr, "lamina serve: session %d: the K/V pool has no room for a prompt of %zu tokens (%d pages; %d "
                         "free or idle of %d): refused\n", s, ids.size(), pg_need, pg_room, E.pool_pages);
            serve_print("ERR the K/V pool has no room for this prompt (%zu tokens): %d of its %d cells are free or idle, the "
                        "decoding slots hold the rest (--kv-pool-cells)\n", ids.size(), pg_room * Engine::kPage,
                        E.pool_cells);
            return;
        }
        size_t reuse = match_len(ss, ids, ir.imgs);
        if (adm) {   // another session holding more of this prompt (the conversation was read alone): copy its state
            int src = -1;
            size_t best = reuse;
            for (int i = 0; i < E.n_sess; ++i) {
                if (i == s || E.sess[(size_t) i].active) continue;
                const size_t l = match_len(E.sess[(size_t) i], ids, ir.imgs);
                if (l > best) { best = l; src = i; }
            }
            if (src >= 0) {
                if (E.copy_session(src, s)) reuse = best;
                else std::fprintf(stderr, "lamina batch: slot %d: no room in the K/V pool to copy session %d's conversation: "
                                  "the prompt is read in its own session\n", s, src);
            }
        }
        E.select(s);
        if (reuse == 0) {
            E.reset();
            ss.live.clear();
            ss.imgs.clear();
        }
        if (!E.reserve(s, (int64_t) ids.size())) {   // (the room was there above: not expected)
            ss.live.clear();
            ss.imgs.clear();
            serve_print("ERR the K/V pool has no room for this prompt (%zu tokens) (--kv-pool-cells)\n", ids.size());
            return;
        }
        if (geni) E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) ids.size(), ir.delta);
        else E.clear_images();
        const auto t0 = Clock::now();
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        bool cancelled = false;
        E.group_yield = n_active > 0;   // while other slots decode, prompt chunks one at a time (their windows between)
        const int64_t got = E.process(ids.data() + reuse, fresh, [&](int64_t done) -> bool {
            serve_print("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) fresh, ms_since(t0),
                        (double) done / std::max(1e-9, ms_since(t0) / 1000.0));
            if (n_active > 0 && done < fresh) {
                poll_control();
                // the slots decoding go on between a read's chunks (the last chunk's
                for (int w = 0; w < read_windows && n_active > 0; ++w) window();   // logits must stay for the first token)
            } else {
                poll_control();
            }
            E.group_yield = n_active > 0;
            if (stop.load() && done < fresh) { cancelled = true; return false; }
            return true;
        });
        E.group_yield = false;
        ss.live.insert(ss.live.end(), ids.begin() + (long) reuse, ids.begin() + (long) reuse + (long) got);
        ss.imgs.clear();
        bool cut = false;
        for (const ImgKey& k : ir.imgs) {
            if (k.cell + k.n <= (int64_t) ss.live.size()) ss.imgs.push_back(k);
            else if (k.cell < (int64_t) ss.live.size()) cut = true;
        }
        if (cancelled && cut) {   // stopped inside a picture: the state cannot be continued, the next read starts over
            ss.live.clear();
            ss.imgs.clear();
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        const double prompt_ms = ms_since(t0);
        if (cancelled) {
            serve_print("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms, reuse, (long long) got);
            if (adm) serve_print("BADM %d 0\n", slot);
            return;
        }
        std::mt19937_64 rng(smp.seed);
        std::vector<int32_t> hist = ids;
        const auto d0 = Clock::now();
        long long produced = 0, offered = 0, accepted = 0;
        const char* finish = "length";
        // greedy requests alone with the MTP block: speculative steps of mtp_d drafts (verified, so the text is the greedy
        // text); sampled ones too with --mtp-sampled (spec_decide: the same distribution, other draws); requests beside
        // others one token at a time
        const bool spec = E.mtp_d > 0 && !adm && (!smp.needs_logits() || E.mtp_sampled);
        // --spec-lookup: lookup windows for the same requests (sampled ones with --mtp-sampled: spec_decide)
        const bool look = E.spec_lookup > 0 && !adm && (!smp.needs_logits() || E.mtp_sampled);
        lamina::spec::SuffixDrafter* dk = nullptr;
        if (look) {
            std::unique_ptr<lamina::spec::SuffixDrafter>& d = lookup[(size_t) s];
            if (!d) d = std::make_unique<lamina::spec::SuffixDrafter>(E.spec_lookup, 32, (size_t) std::min<int64_t>(E.ctx, 1 << 19));
            d->assign(ids.data(), ids.size());
            dk = d.get();
        }
        long long lk_windows = 0, lk_offered = 0, lk_accepted = 0;
        std::vector<int32_t> lk;
        Engine::SpecDecide decide;
        if ((spec || look) && smp.needs_logits())
            decide = [&](const float* rows, int T, const std::vector<int32_t>& dr, int32_t* pk) {
                return spec_decide(rows, T, (size_t) E.m->g.n_vocab, dr, pk, smp, hist, rng);
            };
        bool decided = false;   // nx came out of a speculative step (sampled requests: no new draw for it)
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        int nx = smp.needs_logits() ? -1 : E.greedy();
        if (adm) {
            if (smp.needs_logits()) {
                E.host_logits(lg);
                nx = sample(lg, smp, hist, rng);
            }
            if (nx < 0) {   // no finite logit: the slot is not taken, and its state is not continued
                ss.live.clear();
                ss.imgs.clear();
                std::fprintf(stderr, "lamina batch: slot %d: non-finite logits after the prompt: the request ends\n", slot);
                serve_print("DONE 0 %zu %.1f %.1f nonfinite 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms,
                            ms_since(d0), reuse, (long long) fresh);
                serve_print("BADM %d 0\n", slot);
                return;
            }
            serve_print("T %d\n", nx);
            ++produced;
            hist.push_back(nx);
            const char* fin = is_eos(nx) ? "stop" : stop.load() ? "cancel" : max_new <= 1 ? "length"
                              : E.pos + 1 > E.ctx ? "length" : nullptr;
            const bool cont = fin == nullptr;
            serve_print("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                        ms_since(d0), cont ? "length" : fin, reuse, (long long) fresh);
            if (cont) {
                Slot& sl = slots[(size_t) slot];
                sl = Slot{};
                sl.active = true;
                sl.x = nx;
                sl.produced = 1;
                sl.max_new = max_new;
                sl.smp = smp;
                sl.rng = rng;
                sl.hist = hist;
                sl.t0 = Clock::now();
                if (E.lookup_batch && drafting(sl)) {   // the drafter's history, the prompt and the first token
                    std::unique_ptr<lamina::spec::SuffixDrafter>& d = lookup[(size_t) slot];
                    if (!d) d = std::make_unique<lamina::spec::SuffixDrafter>(E.spec_lookup, 32, (size_t) std::min<int64_t>(E.ctx, 1 << 19));
                    d->assign(ids.data(), ids.size());
                    d->append(nx);
                    sl.look = true;
                }
                ss.active = true;
                ++n_active;
            }
            serve_print("BADM %d %d\n", slot, cont ? 1 : 0);
            std::fprintf(stderr, "lamina batch: slot %d takes a prompt of %zu tokens = %zu reused + %lld read in %.0f ms (%.1f "
                         "tok/s)%s\n", slot, ids.size(), reuse, (long long) fresh, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, cont ? "" : ", done at once");
            return;
        }
        for (;;) {
            if (smp.needs_logits() && !decided) {
                E.host_logits(lg);
                nx = sample(lg, smp, hist, rng);
            }
            decided = false;
            auto emit = [&](int t) {   // false: the answer ends here
                if (t < 0) { finish = "nonfinite"; return false; }   // no finite logit: nothing of the row goes out
                serve_print("T %d\n", t);
                ++produced;
                hist.push_back(t);
                if (dk != nullptr) dk->append(t);
                if (is_eos(t)) { finish = "stop"; return false; }
                if (produced >= max_new) return false;
                if (stop.load()) { finish = "cancel"; return false; }
                return true;
            };
            if (!emit(nx)) break;
            if (n_active > 0) window();
            // a lookup window when the history offers one, its cells on the pages the session has or gets from the
            // free list (a draft never evicts another session's conversation): shorter when they run out, MTP's step or a
            // plain one below it
            lk.clear();
            if (dk != nullptr && n_active == 0) {
                E.lookup_drafts(*dk, (int64_t) max_new - produced, lk, is_eos);
                while (!lk.empty() && !E.reserve(s, E.pos + (int64_t) lk.size() + 1, {}, false)) lk.pop_back();
                if ((int) lk.size() < E.spec_lookup_min) lk.clear();
            }
            const bool lw = !lk.empty();
            // (the pooled K / V cache: a speculative step writes up to mtp_d cells past x, a plain step x's; the request
            // ends as at its context's end when the pool has no page for x)
            if (n_active == 0 && (lw || (spec && E.pos + E.mtp_d + 1 <= E.ctx && E.reserve(s, E.pos + E.mtp_d + 1)))) {
                const int a = E.spec_step(nx, fix, lw ? (int) lk.size() : E.mtp_d, drafts, picks, &stop,
                                          decide ? &decide : nullptr, lw ? &lk : nullptr);
                offered += (long long) drafts.size();   // the drafts made (--spec-min-p can end them early)
                accepted += a;
                if (lw) {
                    ++lk_windows;
                    lk_offered += (long long) drafts.size();
                    lk_accepted += a;
                }
                // the state now holds x and every accepted draft, whether or not the answer ends inside them (an end of
                // answer, max_new): the held tokens say so, so a later request that continues this conversation matches them
                // (a prompt that has the same tokens next reuses the state, any other reads from the start) and never reads
                // a token twice
                ss.live.push_back(nx);
                for (int i = 0; i < a; ++i) ss.live.push_back(drafts[(size_t) i]);
                fix.assign(drafts.begin(), drafts.begin() + a);
                bool ended = false;
                for (int i = 0; i < a && !ended; ++i)
                    if (!emit(drafts[(size_t) i])) ended = true;
                if (ended) break;
                nx = picks[a];
                decided = true;
                continue;
            }
            if (E.pos + 1 > E.ctx) break;
            if (!E.reserve(s, E.pos + 1)) {
                std::fprintf(stderr, "lamina serve: session %d: the K/V pool is full (%d cells: no free page, no idle session "
                             "to evict): the answer ends at %lld tokens (%lld cells)\n", s, E.pool_cells, produced,
                             (long long) E.pos);
                break;   // finish: "length"
            }
            const int32_t one = nx;
            E.process(&one, 1, [](int64_t) {});
            ss.live.push_back(nx);
            fix.clear();
            if (!smp.needs_logits()) nx = E.greedy();
        }
        if (std::strcmp(finish, "nonfinite") == 0) {   // the state holds the non-finite rows: not continued
            ss.live.clear();
            ss.imgs.clear();
            std::fprintf(stderr, "lamina serve: non-finite logits: the request ends, and the next one reads its prompt from "
                         "the start\n");
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        const double decode_ms = ms_since(d0);
        serve_print("DONE %lld %zu %.1f %.1f %s %lld %lld %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                    decode_ms, finish, accepted, offered, reuse, (long long) fresh);
        std::fprintf(stderr, "lamina serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), "
                     "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld (%s)\n", s, ids.size(), reuse,
                     (long long) fresh, prompt_ms, prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, produced,
                     decode_ms, decode_ms > 0 ? 1000.0 * (double) produced / decode_ms : 0.0, accepted, offered, finish);
        if (look)
            std::fprintf(stderr, "lamina serve: session %d: lookup windows %lld, their drafts accepted %lld of %lld\n", s,
                         lk_windows, lk_accepted, lk_offered);
        E.hy_stats_line("request");   // LAMINA_Q36_HY_STATS=1
    }

    int run() {
        if (E.n_sess > 1) serve_print("INFO batch_slots=%d slot_cache=1\n", E.n_sess);
        serve_print("READY %d stop\n", E.ctx);
        const lamina::program::ServeIo& io = lamina::program::serve_io();
        std::thread reader([&] {
            std::string l;
            while (io.read_line(l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop.store(true); continue; }
                std::lock_guard<std::mutex> lk(mu);
                lines.push_back(l);
                cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        });
        lamina::program::ReaderEnd reader_end{reader, io};
        for (;;) {
            std::string line;
            bool have = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (n_active == 0) cv.wait(lk, [&] { return eof || !lines.empty(); });
                if (!lines.empty()) {
                    line = lines.front();
                    lines.pop_front();
                    have = true;
                } else if (n_active == 0) {
                    if (E.bmtp && E.m->q4x)
                        std::fprintf(stderr, "lamina batch: MTP proposals of every slot: %lld of %lld accepted (%.0f%%)\n",
                                     mtp_accepted, mtp_offered, mtp_offered ? 100.0 * mtp_accepted / mtp_offered : 0.0);
                    if (E.lookup_batch)
                        std::fprintf(stderr, "lamina batch: lookup drafts in windows of every slot: %lld windows, %lld of %lld "
                                     "accepted, %lld cut for want of a free page\n", lk_windows, lk_accepted, lk_offered,
                                     E.lk_page_cut);
                    return 0;
                }
            }
            if (!have) { window(); continue; }
            if (line.empty()) continue;
            if (line.rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(line.c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            } else if (line.rfind("BYIELD", 0) == 0) {
                // (a read that has ended)
            } else if (line.rfind("GEN", 0) == 0 || line.rfind("BGEN", 0) == 0) {
                request(line);
            } else if (line == "QUIT") {   // as the input's end: the running requests finish (STOP ends them first)
                std::lock_guard<std::mutex> lk(mu);
                eof = true;
                lines.clear();
            } else {
                serve_print("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
            }
            if (n_active > 0) window();
        }
    }
};

int serve(Engine& E) {
    Serve sv(E);
    return sv.run();
}

}  // namespace

static int run_engine(int argc, char** argv) {
    std::string model, tokens, force, dump_full, emb_file, kv = "fp16", rows_items;
    int ctx = 32768, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, mtp_d = 0, cpu_threads = 0, hybrid_rows = 128;
    double expert_vram = -1.0;
    bool warm = true;
    int expert_slots = 0, batch = 0, draft_vocab = -1, prompt_group = -1;
    std::string expert_profile, expert_profile_save;
    int64_t kv_pool = 0;   // --kv-pool-cells: the pooled K / V cache's cells (0: every session at the full context)
    float spec_min_p = 0.f;
    bool mtp_sampled = false;
    int spec_lookup = 0, spec_lookup_min = -1, spec_lookup_max = 7;   // -1: mtp_d + 1
    bool spec_lookup_batch = false;                                   // --spec-lookup-batch
    std::vector<int> stage_gpus, layer_split;   // the layer split: the GPUs (the first the main one) and their layer counts
    auto int_list = [](const std::string& v) {
        std::vector<int> out;
        for (size_t i = 0; i < v.size();) {
            const size_t j = v.find(',', i);
            out.push_back(std::atoi(v.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str()));
            if (j == std::string::npos) break;
            i = j + 1;
        }
        return out;
    };
    bool serve_mode = false, graph = true, vision = false, batch_mtp = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "lamina: %s needs a value\n", a.c_str()); throw Fatal{2}; }
            return argv[++i];
        };
        // lamina's names where they mean the same thing (the family switch passes lamina's command line on)
        if (a == "--model" || a == "--native") model = next();
        else if (a == "--max-new") n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") graph = false;
        else if (a == "--pool-workers") cpu_threads = std::atoi(next().c_str());
        else if (a == "--gpu") (void) next();   // applied by lamina before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--greedy") {}            // --tokens decodes greedily here anyway
        else if (a == "--serve") serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--chunk" || a == "--prefill") { const std::string v = next(); chunk = v == "auto" ? 0 : std::atoi(v.c_str()); }
        else if (a == "--tokens") tokens = next();
        else if (a == "--tokens-file") {   // the prompt's ids in a file (commas or whitespace): past a command line's length
            const std::string path = next();
            FILE* f = std::fopen(path.c_str(), "rb");
            if (f == nullptr) { std::fprintf(stderr, "lamina: cannot read %s\n", path.c_str()); return 2; }
            char buf[65536];
            tokens.clear();
            for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) tokens.append(buf, n);
            std::fclose(f);
        }
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--force") force = next();
        else if (a == "--emb") emb_file = next();   // --tokens with pictures: a lamina-vision file (the ids carry <|image_pad|> runs)
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--bench-pp") bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") bench_tg = std::atoi(next().c_str());
        else if (a == "--no-graph") graph = false;
        else if (a == "--no-warmup") warm = false;
        else if (a == "--mtp") {
            // a number of drafts; Flash-Next's "--mtp <draft layer dir>" means nothing for this family
            const std::string v = next();
            if (!v.empty() && std::isdigit((unsigned char) v[0])) mtp_d = std::atoi(v.c_str());
            else std::fprintf(stderr, "lamina: ignoring --mtp %s (this family's MTP is the GGUF's own block: --mtp N "
                                      "drafts)\n", v.c_str());
        }
        else if (a == "--draft-vocab") draft_vocab = std::atoi(next().c_str());   // the MTP drafts pick among the first N token ids
        else if (a == "--kv") kv = next();                                        // the K / V cache's format: fp16 or q8_0
        else if (a == "--mtp-sampled") mtp_sampled = true;
        else if (a == "--rows-items") rows_items = next();   // a batch-rows check: one line a session (see below)   // sampled requests draft too (spec_decide)
        else if (a == "--spec-min-p") spec_min_p = (float) std::atof(next().c_str());   // drafts while this sure (0: --mtp of them)
        else if (a == "--spec-lookup") spec_lookup = std::atoi(next().c_str());           // lookup drafts on a match of N+
        else if (a == "--spec-lookup-min") spec_lookup_min = std::atoi(next().c_str());   // ... taken when they are K or more
        else if (a == "--spec-lookup-max") spec_lookup_max = std::atoi(next().c_str());   // ... at most M a window (1 .. 7)
        else if (a == "--spec-lookup-batch") spec_lookup_batch = true;                   // ... in batch windows too
        else if (a == "--vision") vision = true;                                  // pictures (GENI): the encoder is lamina-vision's
        else if (a == "--batch" || a == "--slots") batch = std::atoi(next().c_str());   // sessions decoding together
        else if (a == "--kv-pool-cells") kv_pool = std::atoll(next().c_str());           // the sessions' shared K / V cells
        else if (a == "--batch-mtp") batch_mtp = true;                                  // ... each verifying an MTP proposal
        else if (a == "--expert-vram") expert_vram = std::atof(next().c_str());   // GiB for the routed experts
        else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
        else if (a == "--expert-slots") expert_slots = std::atoi(next().c_str());
        else if (a == "--stage-gpus") stage_gpus = int_list(next());     // CUDA ordinals: the family switch's --second-gpu
        else if (a == "--layer-split") layer_split = int_list(next());   // a layer count per GPU (default: fill the first)
        else if (a == "--hybrid-rows") hybrid_rows = std::atoi(next().c_str());
        else if (a == "--prompt-group") prompt_group = std::atoi(next().c_str());   // layer-major prompt groups (tokens)
        else if (a == "--expert-profile") expert_profile = next();             // the slots' starting experts (STRP)
        else if (a == "--expert-profile-save") expert_profile_save = next();   // the run's routing as a profile, at exit
        else if (a.rfind("--control-vector", 0) == 0 || a.rfind("--cvec-", 0) == 0) {   // not a skip: it steers
            std::fprintf(stderr, "lamina: %s: control vectors run on Qwen3.8-Flash-Next's engine only\n", a.c_str());
            return 2;
        } else if (serve_mode && a.rfind("--", 0) == 0) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said and skipped
            // (with its value), not fatal
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "lamina: ignoring %s%s%s (not an option of this engine)\n", a.c_str(),
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr,
                         "usage: lamina-q36 --model GGUF [--max-context 32768] [--chunk 512] [--no-graph] "
                         "[--batch N] [--kv-pool-cells N] [--prompt-group N] [--mtp N] [--spec-lookup N] [--spec-lookup-batch]\n"
                         "       (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N "
                         "--bench-tg N)\n");
            return 2;
        }
    }
    if (model.empty()) { std::fprintf(stderr, "lamina: --model is required\n"); return 2; }
#if !defined(_WIN32)
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);   // every kernel loaded with the context, not in the first prompt
#else
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#endif
    if (mtp_d < 0 || mtp_d > 7) { std::fprintf(stderr, "lamina: --mtp takes 0 .. 7 drafts\n"); return 2; }
    if (spec_lookup < 0 || spec_lookup > 256 || spec_lookup_max < 1 || spec_lookup_max > 7 || spec_lookup_min > 7) {
        std::fprintf(stderr, "lamina: --spec-lookup takes 0 (off) or a match length of 3 .. 256 tokens, --spec-lookup-min "
                             "and --spec-lookup-max 1 .. 7 drafts\n");
        return 2;
    }
    if (spec_lookup > 0 && spec_lookup < 3) spec_lookup = 3;   // (SuffixDrafter's index: trigrams)
    if (chunk < 0 || chunk > 4096 || ctx < 256) { std::fprintf(stderr, "lamina: bad --chunk / --max-context\n"); return 2; }
    if (stage_gpus.empty()) {
        int cur = 0;
        CK(cudaGetDevice(&cur));
        stage_gpus.push_back(cur);
    }
    if (stage_gpus.size() > 1 && batch > 1) {
        std::fprintf(stderr, "lamina: the batch slots (\"parallel\" / --batch) run on one GPU: drop --second-gpu or "
                     "--batch\n");
        return 2;
    }
    if (kv != "fp16" && kv != "q8_0") {
        std::fprintf(stderr, "lamina: --kv takes fp16 or q8_0 on this path\n");
        return 2;
    }
    if (kv_pool < 0) {
        std::fprintf(stderr, "lamina: --kv-pool-cells takes a number of cells (0: every session at the full context)\n");
        return 2;
    }
    Model m;
    m.kv_q8 = kv == "q8_0";
    std::string err;
    try {
        if (!load(model, m, err, mtp_d > 0, stage_gpus, layer_split, ctx, chunk > 0 ? chunk : 2048)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lamina: %s\n", e.what());
        return 1;
    }
    if (m.q4x) {   // Qwen4 on this path
        // batch slots (--batch N, one GPU): the sessions' QSA key caches and PLE histories through batch rows.  Their
        // batch windows verify MTP proposals (depth 1) only with --batch-mtp or LAMINA_BATCH_MTP=1 (opt-in; Serve::
        // window_mtp, Engine::mtp_rows' graph_mtp rows); without it a slot drafts with --mtp only while it decodes alone.
        // MTP drafts from the file's own block (graph_mtp), with --mtp N
        // dense attention is Qwen4's QSA while every visible block is selected: top_k / block blocks plus the incomplete
        // tail, i.e. top_k + block - 1 cells; past that the QSA indexer selects (m.qsa, set by load()).  The selection keeps
        // a row's block scores in shared memory (global scratch rows past ~98K cells), 262,144 cells at most.  LAMINA_Q4X_QSA=0: no indexer, the context capped at
        // the dense-exact bound (A/B); LAMINA_Q4X_DENSE_LONG=1: dense attention past it (an experiment, not the model).
        const int dense = (int) (m.g.idx_top_k + m.g.idx_block - 1);
        std::fprintf(stderr, "lamina: Qwen4-35B-A3B: hyper-connections x%d (low rank %d), PLE on layer %d, %s\n", q4x::kHc,
                     m.hc_lr, m.ple_layer, m.qsa ? "QSA sparse attention (top 2,048 cells by the indexer)"
                                                 : "dense attention (equal to QSA up to the dense-exact bound)");
        const char* longer = std::getenv("LAMINA_Q4X_DENSE_LONG");
        if (!m.qsa && ctx > dense && !(longer && std::string(longer) == "1")) {
            std::fprintf(stderr, "lamina: Qwen4-35B-A3B: context %d capped at %d cells (LAMINA_Q4X_QSA=0)\n", ctx, dense);
            ctx = dense;
        }
        if (m.qsa && ctx > 262144) {
            std::fprintf(stderr, "lamina: Qwen4-35B-A3B: context %d capped at 262144 cells\n", ctx);
            ctx = 262144;
        }
    }
    // a stage per GPU, chained; stage 0 drives them
    std::vector<std::unique_ptr<Engine>> stages;
    for (size_t i = 0; i < m.stage_dev.size(); ++i) stages.push_back(std::make_unique<Engine>());
    for (size_t i = 0; i < stages.size(); ++i) {
        Engine& S = *stages[i];
        S.dev = m.stage_dev[i];
        S.l0 = i == 0 ? 0 : m.stage_end[i - 1];
        S.l1 = m.stage_end[i];
        S.split = stages.size() > 1;
        S.nxt = i + 1 < stages.size() ? stages[i + 1].get() : nullptr;
        S.lst = stages.back().get();
        S.use_graph = graph;
    }
    Engine& E = *stages[0];
    if (E.split) {
        std::string where;
        for (size_t i = 0; i < stages.size(); ++i)
            where += std::string(i ? ", " : "") + "layers " + std::to_string(stages[i]->l0) + "-" + std::to_string(stages[i]->l1 - 1) +
                     " on GPU " + std::to_string(stages[i]->dev);
        std::fprintf(stderr, "lamina: the layer split: %s (the head and the MTP block on the last)\n", where.c_str());
        if (chunk == 0) chunk = 2048;   // every expert in VRAM: MMQ's rows at a 2048-token chunk
    }
    if (chunk == 0) {
        // auto: the largest chunk (4096 .. 1024) that fits beside every expert in VRAM; 2048 when they will not all fit (a prompt chunk streams every layer's
        // experts over PCIe once, so a bigger chunk pays that once for more tokens)
        size_t fr = 0, tot = 0, experts = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        for (const Layer& L : m.layers) experts += L.stride * (size_t) m.g.n_expert;
        // the engine's buffers at 512 (~1.1 GiB on gfx1201 at 8K, less the scores buffer's shrink) + the small reserve, and
        // what the sessions' K / V take past 8K cells: per cell a session's K / V and the decode attention's partials
        const double GiB = (double) (1ull << 30);
        const int ns = std::max(1, batch);
        int kv_layers = m.has_mtp ? 1 : 0;   // the attention layers' K / V and the MTP block's
        for (const Layer& L : m.layers) kv_layers += L.attn ? 1 : 0;
        const double kv_one = (double) kv_layers * (double) m.g.n_head_kv * (double) m.kv_row() * 2.0, kv_shared = 512.0;
        // (the sessions' K / V: the pooled cache's cells, --kv-pool-cells or every session at the full context)
        const double kv_cells = (double) Engine::pool_pages_for(kv_pool, ctx, std::min(ns, (int) Engine::kVerify)) *
                                Engine::kPage;
        const double sess_extra = std::max(0.0, kv_cells * kv_one + (double) ctx * kv_shared - 8192.0 * (kv_one + kv_shared));
        const double want = (double) experts + 1.1 * GiB + sess_extra;
        const bool fits = expert_slots <= 0 && (expert_vram < 0 ? want <= (double) fr
                                                               : (double) experts <= expert_vram * GiB);
        chunk = fits ? 512 : 2048;
        if (fits && expert_vram < 0) {
            // a bigger prompt chunk feeds the MMQ expert kernels more rows per expert (R9700, UD-Q4_K_XL, pp4096: 512 3390, 1024
            // 4495, 2048 5353, 4096 5750 tok/s): the largest that fits beside the experts.  Its buffers grow by about 0.5 MiB per
            // token (measured 0.47: 1.66 GiB more at 4096 than at 512), the sessions' K / V caches by 50 KB per cell and session.
            // With several slots a long prompt would hold the other slots' windows for a whole chunk: 1024 at most there.
            // (measured on a 32 GB R9700 at 8192 cells, 512 chunk: 1.77 GiB of buffers + K / V; the free room after init must still hold
            // every expert and the 0.77 GiB reserve, or place_experts goes hybrid)
            const int cap = ns > 1 ? 1024 : 4096;
            for (int c : {4096, 2048, 1024})
                if (c <= cap && (double) experts + 2.75 * GiB + (double) (c - 512) * 0.5 * 1048576.0 + sess_extra <= (double) fr) {
                    chunk = c;
                    break;
                }
        } else if (!fits) {
            // the hybrid mode: 2048 (a chunk streams every layer's experts over PCIe once); a small card, where the chunk's buffers
            // would take the slots' room, falls back to less
            const double fr_gib = (double) fr / GiB;
            chunk = fr_gib >= 7.5 ? 2048 : fr_gib >= 5.5 ? 1024 : 512;
        }
        if (const char* cv = std::getenv("LAMINA_Q36_CHUNK")) chunk = std::max(256, std::min(4096, std::atoi(cv)));   // force a chunk (512: the old default)
        if (std::getenv("LAMINA_Q36_PLACE_DEBUG"))
            std::fprintf(stderr, "lamina: chunk rule: free %.2f GiB, main experts %.2f GiB, chunk %d\n",
                         fr / 1073741824.0, experts / 1073741824.0, chunk);
    }
    // layer-major prompt groups of N tokens (opt-in; --prompt-group N, else LAMINA_Q36_PROMPT_GROUP=N; 0: off)
    if (prompt_group < 0) {
        const char* pgv = std::getenv("LAMINA_Q36_PROMPT_GROUP");
        prompt_group = pgv != nullptr ? std::max(0, std::atoi(pgv)) : 0;
    }
    // --expert-profile: tools/make_profile.py's STRP format at n_layers + 1 (the MTP block as the last layer)
    std::vector<std::pair<int32_t, int32_t>> prof_ranked;
    if (!expert_profile.empty() && m.moe) {
        int64_t prof_slots = 0;
        if (!lamina::core::read_expert_profile(expert_profile, (int64_t) m.layers.size() + 1, m.g.n_expert, prof_ranked,
                                               prof_slots, err)) {
            std::fprintf(stderr, "lamina: --expert-profile: %s\n", err.c_str());
            return 2;
        }
        std::fprintf(stderr, "lamina: expert profile %s: %zu ranked (layer, expert) pairs, %zu x %lld\n",
                     expert_profile.c_str(), prof_ranked.size(), m.layers.size() + 1, (long long) m.g.n_expert);
    }
    for (auto& S : stages) {
        S->kv_pool_want = kv_pool;
        S->group_tokens = prompt_group;
        S->init(m, ctx, chunk, batch, vision);
        S->prof_ranked = prof_ranked;
        if (!place_experts(m, *S, expert_vram, cpu_threads, hybrid_rows, expert_slots, serve_mode, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        S->rb_init();
        S->prof_save = m.hybrid ? expert_profile_save : std::string();
        if (E.split && m.hybrid) {
            std::fprintf(stderr, "lamina: the layers of GPU %d do not fit its VRAM beside their K / V: --layer-split moves "
                         "layers, a shorter --max-context frees VRAM\n", S->dev);
            return 1;
        }
    }
    if (!m.hybrid && (!expert_profile.empty() || !expert_profile_save.empty()))
        std::fprintf(stderr, "lamina: --expert-profile / --expert-profile-save ignored: every routed expert in VRAM\n");
    if (prompt_group > 0 && !E.group_said)
        std::fprintf(stderr, "lamina: --prompt-group %d ignored: every routed expert in VRAM (no streamed prompt path)\n",
                     prompt_group);
    // every tensor is in VRAM or the pinned arena: the file's mapping goes (its pages stay in the OS's file cache, out
    // of the process's working set)
    m.mtp.src_g = m.mtp.src_u = m.mtp.src_d = nullptr;
    for (Layer& L : m.layers) L.src_g = L.src_u = L.src_d = nullptr;
    m.file.reset();
    E.on();
    struct Report {
        Engine& E;
        ~Report() {
            if (E.verify_k) std::fprintf(stderr, "lamina-q36 VERIFY: %lld comparisons, %lld mismatches\n", E.v_calls, E.v_bad);
            if (E.verify_k)
                for (const auto& kv : E.v_by)
                    std::fprintf(stderr, "lamina-q36 VERIFY   %s: %lld mismatches\n", kv.first.c_str(), kv.second);
            if (!E.m->hybrid) return;
            E.hy_stats_table();   // LAMINA_Q36_HY_STATS=1
            if (!E.prof_save.empty()) {   // --expert-profile-save, at QUIT / the run's end
                std::string perr;
                if (!E.save_profile(perr)) std::fprintf(stderr, "lamina: --expert-profile-save: %s\n", perr.c_str());
            }
            const long long n = E.hy_cpu + E.hy_gpu;
            std::fprintf(stderr, "lamina: hybrid experts: %lld of %lld batch entries on the GPU (%.1f%%), %lld on the "
                         "CPU pool in %.0f ms, %lld slot replacements\n", E.hy_gpu, n, n ? 100.0 * E.hy_gpu / n : 0.0,
                         E.hy_cpu, E.hy_cpu_ms, E.hy_swaps);
#if defined(LAMINA_Q36_CPU_POOL)
            if (E.pool) {   // where the pool's time went (the fused layer counts all of it as gate/up)
                const uint64_t parts = E.pool->numa_parts() - E.pool_parts0, stolen = E.pool->numa_stolen() - E.pool_stolen0;
                std::fprintf(stderr, "lamina: CPU pool phases: gate/up %.0f ms, h quantization %.0f ms, down %.0f ms%s",
                             E.pool->ms_multi_gu, E.pool->ms_multi_q, E.pool->ms_multi_down,
                             E.pool_fused ? " (fused: one phase, all in gate/up)" : "");
                if (E.pool->numa_on())
                    std::fprintf(stderr, "; NUMA split: %llu parts, %llu (%.1f%%) from the other node's queue",
                                 (unsigned long long) parts, (unsigned long long) stolen, parts ? 100.0 * stolen / parts : 0.0);
                if (E.pool->dup_on()) {
                    const uint64_t c0 = E.pool->dup_parts(0) - E.pool_dup0[0], c1 = E.pool->dup_parts(1) - E.pool_dup0[1];
                    std::fprintf(stderr, "; NUMA duplicate: %llu parts read the node-0 copy, %llu the node-1 copy",
                                 (unsigned long long) c0, (unsigned long long) c1);
                }
                std::fprintf(stderr, "\n");
            }
#endif
        }
    } report{E};
    E.reset();
    if (draft_vocab < 0 && std::getenv("LAMINA_Q36_DRAFT_VOCAB") != nullptr) draft_vocab = std::atoi(std::getenv("LAMINA_Q36_DRAFT_VOCAB"));
    for (auto& S : stages) {
        S->mtp_d = m.has_mtp ? mtp_d : 0;
        S->draft_n = std::max(0, draft_vocab);
        S->draft_min_p = spec_min_p;
        S->mtp_sampled = mtp_sampled;
        S->spec_lookup = spec_lookup;
        S->spec_lookup_max = spec_lookup_max;
        S->spec_lookup_min = std::max(1, std::min(spec_lookup_max, spec_lookup_min >= 0 ? spec_lookup_min : S->mtp_d + 1));
    }
    if (spec_lookup > 0)
        std::fprintf(stderr, "lamina: prompt-lookup drafts (--spec-lookup %d): a window of %d to %d drafts where the last %d+ "
                     "tokens occurred before, for a request decoding alone%s\n", spec_lookup, E.spec_lookup_min,
                     spec_lookup_max, spec_lookup, mtp_sampled ? " (sampled ones too: --mtp-sampled)" : " (greedy)");
    // --batch-mtp / LAMINA_BATCH_MTP=1 (opt-in, Qwen4 too): batch windows verify MTP proposals (depth 1)
    E.bmtp = (batch_mtp || (std::getenv("LAMINA_BATCH_MTP") != nullptr && std::string(std::getenv("LAMINA_BATCH_MTP")) != "0")) && E.n_sess > 1 && E.mtp_d > 0;
    if (batch_mtp && !E.bmtp) std::fprintf(stderr, "lamina: --batch-mtp needs --batch N (2 or more) and --mtp N: ignored\n");
    if (E.bmtp && m.q4x)
        std::fprintf(stderr, "lamina: batch windows verify MTP proposals (--batch-mtp: one a slot a window, greedy slots%s)\n",
                     mtp_sampled ? " and sampled ones (--mtp-sampled)" : "");
    // --spec-lookup-batch (opt-in): the batch windows verify lookup drafts too (Qwen4, --batch-mtp, --spec-lookup N)
    E.lookup_batch = spec_lookup_batch && E.bmtp && m.q4x && E.spec_lookup > 0;
    if (spec_lookup_batch && !E.lookup_batch)
        std::fprintf(stderr, "lamina: --spec-lookup-batch needs Qwen4, --batch-mtp (with --batch N and --mtp N) and "
                             "--spec-lookup N: ignored\n");
    if (E.lookup_batch)
        std::fprintf(stderr, "lamina: batch windows verify lookup drafts too (--spec-lookup-batch: up to %d rows a window, "
                     "a slot's drafts on its own or free pages)\n", Engine::kVerify);
    if (warm) E.warmup();
    if (serve_mode) return serve(E);
    if (bench_pp > 0 || bench_tg > 0) {
        // llama-bench's shapes: a prompt of bench_pp tokens from a fresh state, then bench_tg tokens one at a time
        if (bench_tg < 0 || (int64_t) std::max(bench_pp, 1) + bench_tg + 8 > E.ctx) {
            std::fprintf(stderr, "lamina: --bench-pp %d and --bench-tg %d exceed the context (%d)\n", bench_pp, bench_tg, E.ctx);
            return 2;
        }
        std::vector<int32_t> toks((size_t) std::max(bench_pp, 1));
        std::mt19937 rng(1234);
        for (auto& t : toks) t = (int32_t) (rng() % 200000u);
        for (int rep = 0; rep < 3; ++rep) {
            E.reset();
            const auto t0 = Clock::now();
            E.process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
            E.sync_all();
            const double pp_ms = ms_since(t0);
            const auto t1 = Clock::now();
            int nx = E.greedy();
            for (int i = 0; i < bench_tg; ++i) {
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                nx = E.greedy();
            }
            const double tg_ms = ms_since(t1);
            serve_print("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                        (double) toks.size() / (pp_ms / 1000.0), bench_tg,
                        bench_tg > 0 ? (double) bench_tg / (tg_ms / 1000.0) : 0.0);
        }
        return 0;
    }
    if (!rows_items.empty()) {
        // --rows-items FILE (with --batch K): the batch slots' check.  Each line: a prompt ids file, the forced ids
        // (commas), a dump file.  Each session reads its prompt alone, then all decode their forced tokens TOGETHER in
        // batch rows (step_rows; a session leaves when its tokens end); each session's logits go to its dump file, one row
        // per step as --force --dump-full-logits writes them, so each is KL-gated against its own reference.  Qwen4 with
        // --batch-mtp (and --mtp 1): the windows verify MTP proposals against the forced tokens (below), the same rows.
        struct Item { std::vector<int32_t> prompt, forced; FILE* f = nullptr; };
        std::vector<Item> items;
        std::ifstream in(rows_items);
        for (std::string line; std::getline(in, line);) {
            std::istringstream ls(line);
            std::string pf, fids, df;
            if (!(ls >> pf >> fids >> df)) continue;
            std::ifstream pin(pf);
            const std::string ptxt((std::istreambuf_iterator<char>(pin)), std::istreambuf_iterator<char>());
            Item it;
            it.prompt = parse_ids(ptxt.c_str());
            it.forced = parse_ids(fids.c_str());
            it.f = std::fopen(df.c_str(), "wb");
            if (it.prompt.empty() || it.forced.empty() || !it.f) { std::fprintf(stderr, "lamina: bad --rows-items line\n"); return 2; }
            items.push_back(std::move(it));
        }
        const int K = (int) items.size();
        if (K < 1 || K > E.n_sess || K > 8 || E.n_sess < 2) {   // batch rows need the slot tables (--batch 2 or more)
            std::fprintf(stderr, "lamina: --rows-items: %d sessions, --batch gives %d (2 to 8 needed)\n", K, E.n_sess);
            return 2;
        }
        std::vector<float> rl;
        const auto r0 = Clock::now();
        for (int k = 0; k < K; ++k) E.sess[(size_t) k].hold = true;   // (the pooled K / V cache: none evicted for another)
        for (int k = 0; k < K; ++k) {   // each prompt alone, its first row's logits
            E.select(k);
            E.reset();
            E.process(items[(size_t) k].prompt.data(), (int64_t) items[(size_t) k].prompt.size(), [](int64_t) {});
            E.host_logits(rl);
            std::fwrite(rl.data(), 4, rl.size(), items[(size_t) k].f);
        }
        const double rp_ms = ms_since(r0);
        const auto r1 = Clock::now();
        long long steps = 0, rowsn = 0;
        const bool rows_bmtp = E.bmtp && m.q4x;   // (Qwen3.6: plain windows, as before)
        if (rows_bmtp) {
            // --batch-mtp: the forced tokens together in verify windows with MTP proposals (Serve::window_mtp's steps).  A
            // session's proposal is verified against its next forced token and kept when equal (teacher-forced, as a greedy
            // slot keeps it when it is the window's pick); the rows a session keeps go to its dump in order: the same rows,
            // cells and tokens as without --batch-mtp, so the two runs' dumps compare byte for byte
            const size_t RW = (size_t) m.res_width();
            std::vector<size_t> at((size_t) K, 0);   // a session's next forced token (the one its next window feeds)
            std::vector<int32_t> draft((size_t) K, 0);
            std::vector<char> ready((size_t) K, 0);
            std::vector<long long> offered((size_t) K, 0), accepted((size_t) K, 0);
            // a proposal needs a forced token after the one fed, to be verified against
            auto two_ok = [&](int k) { return at[(size_t) k] + 1 < items[(size_t) k].forced.size(); };
            int turn = 0;
            auto fed = [&](int k, size_t i) { return items[(size_t) k].forced[i]; };
            // --spec-lookup-batch: lookup drafts in the windows too, verified against the forced tokens.  A session's
            // drafter holds its prompt and the forced tokens up to the one its next window feeds; LAMINA_Q36_LOOKUP_ORACLE=1:
            // the drafts are the next forced tokens, 1 to 7 of them (each session its own turn, so that the slots' shares
            // differ), =2 the same with one wrong draft at a rotating index (rows after it rejected)
            const bool rlook = E.lookup_batch;
            const char* rov = std::getenv("LAMINA_Q36_LOOKUP_ORACLE");
            const int roracle = rlook && rov != nullptr ? std::atoi(rov) : 0;
            std::vector<std::unique_ptr<lamina::spec::SuffixDrafter>> rdk((size_t) K);
            std::vector<size_t> rdk_at((size_t) K, 0);   // forced tokens in the drafter
            std::vector<long long> lkw((size_t) K, 0), lko((size_t) K, 0), lka((size_t) K, 0);
            std::vector<int> lturn((size_t) K, 0);
            if (rlook)
                for (int k = 0; k < K; ++k) {
                    rdk[(size_t) k] = std::make_unique<lamina::spec::SuffixDrafter>(std::max(E.spec_lookup, 3), 32,
                                                                                     (size_t) std::min<int64_t>(E.ctx, 1 << 19));
                    rdk[(size_t) k]->assign(items[(size_t) k].prompt.data(), items[(size_t) k].prompt.size());
                    lturn[(size_t) k] = 3 * k;
                }
            auto dump = [&](int k, int row) {
                E.host_logits_row(row, rl);
                std::fwrite(rl.data(), 4, rl.size(), items[(size_t) k].f);
            };
            for (;;) {
                std::vector<int> who;
                for (int k = 0; k < K; ++k)
                    if (at[(size_t) k] < items[(size_t) k].forced.size()) who.push_back(k);
                if (who.empty()) break;
                const int S = (int) who.size();
                // who verifies a proposal this window: as Serve::window_mtp, in turn, as many as fit beside one row per
                // session (a window holds kVerify rows)
                std::vector<char> cand((size_t) S, 0);
                std::vector<std::vector<int32_t>> lkd((size_t) S);
                if (!rlook) {
                    for (int j = 0, nc = 0; j < S && nc < Engine::kVerify - S; ++j) {
                        const int i = (turn + j) % S;
                        if (two_ok(who[(size_t) i])) { cand[(size_t) i] = 1; ++nc; }
                    }
                } else {
                    std::vector<int> order;
                    for (int j = 0; j < S; ++j) order.push_back((turn + j) % S);
                    for (int i = 0; i < S; ++i) {
                        const int k = who[(size_t) i];
                        const std::vector<int32_t>& fz = items[(size_t) k].forced;
                        while (rdk_at[(size_t) k] <= at[(size_t) k]) rdk[(size_t) k]->append(fz[rdk_at[(size_t) k]++]);
                        const int64_t left = (int64_t) (fz.size() - 1 - at[(size_t) k]);   // forced tokens after x
                        std::vector<int32_t>& d = lkd[(size_t) i];
                        if (roracle) {
                            const int t = lturn[(size_t) k]++;
                            const int64_t n = std::min<int64_t>({(int64_t) (1 + t % 7), left, E.ctx - E.sess_pos(k) - 1});
                            if (n > 0) d.assign(fz.begin() + (long) at[(size_t) k] + 1, fz.begin() + (long) at[(size_t) k] + 1 + (long) n);
                            if (n > 0 && roracle == 2) {
                                int32_t& w = d[(size_t) (t / 7 % n)];
                                w = (int32_t) ((w + 1) % (int32_t) m.g.n_vocab);
                            }
                            if ((int) d.size() < E.spec_lookup_min) d.clear();
                        } else {
                            E.lookup_drafts(*rdk[(size_t) k], left, d, nullptr, E.sess_pos(k));
                        }
                    }
                    E.plan_lookup_rows(order, Engine::kVerify - S, who, lkd, cand, [&](int i) { return two_ok(who[(size_t) i]); });
                }
                ++turn;
                // first proposals (after a prompt): the MTP block over the session's next token at its cell, seeded by hlast
                std::vector<Engine::MtpRow> first;
                std::vector<int> first_of;
                for (int i = 0; i < S; ++i) {
                    const int k = who[(size_t) i];
                    if (cand[(size_t) i] && !ready[(size_t) k] && lkd[(size_t) i].empty()) {
                        first.push_back({k, fed(k, at[(size_t) k]), E.sess_pos(k), E.sess[(size_t) k].hlast});
                        first_of.push_back(k);
                    }
                }
                if (!first.empty()) {
                    std::vector<int32_t> pk;
                    E.mtp_rows_all(first, pk);
                    for (size_t r = 0; r < first.size(); ++r) {
                        draft[(size_t) first_of[r]] = pk[r];
                        ready[(size_t) first_of[r]] = 1;
                    }
                }
                std::vector<Engine::Group> gr((size_t) S);
                std::vector<int> row0((size_t) S), keep((size_t) S, 1);
                int T = 0;
                for (int i = 0; i < S; ++i) {
                    const int k = who[(size_t) i];
                    const bool two = cand[(size_t) i] != 0;
                    gr[(size_t) i] = {k, two ? 2 : 1, {fed(k, at[(size_t) k]), two ? draft[(size_t) k] : 0}};
                    const std::vector<int32_t>& d = lkd[(size_t) i];
                    if (!d.empty()) {   // [x, d1 .. dn]
                        gr[(size_t) i].n = 1 + (int) d.size();
                        std::copy(d.begin(), d.end(), gr[(size_t) i].tok + 1);
                    }
                    row0[(size_t) i] = T;
                    T += gr[(size_t) i].n;
                }
                E.run_rows(gr.data(), S, true);
                for (int i = 0; i < S; ++i) {
                    const int k = who[(size_t) i];
                    dump(k, row0[(size_t) i]);
                    if (!lkd[(size_t) i].empty()) {   // drafts kept while they equal the forced tokens
                        const int n = gr[(size_t) i].n;
                        int a = 0;
                        while (a < n - 1 && gr[(size_t) i].tok[a + 1] == fed(k, at[(size_t) k] + 1 + (size_t) a)) ++a;
                        for (int j = 1; j <= a; ++j) dump(k, row0[(size_t) i] + j);
                        keep[(size_t) i] = 1 + a;
                        ++lkw[(size_t) k];
                        lko[(size_t) k] += n - 1;
                        lka[(size_t) k] += a;
                        continue;
                    }
                    if (gr[(size_t) i].n < 2) continue;
                    ++offered[(size_t) k];
                    if (draft[(size_t) k] != fed(k, at[(size_t) k] + 1)) continue;
                    ++accepted[(size_t) k];
                    keep[(size_t) i] = 2;
                    dump(k, row0[(size_t) i] + 1);
                }
                E.commit_rows(gr.data(), keep.data(), S);
                // the next proposals: the MTP block over the kept rows past the fed token, as Serve::window_mtp
                std::vector<Engine::MtpRow> nx;
                std::vector<int> nx_k, nx_last;
                for (int i = 0; i < S; ++i) {
                    const int k = who[(size_t) i], r = row0[(size_t) i];
                    E.keep_hlast(k, r + keep[(size_t) i] - 1);
                    at[(size_t) k] += (size_t) keep[(size_t) i];
                    ready[(size_t) k] = 0;
                    if (!cand[(size_t) i] || !two_ok(k)) continue;
                    const int64_t p_new = E.sess_pos(k);
                    const int kk = keep[(size_t) i];   // (the kept rows' tokens: forced[at - kk .. at - 1])
                    for (int j = 1; j < kk; ++j)
                        nx.push_back({k, fed(k, at[(size_t) k] - (size_t) kk + (size_t) j), p_new - kk + j,
                                      E.hmain + (size_t) (r + j - 1) * RW});
                    nx.push_back({k, fed(k, at[(size_t) k]), p_new, E.hmain + (size_t) (r + kk - 1) * RW});
                    nx_last.push_back((int) nx.size() - 1);
                    nx_k.push_back(k);
                }
                if (!nx.empty()) {
                    std::vector<int32_t> pk;
                    E.mtp_rows_all(nx, pk);
                    for (size_t j = 0; j < nx_k.size(); ++j) {
                        draft[(size_t) nx_k[j]] = pk[(size_t) nx_last[j]];
                        ready[(size_t) nx_k[j]] = 1;
                    }
                }
                ++steps;
                rowsn += T;
            }
            long long ta = 0, to = 0;
            for (int k = 0; k < K; ++k) {
                std::fprintf(stderr, "lamina: rows check: session %d: %zu forced tokens, MTP proposals accepted %lld of %lld\n",
                             k, items[(size_t) k].forced.size(), accepted[(size_t) k], offered[(size_t) k]);
                ta += accepted[(size_t) k];
                to += offered[(size_t) k];
            }
            std::fprintf(stderr, "lamina: rows check: --batch-mtp, MTP proposals accepted %lld of %lld (%.0f%%)\n", ta, to,
                         to ? 100.0 * ta / to : 0.0);
            if (rlook)
                for (int k = 0; k < K; ++k)
                    std::fprintf(stderr, "lamina: rows check: session %d: lookup windows %lld (%s), their drafts accepted %lld "
                                 "of %lld\n", k, lkw[(size_t) k], roracle == 2 ? "oracle drafts, one wrong" : roracle ?
                                 "oracle drafts" : "history drafts", lka[(size_t) k], lko[(size_t) k]);
            if (rlook) std::fprintf(stderr, "lamina: rows check: lookup drafts cut for want of a free page: %lld\n", E.lk_page_cut);
        }
        for (size_t i = 0; !rows_bmtp; ++i) {   // the forced tokens together, a window a step
            Engine::Row rows[8];
            int idx[8], n = 0;
            for (int k = 0; k < K; ++k)
                if (i < items[(size_t) k].forced.size()) {
                    rows[n] = {k, items[(size_t) k].forced[i]};
                    idx[n++] = k;
                }
            if (n == 0) break;
            E.step_rows(rows, n);
            for (int r = 0; r < n; ++r) {
                E.host_logits_row(r, rl);
                std::fwrite(rl.data(), 4, rl.size(), items[(size_t) idx[r]].f);
            }
            ++steps;
            rowsn += n;
        }
        for (Item& it : items) std::fclose(it.f);
        std::fprintf(stderr, "lamina: rows check: %d sessions, prompts in %.1f ms, %lld windows (%lld rows) in %.1f ms (%.1f rows/s)\n",
                     K, rp_ms, steps, rowsn, ms_since(r1), rowsn / (ms_since(r1) / 1000.0));
        return 0;
    }
    const std::vector<int32_t> prompt = parse_ids(tokens.c_str()), forced = parse_ids(force.c_str());
    if (prompt.empty()) { std::fprintf(stderr, "lamina: --tokens, --serve or --bench-pp is required\n"); return 2; }
    if (!forced.empty()) n_gen = (int) forced.size() + 1;
    for (const std::vector<int32_t>* v : {&prompt, &forced})   // as a request's: the vocabulary's ids, the context
        for (const int32_t t : *v)
            if (t < 0 || t >= m.g.n_vocab) {
                std::fprintf(stderr, "lamina: the token %d is outside the vocabulary (%lld)\n", (int) t, (long long) m.g.n_vocab);
                return 2;
            }
    if (n_gen < 0 || (int64_t) prompt.size() + n_gen + 8 > E.ctx) {
        std::fprintf(stderr, "lamina: the prompt (%zu tokens) and %d generated exceed the context (%d)\n", prompt.size(),
                     n_gen, E.ctx);
        return 2;
    }
    FILE* ff = dump_full.empty() ? nullptr : std::fopen(dump_full.c_str(), "wb");
    std::vector<float> lg;
    std::vector<int32_t> gen;
    if (!emb_file.empty()) {
        if (!vision) { std::fprintf(stderr, "lamina: --emb needs --vision\n"); return 2; }
        ImgReq ir;
        const std::string ve = build_images(emb_file, prompt, m.g.n_embd, {}, ir);
        if (!ve.empty()) { std::fprintf(stderr, "lamina: %s\n", ve.c_str()); return 2; }
        E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) prompt.size(), ir.delta);
        std::fprintf(stderr, "lamina: %zu picture(s), %zu rows, text after them at cell + %d\n", ir.imgs.size(),
                     ir.rows.size() / (size_t) m.g.n_embd, (int) ir.delta);
    }
    const auto t0 = Clock::now();
    E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
    const double pp_ms = ms_since(t0);
    const auto t1 = Clock::now();
    // --spec-lookup: the drafter's history is the prompt, then every token generated (or fed)
    const bool cli_look = E.spec_lookup > 0;
    lamina::spec::SuffixDrafter dk(std::max(E.spec_lookup, 3), 32, cli_look ? (size_t) std::min<int64_t>(E.ctx, 1 << 19) : 16);
    if (cli_look) dk.assign(prompt.data(), prompt.size());
    long long lk_windows = 0, lk_offered = 0, lk_accepted = 0;
    std::vector<int32_t> lk;
    if ((E.mtp_d > 0 || cli_look) && forced.empty() && !ff) {
        long long offered = 0, accepted = 0;
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        int nx = E.greedy();
        while ((int) gen.size() < n_gen) {
            gen.push_back(nx);
            if (cli_look) dk.append(nx);
            if ((int) gen.size() >= n_gen) break;
            lk.clear();
            if (cli_look) E.lookup_drafts(dk, (int64_t) n_gen - (int64_t) gen.size(), lk);
            if (lk.empty() && E.mtp_d == 0) {   // no drafts: one row
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                fix.clear();
                nx = E.greedy();
                continue;
            }
            const int a = E.spec_step(nx, fix, lk.empty() ? E.mtp_d : (int) lk.size(), drafts, picks, nullptr, nullptr,
                                      lk.empty() ? nullptr : &lk);
            offered += (long long) drafts.size();
            accepted += a;
            if (!lk.empty()) {
                ++lk_windows;
                lk_offered += (long long) drafts.size();
                lk_accepted += a;
            }
            fix.assign(drafts.begin(), drafts.begin() + a);
            for (int i = 0; i < a && (int) gen.size() < n_gen; ++i) {
                gen.push_back(drafts[(size_t) i]);
                if (cli_look) dk.append(drafts[(size_t) i]);
            }
            nx = picks[a];
        }
        gen.resize((size_t) n_gen);
        serve_print("gen:");
        for (int t : gen) serve_print(" %d", t);
        serve_print("\n");
        std::fprintf(stderr, "lamina: prompt %zu tokens in %.1f ms, %zu generated in %.1f ms (%.1f tok/s), MTP %d drafts: "
                     "%lld of %lld accepted (%.0f%%)\n", prompt.size(), pp_ms, gen.size(), ms_since(t1),
                     gen.size() / (ms_since(t1) / 1000.0), E.mtp_d, accepted, offered,
                     offered ? 100.0 * accepted / offered : 0.0);
        if (cli_look)
            std::fprintf(stderr, "lamina: lookup windows %lld, their drafts accepted %lld of %lld\n", lk_windows,
                         lk_accepted, lk_offered);
        return 0;
    }
    if (cli_look && !forced.empty()) {
        // the forced tokens through lookup windows, the check that a window's rows are single steps' rows: after each
        // fed token the drafts the history offers (LAMINA_Q36_LOOKUP_ORACLE=1: the next forced tokens themselves, 1 to 7
        // of them in turn, so that every window size runs; =2: the same with one wrong draft, at a rotating index, so that
        // the rows after it are rejected) are kept while they equal the forced tokens; every kept row's logits go to
        // --dump-full-logits as the single steps write them, and its argmax to gen
        const char* ov = std::getenv("LAMINA_Q36_LOOKUP_ORACLE");
        const int oracle = ov != nullptr ? std::atoi(ov) : 0;
        const size_t V = (size_t) m.g.n_vocab;
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        size_t j = 0;   // the next forced token to feed
        int turn = 0;
        Engine::SpecDecide keep = [&](const float* rows, int T, const std::vector<int32_t>& dr, int32_t* pk) {
            int a = 0;
            while (a < T - 1 && dr[(size_t) a] == forced[j + 1 + (size_t) a]) ++a;
            for (int i = 0; i <= a; ++i) {
                const float* r = rows + (size_t) i * V;
                pk[i] = (int32_t) (std::max_element(r, r + V) - r);
                if (ff) std::fwrite(r, 4, V, ff);
            }
            return a;
        };
        gen.push_back(E.greedy());
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        while (j < forced.size()) {
            const int32_t x = forced[j];
            dk.append(x);
            const int64_t left = (int64_t) (forced.size() - 1 - j);   // forced tokens after x
            lk.clear();
            if (oracle) {
                const int64_t k = std::min<int64_t>({(int64_t) (1 + turn % 7), left, E.ctx - E.pos - 1});
                if (k > 0) lk.assign(forced.begin() + (long) j + 1, forced.begin() + (long) j + 1 + (long) k);
                if (k > 0 && oracle == 2) {   // a wrong draft at index turn / 7 % k (another token than the forced one)
                    int32_t& w = lk[(size_t) (turn / 7 % k)];
                    w = (int32_t) ((w + 1) % (int32_t) V);
                }
                ++turn;
            } else {
                E.lookup_drafts(dk, left, lk);
            }
            if (lk.empty()) {   // one row
                E.process(&x, 1, [](int64_t) {});
                gen.push_back(E.greedy());
                if (ff) {
                    E.host_logits(lg);
                    std::fwrite(lg.data(), 4, lg.size(), ff);
                }
                fix.clear();
                ++j;
                continue;
            }
            const int a = E.spec_step(x, fix, (int) lk.size(), drafts, picks, nullptr, &keep, &lk);
            ++lk_windows;
            lk_offered += (long long) drafts.size();
            lk_accepted += a;
            for (int i = 0; i < a; ++i) dk.append(drafts[(size_t) i]);
            for (int i = 0; i <= a; ++i) gen.push_back(picks[i]);
            fix.assign(drafts.begin(), drafts.begin() + a);
            j += (size_t) a + 1;
        }
        if (ff) std::fclose(ff);
        serve_print("gen:");
        for (int t : gen) serve_print(" %d", t);
        serve_print("\n");
        std::fprintf(stderr, "lamina: prompt %zu tokens in %.1f ms, %zu forced in %.1f ms, lookup windows %lld (%s), their "
                     "drafts accepted %lld of %lld\n", prompt.size(), pp_ms, forced.size(), ms_since(t1), lk_windows,
                     oracle == 2 ? "oracle drafts, one wrong" : oracle ? "oracle drafts" : "history drafts", lk_accepted,
                     lk_offered);
        return 0;
    }
    for (int i = 0; i < n_gen; ++i) {
        const int a = E.greedy();
        gen.push_back(a);
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
        E.process(&nx, 1, [](int64_t) {});
    }
    if (ff) std::fclose(ff);
    serve_print("gen:");
    for (int t : gen) serve_print(" %d", t);
    serve_print("\n");
    std::fprintf(stderr, "lamina: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(t1),
                 gen.size() / (ms_since(t1) / 1000.0));
    return 0;
}

int lamina::qwen35::run(int argc, char** argv) {
    // what the run allocates goes when it ends, on an error too (Fatal: its message is printed)
    Owned owned;
    g_owned = &owned;
    struct Unset {
        ~Unset() { g_owned = nullptr; }
    } unset;
    try {
        return run_engine(argc, argv);
    } catch (const Fatal& f) {
        return f.code;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lamina: %s\n", e.what());
        return 1;
    }
}

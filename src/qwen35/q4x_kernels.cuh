// src/qwen35/q4x_kernels.cuh - Qwen4-35B-A3B on the q36 path: the parts Qwen4 (GGUF architecture qwen4exp, 2048 wide)
// has beyond Qwen3.6's layers.  Reference: llama.cpp src/models/qwen4exp.cpp (master 59b71652: build_hc_mix,
// build_hc_combine, build_ple, llm_graph_input_qwen4exp_ple::set_input).
//
//   * hyper-connections: the residual is kHc streams [T][kHc][N].  Before a block: a grouped RMSNorm (each stream
//     over N, times its own gamma), one product for the low-rank down rows and the inject rows (both / kHc), SiLU on
//     the low rank, the up product, and the block input = the mean over the streams of xn * sigmoid(gate).  After it:
//     stream s += block_out * 2 sigmoid(inject_s).  The head mixes the same way (no inject) in place of output_norm.
//   * PLE at its layer (before that layer's mixer): each token gathers n_heads rows of the n-gram table (the "engram",
//     IQ4_NL rows of 128 in host memory, read in place by the kernel), hashed from the token and the two before it;
//     key / value products of those rows, a per-stream gate from the key and the residual, and a dilated causal
//     depthwise conv (kernel 4, dilation = the n-gram size) over the gated values' norm; residual += gated + silu(conv).
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace q4x {

constexpr int kHc = 4;          // hyper_connection.count (load() checks the file's)
constexpr int kPleHist = 9;     // (conv_kernel - 1) * ngram_size: the rows of PLE conv history a session keeps
constexpr int kPleMaxHeads = 16;
constexpr int kPleRow = 128;    // embedding_length_per_layer_input (load() checks)

__device__ __forceinline__ float sig(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float silu_(float v) { return v / (1.0f + expf(-v)); }

/// The sum over a block of 256 threads.
__device__ __forceinline__ float bsum256(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

/// x [T][kHc][N] = kHc copies of e [T][N] (the wide residual starts as copies of the embedding).
__global__ void k_hc_init(float* x, const float* e, int N) {
    const size_t t = blockIdx.x;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = e[t * N + i];
        for (int s = 0; s < kHc; ++s) x[(t * kHc + s) * N + i] = v;
    }
}

/// The sum over a block of blockDim threads (a multiple of 32, at most 1024): warp shuffles, then one warp.
__device__ __forceinline__ float bsum_warp(float v, float* sh32) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (l == 0) sh32[w] = v;
    __syncthreads();
    v = l < nw ? sh32[l] : 0.f;
    if (w == 0)
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) sh32[0] = v;
    __syncthreads();
    const float r = sh32[0];
    __syncthreads();
    return r;
}

/// xn [T][kHc][N] = rms(x[t][s]) * w[s][N], grid (T, kHc), 512 threads (warp-shuffle reduction).
__global__ void __launch_bounds__(512) k_hc_norm(const float* x, const float* w, float* xn, int N, float eps,
                                                 q36k::QB* hq = nullptr) {
    __shared__ float sh[32];
    const size_t r = (size_t) blockIdx.x * kHc + blockIdx.y;
    const float* xr = x + r * N;
    float* yr = xn + r * N;
    const float* wr = w + (size_t) blockIdx.y * N;
    float ss = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) ss += xr[i] * xr[i];
    ss = bsum_warp(ss, sh);
    const float sc = rsqrtf(ss / (float) N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) yr[i] = (xr[i] * sc) * wr[i];
    if (hq != nullptr) {   // LAMINA_Q4X_FUSE_Q: the token row's q8_1 image (kHc N wide), read back as the quantizer reads it
        q36k::QB* qr = hq + (size_t) blockIdx.x * (size_t) (kHc * N >> 5);
        for (int i = threadIdx.x; i < N; i += blockDim.x)
            q36k::q8_store(qr, blockIdx.y * N + i, ((volatile float*) yr)[i], threadIdx.x & 31);
    }
}

/// k_hc_combine followed by k_hc_norm in one launch (LAMINA_Q4X_FUSE_HC): x[t][s] += y[t] * 2 sigmoid(inj[t][s]), then
/// xn[t][s] = rms(x[t][s]) * w[s]; grid (T, kHc), 512 threads.  Each element is updated as k_hc_combine does it and the
/// squares are summed by the same threads in the same order with the same tree as k_hc_norm: the same bits, one launch
/// fewer per mixer.
__global__ void __launch_bounds__(512) k_hc_comb_norm(float* x, const float* y, const float* inj, const float* w, float* xn,
                                                      int N, float eps, q36k::QB* hq = nullptr) {
    __shared__ float sh[32];
    const size_t t = blockIdx.x, r = t * kHc + blockIdx.y;
    float* xr = x + r * N;
    const float* yr = y + t * N;
    float* on = xn + r * N;
    const float* wr = w + (size_t) blockIdx.y * N;
    const float g2 = 2.0f * sig(inj[r]);
    float ss = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = xr[i] + yr[i] * g2;
        xr[i] = v;
        ss += v * v;
    }
    ss = bsum_warp(ss, sh);
    const float sc = rsqrtf(ss / (float) N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) on[i] = (xr[i] * sc) * wr[i];
    if (hq != nullptr) {
        q36k::QB* qr = hq + t * (size_t) (kHc * N >> 5);
        for (int i = threadIdx.x; i < N; i += blockDim.x)
            q36k::q8_store(qr, blockIdx.y * N + i, ((volatile float*) on)[i], threadIdx.x & 31);
    }
}

/// lo [T][LR] = silu(di[t][j] / kHc) for j < LR; inj [T][kHc] = di[t][LR + s] / kHc (inj null: no inject rows).
__global__ void k_hc_lo(const float* di, int ld, int LR, float* lo, float* inj, q36k::QB* hq = nullptr) {
    const size_t t = blockIdx.x;
    const float inv = 1.0f / (float) kHc;
    for (int j = threadIdx.x; j < LR; j += blockDim.x) lo[t * LR + j] = silu_(di[t * ld + j] * inv);
    if (inj != nullptr && threadIdx.x < kHc) inj[t * kHc + threadIdx.x] = di[t * ld + LR + threadIdx.x] * inv;
    if (hq != nullptr)   // LAMINA_Q4X_FUSE_Q: lo's q8_1 image (LR % 32 == 0, blockDim a multiple of 32)
        for (int j = threadIdx.x; j < LR; j += blockDim.x)
            q36k::q8_store(hq + t * (size_t) (LR >> 5), j, ((volatile float*) (lo + t * LR))[j], threadIdx.x & 31);
}

/// h [T][N] = mean over s of xn[t][s][i] * sigmoid(gate[t][s][i]).  Grid (ceil(N / blockDim), T): a thread per i,
/// so one token spreads over N / 256 blocks (a decode step is latency-bound: one block per token left most SMs idle).
__global__ void k_hc_mix(const float* xn, const float* gate, float* h, int N) {
    const size_t t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float inv = 1.0f / (float) kHc;
    const size_t b = t * kHc * N + i;
    float acc = xn[b] * sig(gate[b]);
    for (int s = 1; s < kHc; ++s) acc += xn[b + (size_t) s * N] * sig(gate[b + (size_t) s * N]);
    h[t * N + i] = acc * inv;
}

/// x[t][s][i] += y[t][i] * 2 sigmoid(inj[t][s]).  Grid (ceil(N / blockDim), T), a thread per i.
__global__ void k_hc_combine(float* x, const float* y, const float* inj, int N) {
    const size_t t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float b = y[t * N + i];
    for (int s = 0; s < kHc; ++s) x[(t * kHc + s) * N + i] += b * (2.0f * sig(inj[t * kHc + s]));
}

/// k_hc_mix plus the q8_1 image of h (LAMINA_Q4X_FUSE_MIXQ, T <= kGemmT): a warp is one 32-element q8_1 block, and the
/// quantizer reads each h value back from memory as native_quantize_q8_1 does (no FMA between the mix and its sums): the
/// same h, the same image, one launch fewer per mixer.  N % 256 == 0.
__global__ void k_hc_mix_q(const float* xn, const float* gate, float* h, q36k::QB* hq, int N) {
    const size_t t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float inv = 1.0f / (float) kHc;
    const size_t b = t * kHc * N + i;
    float acc = xn[b] * sig(gate[b]);
    for (int s = 1; s < kHc; ++s) acc += xn[b + (size_t) s * N] * sig(gate[b + (size_t) s * N]);
    float* hr = h + t * N;
    hr[i] = acc * inv;
    q36k::q8_store(hq + t * (size_t) (N >> 5), i, ((volatile float*) hr)[i], threadIdx.x & 31);
}

/// The PLE n-gram hash constants (the GGUF's ple.* keys), passed by value (a decode graph keeps them).
struct PleHash {
    uint64_t mul[3];                 // ple.layer_multipliers
    uint32_t off[kPleMaxHeads];      // ple.head_offsets
    uint32_t voc[kPleMaxHeads];      // ple.head_vocab_sizes
    int32_t eos;                     // ple.eos_token_id
    int n_heads, per_gram, ngram;    // (ngram - 1) * per_gram heads
    uint64_t row_bytes;              // one table row: kPleRow IQ4_NL values
};

__constant__ int8_t c_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

/// emb [T][n_heads * kPleRow]: grid (T, n_heads), 32 threads.  Token t's window: tok[t], then the tokens before it
/// (in this step, else the session's hist: hist[1] the cell before p0, hist[0] the one before that, -1 missing); a
/// missing token or an EOS cuts the window (it and everything older read as EOS); the token's own EOS does not.
/// Head h hashes the (2 + h / per_gram)-gram: mixed = c0 * m0 ^ c1 * m1 [^ c2 * m2]; row = mixed % voc[h] + off[h].
/// tab: the IQ4_NL table in host memory the device reads in place (mapped, pinned).
/// Batch rows (rj != nullptr): row t is token rj[t] of its slot's group (the group's rows consecutive), so the tokens
/// before it are the group's rows before it, then its session's history htab[rslot[t]].
__global__ void k_ple_gather(const int32_t* tok, const int32_t* hist, const uint8_t* tab, PleHash p, float* emb,
                             const int32_t* rj = nullptr, int32_t* const* htab = nullptr, const int32_t* rslot = nullptr) {
    const int t = blockIdx.x, h = blockIdx.y;
    const int j = rj ? rj[t] : t;                    // the row's index in its token run
    const int32_t* hs = rj ? htab[rslot[t]] : hist;  // the run's history
    int64_t c[3];
    c[0] = tok[t];
    bool cut = false;
    for (int s = 1; s < p.ngram; ++s) {
        int32_t u = j - s >= 0 ? tok[t - s] : hs[2 + (j - s)];
        u = cut ? -1 : u;
        cut = cut || u < 0 || u == p.eos;
        c[s] = cut ? p.eos : u;
    }
    const int n = 2 + h / p.per_gram;
    uint64_t mixed = (uint64_t) c[0] * p.mul[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) c[j] * p.mul[j];
    const uint64_t row = mixed % (uint64_t) p.voc[h] + (uint64_t) p.off[h];
    const uint8_t* r = tab + row * p.row_bytes;
    float* out = emb + ((size_t) t * p.n_heads + h) * kPleRow;
    for (int v = threadIdx.x; v < kPleRow; v += blockDim.x) {
        const uint8_t* blk = r + (size_t) (v / 32) * 18;   // block_iq4_nl: fp16 d, 16 bytes of nibbles
        const int iv = v % 32;
        const __half_raw dr{(unsigned short) (blk[0] | (blk[1] << 8))};
        const float d = __half2float(__half(dr));
        const uint8_t q = blk[2 + (iv % 16)];
        out[v] = d * (float) c_iq4nl[iv < 16 ? (q & 0xF) : (q >> 4)];
    }
}

/// The session's PLE token history after a step of T tokens: the last two cells' tokens.
__global__ void k_ple_hist(const int32_t* tok, int T, int32_t* hist) {
    if (threadIdx.x != 0) return;
    if (T >= 2) {
        hist[0] = tok[T - 2];
        hist[1] = tok[T - 1];
    } else {
        hist[0] = hist[1];
        hist[1] = tok[0];
    }
}

/// Batch rows: each group's session history after its first gcnt[g] rows (k_ple_hist per group).  grid G, 32 threads.
__global__ void k_ple_hist_rows(const int32_t* tok, int32_t* const* htab, const int32_t* gslot, const int32_t* grow0,
                                const int32_t* gcnt) {
    if (threadIdx.x != 0) return;
    const int g = blockIdx.x, n = gcnt[g];
    const int32_t* tk = tok + grow0[g];
    int32_t* hist = htab[gslot[g]];
    if (n <= 0) return;
    if (n >= 2) {
        hist[0] = tk[n - 2];
        hist[1] = tk[n - 1];
    } else {
        hist[0] = hist[1];
        hist[1] = tk[0];
    }
}

/// The PLE gate, grid (T, kHc), 256 threads.  key [T][kHc][N] (ple_key . emb), val [T][N] (ple_value . emb), x the
/// residual [T][kHc][N]: s = <rms(key_s) wk_s, rms(x_s) wq_s> / sqrt(N); g = sigmoid(sgn(s) sqrt(max(|s|, 1e-6)));
/// pg [T][kHc][N] = val g; pn = rms(pg_s) wc_s.
__global__ void k_ple_gate(const float* key, const float* val, const float* x, const float* wk, const float* wq,
                           const float* wc, float* pg, float* pn, int N, float eps) {
    __shared__ float sh[256];
    const size_t t = blockIdx.x, s = blockIdx.y, r = t * kHc + s;
    const float* kr = key + r * N;
    const float* xr = x + r * N;
    const float* vr = val + t * N;
    const float* wks = wk + s * N;
    const float* wqs = wq + s * N;
    const float* wcs = wc + s * N;
    float sk = 0.f, sx = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sk += kr[i] * kr[i];
        sx += xr[i] * xr[i];
    }
    sk = bsum256(sk, sh);
    sx = bsum256(sx, sh);
    const float rk = rsqrtf(sk / (float) N + eps), rx = rsqrtf(sx / (float) N + eps);
    float dot = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) dot += ((kr[i] * rk) * wks[i]) * ((xr[i] * rx) * wqs[i]);
    dot = bsum256(dot, sh);
    const float sc = dot * (1.0f / sqrtf((float) N));
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sg = sc > 0.f ? 1.f : sc < 0.f ? -1.f : 0.f;
    const float g = sig(sg * mag);
    float* pgr = pg + r * N;
    float sp = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = vr[i] * g;
        pgr[i] = v;
        sp += v * v;
    }
    sp = bsum256(sp, sh);
    const float rp = rsqrtf(sp / (float) N + eps);
    float* pnr = pn + r * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) pnr[i] = (pgr[i] * rp) * wcs[i];
}

/// The PLE dilated causal conv, a thread per channel c of C = kHc N: out[t] = sum_k w[c][k] v(t - (3 - k) dil),
/// v(u) = pn[u][c] for u >= 0, else the session's history hist[kPleHist + u][c]; x[t][c] += pg[t][c] + silu(out[t]);
/// the history becomes the last kPleHist rows.  dil = the n-gram size (3): kPleHist = 3 * 3.
__global__ void k_ple_conv(float* x, const float* pg, const float* pn, const float* w, float* hist, int C, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float hreg[kPleHist];
    for (int j = 0; j < kPleHist; ++j) hreg[j] = hist[(size_t) j * C + c];
    const float w0 = w[(size_t) c * 4 + 0], w1 = w[(size_t) c * 4 + 1], w2 = w[(size_t) c * 4 + 2], w3 = w[(size_t) c * 4 + 3];
    auto v = [&](int u) -> float { return u >= 0 ? pn[(size_t) u * C + c] : hreg[kPleHist + u]; };
    for (int t = 0; t < T; ++t) {
        float acc = w0 * v(t - 9);
        acc += w1 * v(t - 6);
        acc += w2 * v(t - 3);
        acc += w3 * v(t);
        const size_t i = (size_t) t * C + c;
        x[i] = x[i] + (pg[i] + silu_(acc));
    }
    float nh[kPleHist];
    for (int j = 0; j < kPleHist; ++j) nh[j] = v(T - kPleHist + j);
    for (int j = 0; j < kPleHist; ++j) hist[(size_t) j * C + c] = nh[j];
}

/// Batch rows: k_ple_conv per group (grid (ceil(C / 256), G), 256 threads): group g's rows grow0[g] .. + gcnt[g] - 1 in
/// sequence on its session's history htab[gslot[g]], written back unless `verify` (commit_rows keeps the kept rows).
__global__ void k_ple_conv_rows(float* x, const float* pg, const float* pn, const float* w, float* const* htab, int C,
                                const int32_t* gslot, const int32_t* grow0, const int32_t* gcnt, bool verify) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, g = blockIdx.y;
    if (c >= C) return;
    float* hist = htab[gslot[g]];
    const int r0 = grow0[g], T = gcnt[g];
    float hreg[kPleHist];
    for (int j = 0; j < kPleHist; ++j) hreg[j] = hist[(size_t) j * C + c];
    const float w0 = w[(size_t) c * 4 + 0], w1 = w[(size_t) c * 4 + 1], w2 = w[(size_t) c * 4 + 2], w3 = w[(size_t) c * 4 + 3];
    auto v = [&](int u) -> float { return u >= 0 ? pn[(size_t) (r0 + u) * C + c] : hreg[kPleHist + u]; };
    for (int t = 0; t < T; ++t) {
        float acc = w0 * v(t - 9);
        acc += w1 * v(t - 6);
        acc += w2 * v(t - 3);
        acc += w3 * v(t);
        const size_t i = (size_t) (r0 + t) * C + c;
        x[i] = x[i] + (pg[i] + silu_(acc));
    }
    if (verify) return;
    float nh[kPleHist];
    for (int j = 0; j < kPleHist; ++j) nh[j] = v(T - kPleHist + j);
    for (int j = 0; j < kPleHist; ++j) hist[(size_t) j * C + c] = nh[j];
}
/// After a batch verify window: each group's history becomes the last kPleHist rows of [its history (untouched by the
/// window) | its first gcnt[g] (kept) normalized rows].  grid (ceil(C / 256), G), 256 threads.
__global__ void k_ple_commit_rows(float* const* htab, const float* pn, int C, const int32_t* gslot, const int32_t* grow0,
                                  const int32_t* gcnt) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, g = blockIdx.y;
    if (c >= C) return;
    float* hist = htab[gslot[g]];
    const int r0 = grow0[g], n_keep = gcnt[g];
    float nh[kPleHist];
    for (int j = 0; j < kPleHist; ++j) {
        const int u = n_keep - kPleHist + j;
        nh[j] = u >= 0 ? pn[(size_t) (r0 + u) * C + c] : hist[(size_t) (kPleHist + u) * C + c];
    }
    for (int j = 0; j < kPleHist; ++j) hist[(size_t) j * C + c] = nh[j];
}

/// MTP input rows (llama.cpp graph_mtp): cat[t][s] = [rms(e[t]) * enorm | rms(h[t][s]) * hnorm[s]], grid (T, kHc),
/// 256 threads; h is the main model's (or the block's own) hyper-connection residual [T][kHc][N].
__global__ void k_mtp_in(const float* e, const float* h, const float* enorm, const float* hnorm, float* cat, int N,
                         float eps) {
    __shared__ float sh[256];
    const size_t t = blockIdx.x, s = blockIdx.y;
    const float* er = e + t * N;
    const float* hr = h + (t * kHc + s) * N;
    float* out = cat + (t * kHc + s) * 2 * N;
    float se = 0.f, shh = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        se += er[i] * er[i];
        shh += hr[i] * hr[i];
    }
    se = bsum256(se, sh);
    shh = bsum256(shh, sh);
    const float re = rsqrtf(se / (float) N + eps), rh = rsqrtf(shh / (float) N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        out[i] = (er[i] * re) * enorm[i];
        out[N + i] = (hr[i] * rh) * hnorm[s * N + i];
    }
}

/// After a verify window that keeps n_keep rows: the PLE history becomes the last kPleHist rows of [the snapshot
/// before the window | the window's kept normalized rows]; a thread per channel of C.
__global__ void k_ple_commit(float* hist, const float* bak, const float* pn, int C, int n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int j = 0; j < kPleHist; ++j) {
        const int u = n_keep - kPleHist + j;
        hist[(size_t) j * C + c] = u >= 0 ? pn[(size_t) u * C + c] : bak[(size_t) (kPleHist + u) * C + c];
    }
}
/// ... and the token history the last two of [snapshot | the window's kept tokens].
__global__ void k_ple_tok_commit(int32_t* hist, const int32_t* bak, const int32_t* tok, int n_keep) {
    if (threadIdx.x != 0) return;
    if (n_keep >= 2) {
        hist[0] = tok[n_keep - 2];
        hist[1] = tok[n_keep - 1];
    } else {
        hist[0] = bak[1];
        hist[1] = tok[0];
    }
}

// ---- QSA (Qwen Sparse Attention): the indexer's selection, as llama.cpp's build_qsa_sel at 59b71652 computes it for
// one sequence.  Token at position P sees nv = (P + 1) / kBlk complete blocks of kBlk cells (block b = cells
// kBlk b .. kBlk b + kBlk - 1) and a tail of (P + 1) % kBlk cells; it attends to the cells of its top
// min(nv, top / kBlk) blocks by score plus the tail.  A block's key: the mean of its members' raw indexer keys (cached
// in the K precision, FP16 here as llama.cpp's f16 cache), RMS-normed (index_k_norm), roped at its first member.  The
// query: index_q_proj rows per head, RMS-normed (index_q_norm), roped at P.  Score: sum over heads of
// relu(q_h . key) / sqrt(dim).  Ties at the cut: the lower block index first.
constexpr int kIdxDim = 128;

/// The NEOX rotation of one dim pair, as k_attn_prep: i < n_rot / 2 pairs with i + n_rot / 2.
__device__ __forceinline__ float rope_pair(float a, float b, int i, int n_rot, int pos, float base, bool lo) {
    const int half = n_rot / 2;
    const float theta = (float) pos * powf(base, -2.0f * (float) i / (float) n_rot);
    float sn, cs;
    sincosf(theta, &sn, &cs);
    return lo ? a * cs - b * sn : a * sn + b * cs;
    (void) half;
}

// The pooled K / V cache (q36_attn.cuh kPageCells): the key caches are pools too, in the same pages as K / V - a
// session's raw key of cell c is row idx_cell(pg, c) of the raw pool, its pooled block b (kBlk cells, kBlk dividing the
// page: 256 / kBlk blocks a page) row idx_block(pg, b, kBlk) of the pooled pool.  pg: the session's page table.
constexpr int kPoolPage = 256;
__device__ __forceinline__ size_t idx_cell(const int32_t* pg, int c) {
    return (size_t) pg[c / kPoolPage] * kPoolPage + (size_t) (c % kPoolPage);
}
__device__ __forceinline__ size_t idx_block(const int32_t* pg, int b, int kBlk) {
    const int per = kPoolPage / kBlk;
    return (size_t) pg[b / per] * per + (size_t) (b % per);
}

/// raw[(P0 + t)][..] = (half) k[t][..]: grid T, 128 threads.  Batch rows (rcell): row t's cell rcell[t] of its
/// session (page table rpg[rslot[t]]).
__global__ void k_idx_store(const float* k, __half* raw, const int32_t* pos0, const int32_t* pg,
                            const int32_t* rcell = nullptr, const int32_t* const* rpg = nullptr,
                            const int32_t* rslot = nullptr) {
    const int t = blockIdx.x;
    const int cell = rcell ? rcell[t] : *pos0 + t;
    const size_t pc = idx_cell(rcell ? rpg[rslot[t]] : pg, cell);
    raw[pc * kIdxDim + threadIdx.x] = __float2half(k[(size_t) t * kIdxDim + threadIdx.x]);
}

/// The blocks this step completes: block b = P0 / kBlk + blockIdx.x when kBlk b + kBlk - 1 <= P0 + T - 1.
/// grid (T + kBlk - 1) / kBlk + 1, 128 threads.
__device__ __forceinline__ void idx_pool_block(const __half* raw, __half* pooled, const float* knorm, int b, int kBlk,
                                               int n_rot, float base, float eps, float* v, float* sh, const int32_t* pg);
__global__ void k_idx_pool(const __half* raw, __half* pooled, const float* knorm, const int32_t* pos0, int T, int kBlk,
                           int n_rot, float base, float eps, const int32_t* pg) {
    __shared__ float v[kIdxDim];
    __shared__ float sh[32];
    const int P0 = *pos0, Pl = P0 + T - 1;
    const int b = P0 / kBlk + (int) blockIdx.x;
    if (b * kBlk + kBlk - 1 > Pl) return;
    idx_pool_block(raw, pooled, knorm, b, kBlk, n_rot, base, eps, v, sh, pg);
}
/// Batch rows: row t completes a block when its cell is the block's last; that block of its session (page table
/// rpg[rslot[t]]) is pooled as k_idx_pool pools it.  grid T, 128 threads.
__global__ void k_idx_pool_rows(const __half* raw, __half* pooled, const float* knorm, const int32_t* rcell,
                                const int32_t* rslot, const int32_t* const* rpg, int kBlk, int n_rot, float base,
                                float eps) {
    __shared__ float v[kIdxDim];
    __shared__ float sh[32];
    const int t = blockIdx.x, cell = rcell[t];
    if ((cell + 1) % kBlk != 0) return;
    idx_pool_block(raw, pooled, knorm, cell / kBlk, kBlk, n_rot, base, eps, v, sh, rpg[rslot[t]]);
}
__device__ __forceinline__ void idx_pool_block(const __half* raw, __half* pooled, const float* knorm, int b, int kBlk,
                                               int n_rot, float base, float eps, float* v, float* sh, const int32_t* pg) {
    const int i = threadIdx.x;
    const size_t r0 = idx_cell(pg, b * kBlk);   // the block's cells: consecutive, in one page
    float acc = __half2float(raw[r0 * kIdxDim + i]);
    for (int j = 1; j < kBlk; ++j) acc += __half2float(raw[(r0 + j) * kIdxDim + i]);
    acc *= 1.0f / (float) kBlk;
    float ss = acc * acc;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((i & 31) == 0) sh[i >> 5] = ss;
    __syncthreads();
    ss = sh[0] + sh[1] + sh[2] + sh[3];
    v[i] = (acc * rsqrtf(ss / (float) kIdxDim + eps)) * knorm[i];
    __syncthreads();
    float o = v[i];
    const int half = n_rot / 2;
    if (i < n_rot) o = i < half ? rope_pair(v[i], v[i + half], i, n_rot, b * kBlk, base, true)
                                : rope_pair(v[i - half], v[i], i - half, n_rot, b * kBlk, base, false);
    pooled[idx_block(pg, b, kBlk) * kIdxDim + i] = __float2half(o);
}

/// qn [T][H][128] = rope(rms(q[t][h]) * qnorm) at P0 + t: grid (T, H), 128 threads.
__global__ void k_idx_q(const float* q, const float* qnorm, float* qn, const int32_t* pos0, int n_rot, float base,
                        float eps, const int32_t* rcell = nullptr) {
    __shared__ float v[kIdxDim];
    __shared__ float sh[32];
    const int t = blockIdx.x, h = blockIdx.y, H = gridDim.y, i = threadIdx.x;
    const float x = q[((size_t) t * H + h) * kIdxDim + i];
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((i & 31) == 0) sh[i >> 5] = ss;
    __syncthreads();
    ss = sh[0] + sh[1] + sh[2] + sh[3];
    v[i] = (x * rsqrtf(ss / (float) kIdxDim + eps)) * qnorm[i];
    __syncthreads();
    float o = v[i];
    const int half = n_rot / 2, pos = rcell ? rcell[t] : *pos0 + t;
    if (i < n_rot) o = i < half ? rope_pair(v[i], v[i + half], i, n_rot, pos, base, true)
                                : rope_pair(v[i - half], v[i], i - half, n_rot, pos, base, false);
    qn[((size_t) t * H + h) * kIdxDim + i] = o;
}

/// The block scores of a decode step or window (LAMINA_Q4X_SEL_MB), or of a prompt chunk's rows t0 .. t0 + gridDim.y - 1
/// (LAMINA_Q4X_SEL_PG): sc[(t - t0) * max_pools + b] for every block b < nv of row t, 64 blocks per CUDA block (grid
/// (ceil(max_pools / 64), rows), 256 threads), each block's score computed exactly as k_idx_select computes it (a warp
/// per block, lane j over dims j, j + 32, ..; the xor tree; heads in order): the same bits, spread over the GPU instead of
/// one SM a row.  Rows with nv <= n_top need no scores (they select every cell).  pooled: the pool, pg the session's page
/// table (batch rows: row t's session's, rpg[rslot[t]]).
__global__ void __launch_bounds__(256) k_idx_score(const float* qn, const __half* pooled, const int32_t* pg, float* sc_g,
                                                   int max_pools, const int32_t* pos0, int H, int kBlk, int n_top,
                                                   float wscale, int t0 = 0, const int32_t* rcell = nullptr,
                                                   const int32_t* const* rpg = nullptr, const int32_t* rslot = nullptr) {
    __shared__ float qs[4 * kIdxDim];
    const int lt = blockIdx.y, t = t0 + lt, P = rcell ? rcell[t] : *pos0 + t, nv = (P + 1) / kBlk;
    if (rcell) pg = rpg[rslot[t]];   // batch rows: the row's session
    const int base = blockIdx.x * 64;
    if (nv <= n_top || base >= nv) return;
    for (int i = threadIdx.x; i < H * kIdxDim; i += blockDim.x) qs[i] = qn[(size_t) t * H * kIdxDim + i];
    __syncthreads();
    float* sc = sc_g + (size_t) lt * max_pools;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int b = base + warp; b < min(nv, base + 64); b += 8) {
        const __half* kp = pooled + idx_block(pg, b, kBlk) * kIdxDim;
        float acc = 0.f;
        for (int h = 0; h < H; ++h) {
            float d = 0.f;
            for (int i = lane; i < kIdxDim; i += 32) d += qs[h * kIdxDim + i] * __half2float(kp[i]);
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            acc += fmaxf(d, 0.f) * wscale;
        }
        if (lane == 0) sc[b] = acc;
    }
}

/// The selection mask of row t (grid T, 512 threads, dynamic shared max_pools floats): bit c of
/// mask[t * words + c / 32] set when the row attends to cell c.  nv <= n_top: every cell up to P (dense).
__global__ void __launch_bounds__(512) k_idx_select(const float* qn, const __half* pooled, const int32_t* pg,
                                                    uint32_t* mask, int words, const int32_t* pos0, int H, int kBlk,
                                                    int n_top, float wscale, int t0 = 0, float* sc_g = nullptr,
                                                    int max_pools = 0, bool prescored = false,
                                                    const int32_t* rcell = nullptr, const int32_t* const* rpg = nullptr,
                                                    const int32_t* rslot = nullptr) {
    // the row's block scores: dynamic shared memory, or past its size (long contexts) a global scratch row
    extern __shared__ float sc_sh[];
    float* sc = sc_g ? sc_g + (size_t) blockIdx.x * max_pools : sc_sh;
    __shared__ unsigned hist[256];
    __shared__ unsigned sh_u[4];
    __shared__ int eq_off[512];
    __shared__ float qs[4 * kIdxDim];
    const int t = t0 + (int) blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int P = rcell ? rcell[t] : *pos0 + t, nv = (P + 1) / kBlk;
    if (rcell) pg = rpg[rslot[t]];   // batch rows: the row's session
    uint32_t* row = mask + (size_t) t * words;
    for (int w = tid; w < words; w += nt) row[w] = 0u;
    __syncthreads();
    auto set_cells = [&](int c0, int n) {   // cells c0 .. c0 + n - 1 (n <= 32, within one or two words)
        for (int c = c0; c < c0 + n; ++c) atomicOr(&row[c >> 5], 1u << (c & 31));
    };
    if (nv <= n_top) {   // every cell up to P
        for (int w = tid; w <= (P >> 5); w += nt) {
            const int hi = P - (w << 5);
            row[w] = hi >= 31 ? 0xffffffffu : ((1u << (hi + 1)) - 1u);
        }
        return;
    }
    // scores: a warp per block of 32 pools at a time, lane j dot over dims (prescored: k_idx_score wrote them)
    const int warp = tid >> 5, lane = tid & 31, nw = nt >> 5;
    if (!prescored)
        for (int i = tid; i < H * kIdxDim; i += nt) qs[i] = qn[(size_t) t * H * kIdxDim + i];
    __syncthreads();
    for (int b = warp; !prescored && b < nv; b += nw) {
        const __half* kp = pooled + idx_block(pg, b, kBlk) * kIdxDim;
        float acc = 0.f;
        for (int h = 0; h < H; ++h) {
            float d = 0.f;
            for (int i = lane; i < kIdxDim; i += 32) d += qs[h * kIdxDim + i] * __half2float(kp[i]);
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            acc += fmaxf(d, 0.f) * wscale;
        }
        if (lane == 0) sc[b] = acc;
    }
    __syncthreads();
    // the n_top-th largest score: radix select over the scores' bits (non-negative floats order as unsigned)
    unsigned prefix = 0u, pmask = 0u;
    int need = n_top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += nt) hist[i] = 0u;
        __syncthreads();
        for (int b = tid; b < nv; b += nt) {
            const unsigned u = __float_as_uint(sc[b]);
            if ((u & pmask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, d = 255;
            for (; d >= 0; --d) {
                if (acc + (int) hist[d] >= need) break;
                acc += (int) hist[d];
            }
            sh_u[0] = (unsigned) d;
            sh_u[1] = (unsigned) (need - acc);
        }
        __syncthreads();
        prefix |= sh_u[0] << shift;
        pmask |= 255u << shift;
        need = (int) sh_u[1];
        __syncthreads();
    }
    const unsigned thr = prefix;   // the cut's key; `need` of the pools equal to it are taken, lower index first
    // pools above the cut
    for (int b = tid; b < nv; b += nt) {
        const unsigned u = __float_as_uint(sc[b]);
        if (u > thr) set_cells(b * kBlk, kBlk);
    }
    // ties: each thread a contiguous range, an exclusive scan of their equal counts
    const int per = (nv + nt - 1) / nt, lo = tid * per, hi = min(nv, lo + per);
    int eq = 0;
    for (int b = lo; b < hi; ++b) eq += __float_as_uint(sc[b]) == thr;
    eq_off[tid] = eq;
    __syncthreads();
    if (tid == 0) {
        int run = 0;
        for (int i = 0; i < nt; ++i) {
            const int e = eq_off[i];
            eq_off[i] = run;
            run += e;
        }
    }
    __syncthreads();
    int taken = eq_off[tid];
    for (int b = lo; b < hi && taken < need; ++b)
        if (__float_as_uint(sc[b]) == thr) {
            set_cells(b * kBlk, kBlk);
            ++taken;
        }
    // the tail: cells kBlk nv .. P
    if (tid == 0 && kBlk * nv <= P) set_cells(kBlk * nv, P - kBlk * nv + 1);
}


// ---- The decode selection on the whole GPU (a port of the main engine's qsa_select.cu: multi-row scores,
// multi-block top-k, the attention's page list).  Each kernel gives the bits of the path it replaces (the parity tool
// tools/qwen35/qsa_mb_parity.cu; full logits byte-compared): L1 k_idx_score_mr (LAMINA_Q4X_SEL_MR), L2 k_idx_topk_mb
// (LAMINA_Q4X_SEL_TOPK), L3 k_sel_pages (LAMINA_Q4X_ATT_PLIST).  docs/QWEN4.md "QSA decode selection".
constexpr int kSelMaxRows = 8;   // the rows of a decode step or window (the engine's kGemmT)

/// L1: k_idx_score for every row of a decode step or window in one launch.  Grid: a fixed wave (the host's occupancy)
/// going round over the key blocks, 256 threads.  A warp takes a block b at a time: lane j loads the pooled key's dims
/// j, j + 32, j + 64, j + 96 once, and every later row on the same physical block (the rows of one session) reuses them;
/// each row's score is k_idx_score's expression - the same FMA sequence (pinned with __fmaf_rn), xor tree and head
/// order - so the same bits.  sc_g[t * max_pools + b] for every b < nv of row t; rows with nv <= n_top get none (they
/// select every cell).  T <= kSelMaxRows, H <= 4.  Batch rows: row t on its session's keys (rcell / rpg / rslot).
__global__ void __launch_bounds__(256) k_idx_score_mr(const float* qn, const __half* pooled, const int32_t* pg,
                                                      float* sc_g, int max_pools, const int32_t* pos0, int T, int H,
                                                      int kBlk, int n_top, float wscale, const int32_t* rcell = nullptr,
                                                      const int32_t* const* rpg = nullptr,
                                                      const int32_t* rslot = nullptr) {
    __shared__ float qs[kSelMaxRows * 4 * kIdxDim];
    __shared__ int s_nv[kSelMaxRows];
    __shared__ const int32_t* s_pg[kSelMaxRows];
    if ((int) threadIdx.x < T) {
        const int t = threadIdx.x, P = rcell ? rcell[t] : *pos0 + t, nv = (P + 1) / kBlk;
        s_nv[t] = nv > n_top ? nv : 0;
        s_pg[t] = rcell ? rpg[rslot[t]] : pg;
    }
    __syncthreads();
    const int nwb = (int) blockDim.x >> 5, warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    int nv_max = 0;
    for (int t = 0; t < T; ++t) nv_max = max(nv_max, s_nv[t]);
    if ((int) blockIdx.x * nwb >= nv_max) return;
    for (int i = threadIdx.x; i < T * H * kIdxDim; i += blockDim.x) qs[i] = qn[i];
    __syncthreads();
    for (int b = (int) blockIdx.x * nwb + warp; b < nv_max; b += (int) gridDim.x * nwb) {
        const __half* kp_prev = nullptr;
        float kv[kIdxDim / 32];
        for (int t = 0; t < T; ++t) {
            if (b >= s_nv[t]) continue;
            const __half* kp = pooled + idx_block(s_pg[t], b, kBlk) * kIdxDim;
            if (kp != kp_prev) {
#pragma unroll
                for (int j = 0; j < kIdxDim / 32; ++j) kv[j] = __half2float(kp[lane + 32 * j]);
                kp_prev = kp;
            }
            const float* q = qs + (size_t) t * H * kIdxDim;
            float acc = 0.f;
            for (int h = 0; h < H; ++h) {
                float d = 0.f;
#pragma unroll
                for (int j = 0; j < kIdxDim / 32; ++j) d = __fmaf_rn(q[h * kIdxDim + lane + 32 * j], kv[j], d);
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                acc = __fmaf_rn(fmaxf(d, 0.f), wscale, acc);
            }
            if (lane == 0) sc_g[(size_t) t * max_pools + b] = acc;
        }
    }
}

/// L2's per-row barrier state (device memory, zeroed at allocation; the last thread block out zeroes it again).  One
/// set per engine: its selections run on its one stream, one at a time (the grid needs every block resident).
constexpr int kTopkT = 256;                 // threads a block, one a histogram bin
constexpr int kTopkRegRows = 8;             // rows of kTopkT blocks a thread keeps in registers
constexpr int kTopkMinGroups = 32;          // 64-block groups a thread block takes at least (2,048 blocks)
constexpr int kTopkMaxCh = 32;              // thread blocks a row
struct TopkSync {
    unsigned hist[4][256];
    int eq[kTopkMaxCh];                     // a chunk's blocks equal to the cut
    unsigned arrived, left;
};
__device__ __forceinline__ unsigned topk_ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
/// until the row's A thread blocks have arrived `target` times in all
__device__ __forceinline__ void topk_barrier(unsigned* arrived, unsigned target) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(arrived, 1u);
        while (topk_ld_acquire(arrived) < target) __nanosleep(32);
    }
    __syncthreads();
}
/// The bits of word w for the cells [lo, P]
__device__ __forceinline__ uint32_t sel_word(int w, int lo, int P) {
    const int c0 = w << 5, a = max(lo, c0), b = min(P, c0 + 31);
    if (a > b) return 0u;
    const uint32_t hi = b - c0 == 31 ? 0xffffffffu : ((1u << (b - c0 + 1)) - 1u);
    return hi & ~((1u << (a - c0)) - 1u);
}

/// L2: k_idx_select's mask from prescored rows (sc_g, as k_idx_score / k_idx_score_mr write it), each row's blocks
/// split over up to kTopkMaxCh thread blocks: grid (A, T), kTopkT threads, A * T resident at once (the host sizes A).
/// The rule is k_idx_select's: the n_top largest scores' blocks (keys: the raw bits, scores are >= +0), ties at the cut
/// to the lower index, the incomplete tail block always; nv <= n_top: every cell up to P.  A row's chunks are whole
/// 64-block groups (kBlk == 4: a group is one 256-cell page, 8 mask words), so each thread block writes whole words of
/// its own; the 4 radix passes and the tie counts meet at device-memory barriers (topk_barrier).  Every one of the row's
/// `words` is written, so the mask is k_idx_select's word for word.
__global__ void __launch_bounds__(kTopkT) k_idx_topk_mb(const float* sc_g, int max_pools, uint32_t* mask, int words,
                                                        const int32_t* pos0, int n_top, TopkSync* sync,
                                                        const int32_t* rcell = nullptr) {
    constexpr int W = kTopkT / 32;
    __shared__ unsigned whist[W][256];
    __shared__ unsigned hist[256];
    __shared__ int s_e[W];
    __shared__ int s_digit, s_need, s_e0, s_last;
    const int t = blockIdx.y, c = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int P = rcell ? rcell[t] : *pos0 + t, nv = (P + 1) / 4;
    uint32_t* row = mask + (size_t) t * words;
    const int nthr = (int) gridDim.x * kTopkT;
    if (nv <= n_top) {   // every cell up to P
        for (int w = c * kTopkT + tid; w < words; w += nthr) row[w] = sel_word(w, 0, P);
        return;
    }
    const int n64 = (nv + 63) >> 6;
    const int A = min((int) gridDim.x, (n64 + kTopkMinGroups - 1) / kTopkMinGroups);
    // the words past the groups (cells from 256 n64): the tail's cells, else 0
    for (int w = 8 * n64 + c * kTopkT + tid; w < words; w += nthr) row[w] = sel_word(w, 4 * nv, P);
    if (c >= A) return;
    TopkSync& sy = sync[t];
    const int g0 = (int) ((int64_t) n64 * c / A), g1 = (int) ((int64_t) n64 * (c + 1) / A);
    const int b0 = g0 << 6, bend = g1 << 6, e1 = min(nv, bend);   // the chunk's blocks [b0, e1), its words [b0/8, bend/8)
    const int nrows = (bend - b0 + kTopkT - 1) / kTopkT;
    const float* sc = sc_g + (size_t) t * max_pools;
    uint32_t key[kTopkRegRows];
#pragma unroll
    for (int i = 0; i < kTopkRegRows; ++i) {
        const int b = b0 + i * kTopkT + tid;
        key[i] = b < e1 ? __float_as_uint(sc[b]) : 0u;
    }
    // ---- radix select, k_idx_select's: the n_top-th largest key `thr`, and `need` of the keys equal to it are taken
    unsigned prefix = 0u;
    int need = n_top;
    for (int p = 0; p < 4; ++p) {
        const int shift = 24 - 8 * p;
        const unsigned hm = p == 0 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = lane; i < 256; i += 32) whist[warp][i] = 0u;
        __syncwarp();
        int cd = -1;
        unsigned cc = 0;   // a run of one digit is added at once
        auto count = [&](uint32_t k) {
            if ((k & hm) != prefix) return;
            const int d = (int) ((k >> shift) & 255u);
            if (d != cd) {
                if (cc != 0) atomicAdd(&whist[warp][cd], cc);
                cd = d;
                cc = 0;
            }
            ++cc;
        };
#pragma unroll
        for (int i = 0; i < kTopkRegRows; ++i)
            if (b0 + i * kTopkT + tid < e1) count(key[i]);
        for (int i = kTopkRegRows; i < nrows; ++i) {
            const int b = b0 + i * kTopkT + tid;
            if (b < e1) count(__float_as_uint(sc[b]));
        }
        if (cc != 0) atomicAdd(&whist[warp][cd], cc);
        __syncthreads();
        unsigned s = 0;
#pragma unroll
        for (int w = 0; w < W; ++w) s += whist[w][tid];
        if (A > 1) {
            if (s != 0) atomicAdd(&sy.hist[p][tid], s);
            topk_barrier(&sy.arrived, (unsigned) A * (unsigned) (p + 1));
            s = __ldcg(&sy.hist[p][tid]);
        }
        hist[tid] = s;
        __syncthreads();
        if (warp == 0) {
            // the largest digit d with (keys with a digit >= d) >= need; lane l holds the bins 255 - 8l down to 248 - 8l
            unsigned v[8], sum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = hist[255 - (lane * 8 + i)];
                sum += v[i];
            }
            unsigned incl = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            unsigned run = incl - sum;
            int below = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                run += v[i];
                if (run < (unsigned) need) ++below;
            }
            for (int o = 16; o > 0; o >>= 1) below += __shfl_xor_sync(0xffffffffu, below, o);
            const int digit = 255 - below;
            unsigned gt = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (255 - (lane * 8 + i) > digit) gt += v[i];
            for (int o = 16; o > 0; o >>= 1) gt += __shfl_xor_sync(0xffffffffu, gt, o);
            if (lane == 0) {
                s_digit = digit;
                s_need = need - (int) gt;
            }
        }
        __syncthreads();
        prefix |= (unsigned) s_digit << shift;
        need = s_need;
    }
    const unsigned thr = prefix;
    // ---- the chunk's keys equal to thr; the chunks' before it (the ties go to the lower index)
    int eq = 0;
#pragma unroll
    for (int i = 0; i < kTopkRegRows; ++i)
        if (b0 + i * kTopkT + tid < e1) eq += key[i] == thr;
    for (int i = kTopkRegRows; i < nrows; ++i) {
        const int b = b0 + i * kTopkT + tid;
        if (b < e1) eq += __float_as_uint(sc[b]) == thr;
    }
    for (int o = 16; o > 0; o >>= 1) eq += __shfl_xor_sync(0xffffffffu, eq, o);
    if (lane == 0) s_e[warp] = eq;
    __syncthreads();
    if (A > 1) {
        if (tid == 0) {
            int e = 0;
            for (int w = 0; w < W; ++w) e += s_e[w];
            sy.eq[c] = e;
        }
        topk_barrier(&sy.arrived, (unsigned) A * 5u);
        if (tid == 0) {
            int e0 = 0;
            for (int k = 0; k < c; ++k) e0 += __ldcg(&sy.eq[k]);
            s_e0 = e0;
            s_last = atomicAdd(&sy.left, 1u) == (unsigned) A - 1;   // every thread block is past the last barrier
        }
        __syncthreads();
        if (s_last) {   // the state back to zero for the next call
            for (int i = tid; i < 4 * 256; i += kTopkT) (&sy.hist[0][0])[i] = 0u;
            if (tid == 0) {
                sy.arrived = 0u;
                sy.left = 0u;
            }
        }
    } else if (tid == 0) {
        s_e0 = 0;
    }
    __syncthreads();
    // ---- the chunk's words, a row of kTopkT blocks at a time: a warp's 32 blocks are 4 words (4 cells a block)
    int e_run = s_e0;
    const unsigned lt = (1u << lane) - 1u;
    for (int i = 0; i < nrows; ++i) {
        const int b = b0 + i * kTopkT + tid;
        const bool in = b < e1;
        uint32_t k = 0u;
#pragma unroll
        for (int r = 0; r < kTopkRegRows; ++r)
            if (r == i) k = key[r];
        if (i >= kTopkRegRows && in) k = __float_as_uint(sc[b]);
        const bool g = in && k > thr, e = in && k == thr;
        const unsigned me = __ballot_sync(0xffffffffu, e);
        if (lane == 0) s_e[warp] = __popc(me);
        __syncthreads();
        int eb = e_run, re = 0;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            if (w < warp) eb += s_e[w];
            re += s_e[w];
        }
        __syncthreads();   // s_e is the next row's
        eb += __popc(me & lt);
        const unsigned ms = __ballot_sync(0xffffffffu, g || (e && eb < need));
        const int bw = b0 + i * kTopkT + warp * 32;   // the warp's first block
        if (lane < 4 && bw < bend) {
            const int w = (bw >> 3) + lane;   // its blocks 8 lane .. 8 lane + 7: cells 32 w .. 32 w + 31
            if (w < words) {
                const unsigned by = (ms >> (8 * lane)) & 255u;
                uint32_t bits = 0u;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if ((by >> j) & 1u) bits |= 0xfu << (4 * j);
                row[w] = bits | sel_word(w, 4 * nv, P);
            }
        }
        e_run += re;
    }
}

/// L3: the attention's page list - the ascending pages (kPoolPage cells) where some row selects a cell at or before
/// its position: one list for a window's rows (grid 1), or a list a row (batch rows, rcell: grid T).  1024 threads.
/// list[li * stride + i], count[li].  A page off the list has no selected cell for any of the rows, so k_attn_dec's
/// walk over it skips every tile (m = -inf, l = 0, acc = +0) and k_attn_merge adds only +0 for it.  A row selects at
/// most n_top blocks and the tail (each within one page), so a list holds at most rows (n_top + 1) pages: `cap`, which
/// sizes k_attn_dec's grid; past it the kernel stops the run (__trap) rather than drop a page.
__global__ void __launch_bounds__(1024) k_sel_pages(const uint32_t* sel, int words, const int32_t* pos0, int T,
                                                    const int32_t* rcell, int n_pages, int cap, int32_t* list,
                                                    int32_t* count, int stride) {
    __shared__ int ws[32];
    __shared__ int s_run;
    const int li = blockIdx.x, r0 = rcell ? li : 0, r1 = rcell ? li + 1 : T;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (threadIdx.x == 0) s_run = 0;
    __syncthreads();
    for (int q0 = 0; q0 < n_pages; q0 += blockDim.x) {
        const int p = q0 + threadIdx.x;
        bool on = false;
        if (p < n_pages)
            for (int t = r0; t < r1 && !on; ++t) {
                const int P = rcell ? rcell[t] : *pos0 + t;
                if (p * kPoolPage > P) continue;
                const uint32_t* wr = sel + (size_t) t * words;
                for (int k = p * (kPoolPage / 32); k < min(words, (p + 1) * (kPoolPage / 32)) && !on; ++k) on = wr[k] != 0u;
            }
        const unsigned bal = __ballot_sync(0xffffffffu, on);
        if (lane == 0) ws[warp] = __popc(bal);
        __syncthreads();
        int before = 0, tot = 0;
        for (int w = 0; w < nw; ++w) {
            if (w < warp) before += ws[w];
            tot += ws[w];
        }
        const int idx = s_run + before + __popc(bal & ((1u << lane) - 1u));
        if (on && idx < cap) list[(size_t) li * stride + idx] = p;
        __syncthreads();
        if (threadIdx.x == 0) s_run += tot;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (s_run > cap) __trap();
        count[li] = s_run;
    }
}

}  // namespace q4x

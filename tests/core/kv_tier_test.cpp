// tests/core/kv_tier_test.cpp - the K/V tiers (LAMINA_KV_NEAR_CELLS, docs/KV_TIERS.md).
//
// One QSA state all in VRAM (the reference) and one whose cells past `near` are pinned host memory mapped into the same
// virtual range.  With the same bytes written into both: the bytes read back the same on both sides of the boundary,
// the decode attention (qsa_decode_attn_batch, with and without the gate) and the prompt attention (qsa_prefill_attn)
// over selections that cross the boundary give bit-identical outputs, device-to-device copies across the boundary
// work both ways, and qsa_state_zero zeroes the host tier.  262,144 cells, so the scale arrays (16 B a cell) span two
// chunks and have a host part too.  A state no longer than `near` is not tiered, and the elastic K/V and a
// KvTierPause turn the tiers off.  Needs a CUDA GPU with virtual memory management and host-NUMA chunks; exits 77
// (skipped) without them.  The host run requires "kv_tier_test OK" in the output (77 counts as a pass in ctest).
#include "lamina/core/geometry.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/layout.hpp"
#include "lamina/core/session.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace lamina::core;
namespace K = lamina::kernels;

namespace {
int failures = 0;
void need(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
template <class T> T* dev(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return nullptr;
    return p;
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0 || !vmm_available()) {
        std::printf("kv_tier_test: no CUDA GPU with virtual memory management: skipped\n");
        return 77;
    }
    const char* nv = std::getenv("LAMINA_KV_FAR_NODE");
    const int node = nv != nullptr && nv[0] != '\0' ? std::atoi(nv) : 0;
    if (const VmmChunk h = vmm_chunk_new_host(node); h == 0) {
        std::printf("kv_tier_test: no host-NUMA chunk on node %d: skipped\n", node);
        return 77;
    } else {
        vmm_chunk_free(h);
    }
    const ModelGeometry g;
    const K::QsaShapes s = qsa_shapes(g);
    const int64_t max_cells = 262144, near = 4096;
    const KvFormat kv = KvFormat::Int8;

    // ---- sizes: the tiered state's arena leaves the K/V out; a state no longer than `near` is not tiered
    qsa_set_kv_tiers(0, node);
    const uint64_t ref_bytes = qsa_state_bytes(g, max_cells, true, kv), short_ref = qsa_state_bytes(g, near, true, kv);
    qsa_set_kv_tiers(near, node);
    need(qsa_kv_tier_near() == near, "the tiers are on");
    const uint64_t tier_bytes = qsa_state_bytes(g, max_cells, true, kv);
    need(ref_bytes - tier_bytes >= (uint64_t) max_cells * qsa_kv_cell_bytes(g, kv), "the tiered arena leaves the K/V out");
    need(qsa_state_bytes(g, near, true, kv) == short_ref, "a state of `near` cells is not tiered");
    qsa_set_kv_elastic(true, 1024);
    need(qsa_state_bytes(g, max_cells, true, kv) != tier_bytes, "the elastic K/V turns the tiers off");
    qsa_set_kv_elastic(false, 0);
    {
        const KvTierPause pause(true);
        need(qsa_state_bytes(g, max_cells, true, kv) == ref_bytes, "a KvTierPause turns the tiers off");
    }
    need(qsa_state_bytes(g, max_cells, true, kv) == tier_bytes, "the tiers are back after the pause");

    // ---- the two states
    qsa_set_kv_tiers(0, node);
    uint8_t* ra = dev<uint8_t>(ref_bytes);
    QsaState R;
    need(ra != nullptr && qsa_state_init(g, max_cells, ra, R, nullptr, kv) != 0, "the reference state");
    qsa_set_kv_tiers(near, node);
    uint8_t* ta = dev<uint8_t>(tier_bytes);
    QsaState T;
    need(ta != nullptr && qsa_state_init(g, max_cells, ta, T, nullptr, kv) != 0, "the tiered state");
    if (failures) return 1;
    need(qsa_kv_tier_device_bytes() > 0 && qsa_kv_tier_host_bytes() > qsa_kv_tier_device_bytes(),
         "the tiered state holds VRAM and more host memory");
    need((uint8_t*) T.k_q < ta || (uint8_t*) T.k_q >= ta + tier_bytes, "the tiered codes are outside the arena");
    std::printf("kv_tier_test: near %lld of %lld cells; %.1f MiB VRAM, %.1f MiB host (node %d)\n", (long long) near,
                (long long) max_cells, qsa_kv_tier_device_bytes() / 1048576.0, qsa_kv_tier_host_bytes() / 1048576.0, node);

    // ---- the same bytes into both: random codes, small positive FP16 scales
    const std::vector<KvArray> ar = qsa_kv_arrays(R, g), at = qsa_kv_arrays(T, g);
    need(ar.size() == 4 && at.size() == 4, "four INT8 arrays each");
    const size_t rows = (size_t) R.n_pages * s.n_head_kv * s.page_size;
    std::mt19937_64 rng(20261123);
    std::vector<std::vector<uint8_t>> host(ar.size());
    for (size_t i = 0; i < ar.size() && i < at.size(); ++i) {
        need(ar[i].row_bytes == at[i].row_bytes, "the same row bytes");
        const bool scale = ar[i].data == (void*) R.k_scale || ar[i].data == (void*) R.v_scale;
        std::vector<uint8_t>& h = host[i];
        h.resize(rows * ar[i].row_bytes);
        if (scale) {
            uint16_t* p = (uint16_t*) h.data();
            for (size_t k = 0; k < h.size() / 2; ++k) p[k] = (uint16_t) (0x1C00 + rng() % 0x400);   // 2^-8 .. 2^-7
        } else {
            for (uint8_t& b : h) b = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        }
        need(cudaMemcpy(ar[i].data, h.data(), h.size(), cudaMemcpyHostToDevice) == cudaSuccess, "write the reference");
        need(cudaMemcpy(at[i].data, h.data(), h.size(), cudaMemcpyHostToDevice) == cudaSuccess, "write the tiered state");
        // read back the whole array
        std::vector<uint8_t> back(h.size());
        need(cudaMemcpy(back.data(), at[i].data, back.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                 std::memcmp(back.data(), h.data(), h.size()) == 0,
             "the tiered array reads back whole");
    }
    // device-to-device copies across the first chunk boundary of the codes (VRAM | host), both ways
    {
        const uint64_t G = vmm_granularity(), span = 4 * G;
        uint8_t* buf = dev<uint8_t>((size_t) span);
        std::vector<uint8_t> back((size_t) span);
        uint8_t* src = (uint8_t*) at[0].data + G / 2;   // half a chunk in VRAM, the rest on the host
        need(buf != nullptr && cudaMemcpyAsync(buf, src, span, cudaMemcpyDeviceToDevice, nullptr) == cudaSuccess &&
                 cudaMemcpy(back.data(), buf, span, cudaMemcpyDeviceToHost) == cudaSuccess &&
                 std::memcmp(back.data(), host[0].data() + G / 2, span) == 0,
             "a copy out of both tiers");
        need(cudaMemsetAsync(buf, 0x5A, span, nullptr) == cudaSuccess &&
                 cudaMemcpyAsync(src, buf, span, cudaMemcpyDeviceToDevice, nullptr) == cudaSuccess &&
                 cudaMemcpy(back.data(), src, span, cudaMemcpyDeviceToHost) == cudaSuccess &&
                 std::all_of(back.begin(), back.end(), [](uint8_t b) { return b == 0x5A; }),
             "a copy into both tiers");
        need(cudaMemcpy(src, host[0].data() + G / 2, span, cudaMemcpyHostToDevice) == cudaSuccess, "restore the bytes");
        cudaFree(buf);
    }
    std::vector<int32_t> tab_r((size_t) R.n_pages), tab_t((size_t) T.n_pages);
    need(T.n_pages == R.n_pages, "the same pages");
    cudaMemcpy(tab_r.data(), R.page_table, tab_r.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tab_t.data(), T.page_table, tab_t.size() * 4, cudaMemcpyDeviceToHost);
    need(tab_r == tab_t, "the same page table (the identity)");
    if (failures) return 1;

    // ---- attention: 4 queries at position 200000, each over its 2,051 selected sorted distinct cells from both tiers
    // (codes: VRAM below `near`; scales: VRAM below 131072, one 2 MiB chunk of 16 B cells)
    // the capacity the engine sizes its selections with (verify.cpp): top-k cells plus an incomplete block, 2,051
    const int64_t n_q = 4, pos = 200000, cap = K::qsa_selection_width(K::kTopkMaxCells, s), HD = 256;
    std::vector<int32_t> step((size_t) (n_q * K::kStepCount));
    for (int64_t q = 0; q < n_q; ++q) K::qsa_step_fill(step.data() + q * K::kStepCount, pos, s);
    const int32_t width = step[K::kStepWidth];
    need(width > 0 && width <= cap, "the selection width fits the capacity");
    if (failures) return 1;
    std::vector<int32_t> ids((size_t) (n_q * cap), 0);
    for (int64_t q = 0; q < n_q; ++q) {
        // query 0 holds both edges of the boundary and the newest cell; the rest are distinct random cells
        std::vector<int32_t> all, pick;
        for (int32_t c = 0; c <= pos; ++c) all.push_back(c);
        std::shuffle(all.begin(), all.end(), rng);
        if (q == 0) pick = {(int32_t) near - 1, (int32_t) near, 131071, 131072, (int32_t) pos};
        for (size_t k = 0; (int32_t) pick.size() < width && k < all.size(); ++k)
            if (std::find(pick.begin(), pick.end(), all[k]) == pick.end()) pick.push_back(all[k]);
        std::sort(pick.begin(), pick.end());
        std::copy(pick.begin(), pick.end(), ids.begin() + q * cap);
        need(pick.front() < near && pick.back() >= 131072, "the selection crosses both boundaries");
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> qh((size_t) (n_q * s.n_head * HD)), gate((size_t) (n_q * s.n_head * 2 * HD));
    for (float& v : qh) v = nd(rng);
    for (float& v : gate) v = nd(rng);
    int32_t* d_step = dev<int32_t>(step.size());
    int32_t* d_ids = dev<int32_t>(ids.size());
    float* d_q = dev<float>(qh.size());
    float* d_gate = dev<float>(gate.size());
    const uint64_t sc = (uint64_t) n_q * K::qsa_decode_attn_scratch_floats(cap, s);
    float* d_scratch = dev<float>(sc);
    float* out_r = dev<float>(qh.size());
    float* out_t = dev<float>(qh.size());
    need(d_step && d_ids && d_q && d_gate && d_scratch && out_r && out_t, "test buffers");
    if (failures) return 1;
    cudaMemcpy(d_step, step.data(), step.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, qh.data(), qh.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gate, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice);
    const auto same = [&](const char* what) {
        std::vector<float> a(qh.size()), b(qh.size());
        const bool ok = cudaDeviceSynchronize() == cudaSuccess &&
                        cudaMemcpy(a.data(), out_r, a.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                        cudaMemcpy(b.data(), out_t, b.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        bool nonzero = false;
        for (const float v : a) nonzero |= v != 0.f;
        need(ok && nonzero && std::memcmp(a.data(), b.data(), a.size() * 4) == 0, what);
    };
    for (const bool gated : {false, true}) {
        cudaMemset(out_r, 0, qh.size() * 4);
        cudaMemset(out_t, 0xFF, qh.size() * 4);
        K::qsa_decode_attn_batch(d_q, qsa_attn_pools(R), d_ids, d_step, cap, s, d_scratch, out_r, n_q, nullptr,
                                 gated ? d_gate : nullptr);
        K::qsa_decode_attn_batch(d_q, qsa_attn_pools(T), d_ids, d_step, cap, s, d_scratch, out_t, n_q, nullptr,
                                 gated ? d_gate : nullptr);
        same(gated ? "decode attention (gated): tiered == all-VRAM, bitwise" : "decode attention: tiered == all-VRAM, bitwise");
    }
    cudaMemset(out_r, 0, qh.size() * 4);
    cudaMemset(out_t, 0xFF, qh.size() * 4);
    K::qsa_prefill_attn(d_q, qsa_attn_pools(R), d_ids, d_step, cap, s, out_r, n_q, nullptr);
    K::qsa_prefill_attn(d_q, qsa_attn_pools(T), d_ids, d_step, cap, s, out_t, n_q, nullptr);
    same("prompt attention: tiered == all-VRAM, bitwise");

    // ---- qsa_state_zero zeroes both tiers
    qsa_state_zero(T, g, nullptr);
    need(cudaDeviceSynchronize() == cudaSuccess, "zero the tiered state");
    for (const KvArray& a : at) {
        std::vector<uint8_t> back(rows * a.row_bytes, 0xEE);
        need(cudaMemcpy(back.data(), a.data, back.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                 std::all_of(back.begin(), back.end(), [](uint8_t b) { return b == 0; }),
             "qsa_state_zero zeroes the whole tiered array");
    }

    // ---- bounded zeroing (LAMINA_KV_ZERO_BOUNDED): qsa_state_zero_cells, then session_zero_bounded and kv_dirty
    // rows of cells [c0, c1) of every array of `st` (both KV heads) set to random bytes, the other rows left as they are
    const auto scribble = [&](const QsaState& st, int64_t c0, int64_t c1, bool codes_only) {
        for (const KvArray& a : qsa_kv_arrays(st, g)) {
            if (codes_only && a.row_bytes < 64) continue;   // (the code arrays: 256 B rows; the scales: 8 B)
            const size_t rb = (size_t) a.row_bytes, n = (size_t) st.n_pages * s.n_head_kv * s.page_size * rb;
            std::vector<uint8_t> h(n);
            need(cudaMemcpy(h.data(), a.data, n, cudaMemcpyDeviceToHost) == cudaSuccess, "read an array back");
            for (int64_t c = c0; c < c1; ++c)
                for (int64_t hh = 0; hh < s.n_head_kv; ++hh) {
                    uint8_t* r = h.data() + (size_t) (((c / s.page_size) * s.n_head_kv + hh) * s.page_size + c % s.page_size) * rb;
                    for (size_t b = 0; b < rb; ++b) r[b] = (uint8_t) (1 + rng() % 255);   // never 0
                }
            need(cudaMemcpy(a.data, h.data(), n, cudaMemcpyHostToDevice) == cudaSuccess, "write an array");
        }
    };
    // whether every byte of the array is zero; `nonzero_from`: or else whether the rows of cells [from, to) are the
    // only ones that are not (each of their bytes non-zero)
    const auto zero_but = [&](const QsaState& st, const KvArray& a, int64_t from, int64_t to) {
        const size_t rb = (size_t) a.row_bytes, n = (size_t) st.n_pages * s.n_head_kv * s.page_size * rb;
        std::vector<uint8_t> h(n, 0xEE);
        if (cudaMemcpy(h.data(), a.data, n, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        for (size_t row = 0; row < n / rb; ++row) {
            const int64_t c = (int64_t) ((row / (size_t) (s.n_head_kv * s.page_size)) * s.page_size + row % s.page_size);
            const bool kept = c >= from && c < to;
            for (size_t b = 0; b < rb; ++b)
                if ((h[row * rb + b] != 0) != kept) return false;
        }
        return true;
    };
    {
        // the tiered state: cells [0, 140003) written (past the scale arrays' VRAM chunk at 131,072, mid-page), zeroed
        // with that bound: every byte of every array zero
        const int64_t c = 140003;
        scribble(T, 0, c, false);
        qsa_state_zero_cells(T, g, c, nullptr);
        need(cudaDeviceSynchronize() == cudaSuccess, "bounded zeroing");
        for (const KvArray& a : at) need(zero_but(T, a, 0, 0), "qsa_state_zero_cells below the written cells: all zero");
        // the bound is a bound: host-tier rows past it stay (the VRAM chunks are zeroed whole, the cells below it too)
        scribble(T, 0, 100, false);
        scribble(T, 200000, 200010, true);
        scribble(T, 2000, 2010, false);   // VRAM tier, past the bound: zeroed (the VRAM chunks whole)
        qsa_state_zero_cells(T, g, 100, nullptr);
        need(cudaDeviceSynchronize() == cudaSuccess, "bounded zeroing (sensitivity)");
        for (const KvArray& a : at)
            need(zero_but(T, a, a.row_bytes < 64 ? 0 : 200000, a.row_bytes < 64 ? 0 : 200010),
                 "qsa_state_zero_cells: the VRAM tier whole, the host tier only below the bound");
        qsa_state_zero(T, g, nullptr);
        // a state that is not tiered, and a bound at or past the end: qsa_state_zero itself
        scribble(R, 0, 10, false);
        scribble(R, 250000, 250010, false);
        qsa_state_zero_cells(R, g, 10, nullptr);
        scribble(T, 250000, 250010, false);
        qsa_state_zero_cells(T, g, max_cells, nullptr);
        need(cudaDeviceSynchronize() == cudaSuccess, "whole zeroing through qsa_state_zero_cells");
        for (const KvArray& a : ar) need(zero_but(R, a, 0, 0), "an untiered state: qsa_state_zero_cells zeroes it whole");
        for (const KvArray& a : at) need(zero_but(T, a, 0, 0), "a bound at the end: the whole tiered array");
    }
    {
        // a session of 16,384 cells (near 4,096: every QSA state tiered): the mark through session_zero, the writers'
        // note and session_zero_bounded
        qsa_set_kv_format(kv);
        const int64_t sc = 16384;
        const uint64_t sb = session_bytes(g, sc);
        uint8_t* sa = dev<uint8_t>(sb);
        SessionState S;
        need(sa != nullptr && session_init(g, sc, 10, sa, S) != 0, "a tiered session");
        if (!failures) {
            need(S.kv_dirty == INT64_MAX && S.qsa_states[0].kv_tiered, "a new session's mark is unknown; its states tiered");
            const auto all_zero = [&](int64_t from, int64_t to, int64_t only_state) {
                bool ok = cudaDeviceSynchronize() == cudaSuccess;
                for (int64_t i = 0; i < g.n_qsa_layers(); ++i)
                    for (const KvArray& a : qsa_kv_arrays(S.qsa_states[i], g)) {
                        const bool keep = i == only_state && a.row_bytes >= 64;
                        ok = ok && zero_but(S.qsa_states[i], a, keep ? from : 0, keep ? to : 0);
                    }
                return ok;
            };
            for (int64_t i = 0; i < g.n_qsa_layers(); ++i) scribble(S.qsa_states[i], 9000, 9100, false);
            session_zero_bounded(S, g, nullptr, nullptr);   // unknown mark: a whole zeroing
            need(all_zero(0, 0, -1) && S.kv_dirty == 0, "session_zero_bounded with an unknown mark zeroes everything");
            // the writers' note: cells [0, 9001) of every state written and noted
            for (int64_t i = 0; i < g.n_qsa_layers(); ++i) scribble(S.qsa_states[i], 0, 9001, false);
            session_kv_note(S, 9001);
            session_kv_note(S, 5000);   // (a lower note keeps the higher mark)
            need(S.kv_dirty == 9001, "the note raises the mark and never lowers it");
            session_zero_bounded(S, g, nullptr, nullptr);
            need(all_zero(0, 0, -1) && S.kv_dirty == 0, "session_zero_bounded after noted writes: every K/V byte zero");
            // a write the note does not cover stays in the host tier (so the test sees the bound), a full zero clears it
            scribble(S.qsa_states[3], 0, 50, false);
            scribble(S.qsa_states[3], 12000, 12050, true);
            session_kv_note(S, 50);
            session_zero_bounded(S, g, nullptr, nullptr);
            need(all_zero(12000, 12050, 3), "session_zero_bounded zeroes the host tier only below the mark");
            session_zero(S, g, nullptr, nullptr);
            need(all_zero(0, 0, -1) && S.kv_dirty == 0, "session_zero zeroes everything and sets the mark to 0");
            std::printf("kv_tier_test: bounded zeroing: state bytewise at 262,144 cells, session mark at 16,384 cells\n");
        }
        session_free(S, g);
        cudaFree(sa);
    }

    cudaFree(d_step); cudaFree(d_ids); cudaFree(d_q); cudaFree(d_gate); cudaFree(d_scratch); cudaFree(out_r);
    cudaFree(out_t); cudaFree(ra); cudaFree(ta);
    if (failures) {
        std::fprintf(stderr, "kv_tier_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("kv_tier_test OK\n");
    return 0;
}

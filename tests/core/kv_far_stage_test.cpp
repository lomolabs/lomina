// tests/core/kv_far_stage_test.cpp - the K/V far stage (LAMINA_KV_FAR_STAGE, docs/KV_TIERS.md).
//
// The prompt path's sequence for one QSA layer and one chunk, run twice over the same bytes: on a reference state all in
// VRAM (appends and attention in place, as with the switch off), and on a tiered state through the stage (the cells
// before the chunk loaded into the stage, every sub-chunk appended and attended on the stage view, the chunk's cells
// stored back).  The chunk starts and ends inside a page and crosses the near tier's edge (and, at 262,144 INT8 cells,
// the scale arrays' first VRAM chunk at cell 131,072); the stage starts filled with poison (NaN scales and NaN FP16
// values), and the cells past the chunk hold a sentinel.  Required: every attention output bitwise equal to the
// reference's, finite and non-zero; after the store every K/V array of the tiered state bytewise equal to the
// reference's (history, chunk, partial pages and sentinel).  Also: the copy writes exactly the rows of the cells it is
// given (single partial page, two partial pages around whole ones, empty range), the view's arrays are the stage's in
// qsa_kv_arrays order, the array sizes add up, and kv_tiered is set only on a tiered state.  Formats INT8 (262,144
// cells), K8V4, Q4 and FP16 (65,536 cells).  The append is the prompt path's own (prefill/kernels.hpp kv_append,
// kv_append_q4_rows), as prefill.cpp's append_kv calls it.  Needs a CUDA GPU with virtual memory management and
// host-NUMA chunks; exits 77 (skipped) without them.  The host run requires "kv_far_stage_test OK" in the output.
#include "lamina/core/geometry.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/kernels/kv_q4.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_decode_attn.hpp"
#include "lamina/prefill/kernels.hpp"
#include "lamina/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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
void need(bool ok, const char* what, const char* fmt_name = "") {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s]: %s\n", fmt_name, what);
        ++failures;
    }
}
template <class T> T* dev(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return nullptr;
    return p;
}
const char* name_of(KvFormat kv) {
    switch (kv) {
    case KvFormat::Int8: return "int8";
    case KvFormat::K8V4: return "k8v4";
    case KvFormat::Q4: return "q4_0";
    default: return "f16";
    }
}
// prefill.cpp's append_kv, verbatim in its calls: K and V of T cells from pos0 into the state's pools
void append_kv(const QsaState& st, const float* Kr, const float* Vr, int64_t T, int64_t pos0, const K::QsaShapes& s) {
    using K::kv_append_q4_rows;
    using lamina::prefill::kv_append;
    switch (st.kv) {
    case KvFormat::Q4:
        kv_append_q4_rows(st.k_q4, st.k_q4s, st.v_q4, st.v_q4s, st.page_table, pos0, T, Kr, Vr, 512, s, nullptr);
        break;
    case KvFormat::K8V4:
        kv_append(Kr, Vr, T, pos0, st.page_table, s.page_size, nullptr, nullptr, st.k_q, nullptr, st.k_scale, nullptr,
                  nullptr, 1);
        kv_append_q4_rows(nullptr, nullptr, st.v_q4, st.v_q4s, st.page_table, pos0, T, Kr, Vr, 512, s, nullptr);
        break;
    default:
        kv_append(Kr, Vr, T, pos0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                  st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, nullptr);
    }
}
// what an array holds: codes (any byte), FP16 scales (small positive) or FP16 values (small, finite)
enum class Kind { Codes, Scales, Halves };
Kind kind_of(const QsaState& st, const void* p) {
    if (p == st.k_scale || p == st.v_scale || p == st.k_q4s || p == st.v_q4s) return Kind::Scales;
    if (p == st.k_pool || p == st.v_pool) return Kind::Halves;
    return Kind::Codes;
}
// the row of cell c, KV head h, with the identity page table: (page * n_head_kv + h) * page_size + c % page_size
size_t row_of(int64_t c, int64_t h, const K::QsaShapes& s) {
    return (size_t) (((c / s.page_size) * s.n_head_kv + h) * s.page_size + c % s.page_size);
}
std::vector<uint8_t> read(const void* p, size_t n) {
    std::vector<uint8_t> h(n, 0xCD);
    if (cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost) != cudaSuccess) h.assign(n, 0xCD);
    return h;
}

struct Case {
    KvFormat kv;
    int64_t max_cells, p0, T;
};

void run_case(const Case& c, int node, std::mt19937_64& rng) {
    const ModelGeometry g;
    const K::QsaShapes s = qsa_shapes(g);
    const char* fn = name_of(c.kv);
    const int64_t near = 4096, HD = 256, SUBT = 2048;   // SUBT: prefill.cpp's sub-chunk
    // ---- the reference (all VRAM) and the tiered state, both zeroed
    qsa_set_kv_tiers(0, node);
    const uint64_t ref_bytes = qsa_state_bytes(g, c.max_cells, true, c.kv);
    uint8_t* ra = dev<uint8_t>(ref_bytes);
    QsaState R;
    need(ra != nullptr && qsa_state_init(g, c.max_cells, ra, R, nullptr, c.kv) != 0, "the reference state", fn);
    qsa_set_kv_tiers(near, node);
    const uint64_t tier_bytes = qsa_state_bytes(g, c.max_cells, true, c.kv);
    uint8_t* ta = dev<uint8_t>(tier_bytes);
    QsaState S;
    need(ta != nullptr && qsa_state_init(g, c.max_cells, ta, S, nullptr, c.kv) != 0, "the tiered state", fn);
    if (failures) return;
    need(S.kv_tiered && !R.kv_tiered, "kv_tiered on the tiered state only", fn);
    qsa_state_zero(R, g, nullptr);
    qsa_state_zero(S, g, nullptr);
    need(cudaDeviceSynchronize() == cudaSuccess, "zero both states", fn);

    const std::vector<KvArray> ar = qsa_kv_arrays(R, g), as = qsa_kv_arrays(S, g);
    const std::vector<uint64_t> sizes = qsa_kv_array_bytes(S, g);
    need(ar.size() == as.size() && as.size() == sizes.size() && !sizes.empty() && sizes.size() <= 4,
         "the same arrays, one size each", fn);
    if (failures) return;
    uint64_t total = 0;
    for (const uint64_t b : sizes) total += b;
    need(total == (uint64_t) S.n_pages * s.page_size * qsa_kv_cell_bytes(g, c.kv), "the stage holds every cell", fn);
    const size_t rows = (size_t) S.n_pages * s.n_head_kv * s.page_size;

    // ---- the same history in both: cells [0, p0) random, a sentinel at [p0 + T, p0 + T + 7), zeros elsewhere
    std::vector<std::vector<uint8_t>> img(ar.size());
    for (size_t i = 0; i < ar.size(); ++i) {
        const size_t rb = (size_t) ar[i].row_bytes;
        need(rb == as[i].row_bytes && sizes[i] == rows * rb, "row bytes and array bytes", fn);
        const Kind k = kind_of(R, ar[i].data);
        std::vector<uint8_t>& h = img[i];
        h.assign(rows * rb, 0);
        auto fill_row = [&](size_t r) {
            uint8_t* p = h.data() + r * rb;
            if (k == Kind::Codes) {
                for (size_t b = 0; b < rb; ++b) p[b] = (uint8_t) rng();
            } else {
                uint16_t* u = (uint16_t*) p;
                for (size_t e = 0; e < rb / 2; ++e)
                    u[e] = k == Kind::Scales ? (uint16_t) (0x1C00 + rng() % 0x400)                         // 2^-8 .. 2^-7
                                             : (uint16_t) ((rng() & 0x8000) | (0x2C00 + rng() % 0x800));   // +-2^-4 ..
            }
        };
        for (int64_t cell = 0; cell < c.p0; ++cell)
            for (int64_t hh = 0; hh < s.n_head_kv; ++hh) fill_row(row_of(cell, hh, s));
        for (int64_t cell = c.p0 + c.T; cell < std::min(c.max_cells, c.p0 + c.T + 7); ++cell)
            for (int64_t hh = 0; hh < s.n_head_kv; ++hh) std::memset(h.data() + row_of(cell, hh, s) * rb, 0x5A, rb);
        need(cudaMemcpy(ar[i].data, h.data(), h.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemcpy(as[i].data, h.data(), h.size(), cudaMemcpyHostToDevice) == cudaSuccess,
             "write the history", fn);
    }

    // ---- the stage, poisoned: 0xFF is -1 as a code and NaN as an FP16 scale or value
    std::vector<uint8_t*> stage(4, nullptr);
    for (size_t i = 0; i < sizes.size(); ++i) {
        stage[i] = dev<uint8_t>((size_t) sizes[i]);
        need(stage[i] != nullptr && cudaMemset(stage[i], 0xFF, (size_t) sizes[i]) == cudaSuccess, "the stage", fn);
    }
    if (failures) return;
    const QsaState view = qsa_kv_stage_view(S, stage.data());
    {
        const std::vector<KvArray> av = qsa_kv_arrays(view, g);
        bool order = av.size() == sizes.size();
        for (size_t i = 0; order && i < av.size(); ++i) order = av[i].data == (void*) stage[i] && av[i].row_bytes == as[i].row_bytes;
        need(order, "the view's arrays are the stage's, in qsa_kv_arrays order", fn);
        need(view.page_table == S.page_table && view.idx_pooled == S.idx_pooled && !view.kv_tiered,
             "the view keeps the state's page table and indexer", fn);
    }

    // ---- the copy writes exactly the rows of its cells (into a second poisoned buffer, from the reference)
    {
        const size_t i = 0, rb = (size_t) ar[0].row_bytes;
        uint8_t* probe = dev<uint8_t>((size_t) sizes[0]);
        need(probe != nullptr, "the probe buffer", fn);
        if (probe != nullptr) {
            std::vector<uint8_t*> pr(4, nullptr);
            pr[0] = probe;
            for (size_t k = 1; k < sizes.size(); ++k) pr[k] = stage[k];   // (the other arrays: the stage, reloaded below)
            const int64_t ranges[][2] = {{5, 7}, {9, 21}, {40, 40}, {c.p0 - 3, c.p0 + 6}};
            for (const auto& rg : ranges) {
                cudaMemset(probe, 0xEE, (size_t) sizes[0]);
                need(qsa_kv_stage_copy(R, g, pr.data(), rg[0], rg[1], true, nullptr) &&
                         cudaDeviceSynchronize() == cudaSuccess,
                     "a ranged copy", fn);
                const std::vector<uint8_t> got = read(probe, (size_t) sizes[0]);
                std::vector<uint8_t> want(got.size(), 0xEE);
                for (int64_t cell = rg[0]; cell < rg[1]; ++cell)
                    for (int64_t hh = 0; hh < s.n_head_kv; ++hh) {
                        const size_t r = row_of(cell, hh, s);
                        std::memcpy(want.data() + r * rb, img[i].data() + r * rb, rb);
                    }
                need(got == want, "the copy writes the rows of [c0, c1) and nothing else", fn);
            }
            cudaFree(probe);
        }
        for (size_t k = 1; k < sizes.size(); ++k) cudaMemset(stage[k], 0xFF, (size_t) sizes[k]);
    }

    // ---- random K and V rows of the chunk, the step records of its positions
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> kh((size_t) (c.T * 512)), vh((size_t) (c.T * 512));
    for (float& x : kh) x = nd(rng);
    for (float& x : vh) x = nd(rng);
    float* d_k = dev<float>(kh.size());
    float* d_v = dev<float>(vh.size());
    need(d_k && d_v && cudaMemcpy(d_k, kh.data(), kh.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_v, vh.data(), vh.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess,
         "the chunk's K and V", fn);
    const int64_t cap = K::qsa_selection_width(K::kTopkMaxCells, s), n_q = 3;
    int32_t* d_step = dev<int32_t>((size_t) (n_q * K::kStepCount));
    int32_t* d_ids = dev<int32_t>((size_t) (n_q * cap));
    float* d_q = dev<float>((size_t) (n_q * s.n_head * HD));
    float* out_r = dev<float>((size_t) (n_q * s.n_head * HD));
    float* out_s = dev<float>((size_t) (n_q * s.n_head * HD));
    need(d_step && d_ids && d_q && out_r && out_s, "attention buffers", fn);
    if (failures) return;

    // ---- the layer's chunk, as Prefill::run does it with the stage: load, then per sub-chunk append + attention, store
    need(qsa_kv_stage_copy(S, g, stage.data(), 0, c.p0, true, nullptr), "load the cells before the chunk", fn);
    int checked = 0;
    for (int64_t t0 = 0; t0 < c.T; t0 += SUBT) {
        const int64_t P = std::min(SUBT, c.T - t0), pp = c.p0 + t0;
        append_kv(R, d_k + t0 * 512, d_v + t0 * 512, P, pp, s);      // the reference: in place
        append_kv(view, d_k + t0 * 512, d_v + t0 * 512, P, pp, s);   // the stage
        // three queries of the sub-chunk: its first, middle and last position, over sorted distinct cells that hold
        // the newest cells, both edges of the chunk's start, the near edge and (when below) the scales' VRAM edge
        std::vector<int32_t> step((size_t) (n_q * K::kStepCount)), ids((size_t) (n_q * cap), 0);
        const int64_t qpos[3] = {pp, pp + (P - 1) / 2, pp + P - 1};
        for (int64_t q = 0; q < n_q; ++q) {
            const int64_t pos = qpos[q];
            K::qsa_step_fill(step.data() + q * K::kStepCount, pos, s);
            const int32_t width = step[(size_t) (q * K::kStepCount + K::kStepWidth)];
            std::vector<int32_t> pick;
            for (const int64_t e : {pos, pos - 1, pos - 2, pos - 3, pp - 1, c.p0 - 1, c.p0, c.p0 + 1, near - 1, near,
                                    (int64_t) 131071, (int64_t) 131072})
                if (e >= 0 && e <= pos && std::find(pick.begin(), pick.end(), (int32_t) e) == pick.end())
                    pick.push_back((int32_t) e);
            if ((int64_t) width >= pos + 1) {   // everything is selected
                pick.clear();
                for (int32_t x = 0; x <= (int32_t) pos; ++x) pick.push_back(x);
            } else {
                std::vector<int32_t> all;
                for (int32_t x = 0; x <= (int32_t) pos; ++x) all.push_back(x);
                std::shuffle(all.begin(), all.end(), rng);
                for (size_t k = 0; (int32_t) pick.size() < width && k < all.size(); ++k)
                    if (std::find(pick.begin(), pick.end(), all[k]) == pick.end()) pick.push_back(all[k]);
            }
            std::sort(pick.begin(), pick.end());
            need((int32_t) pick.size() == width && width <= cap, "a full selection", fn);
            std::copy(pick.begin(), pick.begin() + std::min<size_t>(pick.size(), (size_t) cap), ids.begin() + q * cap);
        }
        std::vector<float> qh((size_t) (n_q * s.n_head * HD));
        for (float& x : qh) x = nd(rng);
        cudaMemcpy(d_step, step.data(), step.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_q, qh.data(), qh.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(out_r, 0, qh.size() * 4);
        cudaMemset(out_s, 0xFF, qh.size() * 4);
        K::qsa_prefill_attn(d_q, qsa_attn_pools(R), d_ids, d_step, cap, s, out_r, n_q, nullptr);
        K::qsa_prefill_attn(d_q, qsa_attn_pools(view), d_ids, d_step, cap, s, out_s, n_q, nullptr);
        const std::vector<uint8_t> a = read(out_r, qh.size() * 4), b = read(out_s, qh.size() * 4);
        bool finite = true, nonzero = false;
        for (size_t k = 0; k < qh.size(); ++k) {
            float x;
            std::memcpy(&x, a.data() + 4 * k, 4);
            finite = finite && std::isfinite(x);
            nonzero = nonzero || x != 0.f;
        }
        need(cudaDeviceSynchronize() == cudaSuccess && finite && nonzero && a == b,
             "prompt attention on the stage == in place on the all-VRAM state, bitwise", fn);
        ++checked;
    }
    need(qsa_kv_stage_copy(S, g, stage.data(), c.p0, c.p0 + c.T, false, nullptr) && cudaDeviceSynchronize() == cudaSuccess,
         "store the chunk's cells", fn);
    // ---- every array of the tiered state == the reference's, bytewise (history, chunk, partial pages, sentinel)
    for (size_t i = 0; i < ar.size(); ++i)
        need(read(as[i].data, (size_t) sizes[i]) == read(ar[i].data, (size_t) sizes[i]),
             "after the store the tiered array equals the reference, bytewise", fn);
    std::printf("kv_far_stage_test: %s, %lld cells, chunk [%lld, %lld), %d sub-chunks bitwise, arrays bytewise\n", fn,
                (long long) c.max_cells, (long long) c.p0, (long long) (c.p0 + c.T), checked);
    for (uint8_t* p : stage) if (p) cudaFree(p);
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_step); cudaFree(d_ids); cudaFree(d_q); cudaFree(out_r); cudaFree(out_s);
    cudaFree(ra); cudaFree(ta);   // (the tiered ranges live until the process ends, like the engine's)
    qsa_state_free(R);
    qsa_state_free(S);
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0 || !vmm_available()) {
        std::printf("kv_far_stage_test: no CUDA GPU with virtual memory management: skipped\n");
        return 77;
    }
    const char* nv = std::getenv("LAMINA_KV_FAR_NODE");
    const int node = nv != nullptr && nv[0] != '\0' ? std::atoi(nv) : 0;
    if (const VmmChunk h = vmm_chunk_new_host(node); h == 0) {
        std::printf("kv_far_stage_test: no host-NUMA chunk on node %d: skipped\n", node);
        return 77;
    } else {
        vmm_chunk_free(h);
    }
    std::mt19937_64 rng(20261123);
    // chunks that start two cells into a page and end one cell into one, three sub-chunks (2048, 2048, 3)
    const Case cases[] = {
        {KvFormat::Int8, 262144, 131070, 4099},   // history and chunk past the near tier; the scales' VRAM edge inside
        {KvFormat::K8V4, 65536, 2050, 4099},      // the chunk crosses the near edge
        {KvFormat::Q4, 65536, 2050, 4099},
        {KvFormat::F16, 65536, 2050, 4099},
    };
    for (const Case& c : cases) {
        run_case(c, node, rng);
        if (failures) break;
    }
    // ---- which chunks run on the stage (kv_stage_pays; position-only): past the near tier, and (p0 - N)+ < 1024 T
    if (!failures) {
        lamina::prefill::set_kv_far_stage(false);
        need(!lamina::prefill::kv_stage_pays(0, 65536), "off: no chunk is staged");
        lamina::prefill::set_kv_far_stage(true);   // (the tiers are on at near 4096 from the last case)
        need(lamina::prefill::kv_stage_pays(0, 65536), "the first 64K chunk is staged");
        need(lamina::prefill::kv_stage_pays(65536, 21932), "a long chunk on a long history is staged");
        need(lamina::prefill::kv_stage_pays(196608, 8884), "the 205K prompt's last chunk is staged");
        need(lamina::prefill::kv_stage_pays(4000, 200), "a chunk across the near edge is staged");
        need(!lamina::prefill::kv_stage_pays(0, 4096), "a chunk within the near tier is not");
        need(!lamina::prefill::kv_stage_pays(87468, 4), "a checkpoint's 4-token tail on 87K is not");
        need(!lamina::prefill::kv_stage_pays(87468, 19), "a 19-token follow-up chunk on 87K is not");
        lamina::prefill::set_kv_far_stage(false);
    }
    qsa_set_kv_tiers(0, node);
    if (failures) {
        std::fprintf(stderr, "kv_far_stage_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("kv_far_stage_test OK\n");
    return 0;
}

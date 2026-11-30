// tests/core/kv_elastic_subset_test.cpp - the elastic K/V's per-slot pool subsets (LAMINA_BATCH_KV_GROW).
//
// Two batch slots on one GPU: slot A holds two QSA states (two pools), slot B one; all three borrow the rotary tables
// of A's first state (one more pool, mapped whole as the batch path maps it).  A slot's pools must grow and shrink on
// their own: the other slot's cells and bytes stay as they were, chunks one slot gives back can back the other, an
// empty subset touches nothing, and the all-pools calls agree with the subsets.  Needs a CUDA GPU with virtual memory
// management; exits 77 (skipped) without one.
#include "lamina/core/geometry.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/layout.hpp"
#include "lamina/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

using namespace lamina::core;

namespace {
int failures = 0;
void need(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
// the byte at `off` of a device array
uint8_t byte_at(const void* base, uint64_t off) {
    uint8_t v = 0xEE;
    if (cudaMemcpy(&v, (const uint8_t*) base + off, 1, cudaMemcpyDeviceToHost) != cudaSuccess) return 0xEE;
    return v;
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0 || !vmm_available()) {
        std::printf("kv_elastic_subset_test: no CUDA GPU with virtual memory management: skipped\n");
        return 77;
    }
    const ModelGeometry g;
    const int64_t max_cells = 32768, init = 1024;
    qsa_set_kv_elastic(true, init);
    if (!qsa_kv_elastic()) { std::printf("kv_elastic_subset_test: elastic K/V unavailable: skipped\n"); return 77; }
    const lamina::kernels::QsaShapes s = qsa_shapes(g);
    const uint64_t page_bytes = (uint64_t) s.n_head_kv * s.page_size * (uint64_t) s.head_dim;   // INT8 K, per page

    const uint64_t first = qsa_state_bytes(g, max_cells, true, KvFormat::Int8);
    const uint64_t rest = qsa_state_bytes(g, max_cells, false, KvFormat::Int8);
    void* arena = nullptr;
    need(cudaMalloc(&arena, first + 2 * rest) == cudaSuccess, "state arena");
    QsaState a0, a1, b0;
    need(qsa_state_init(g, max_cells, arena, a0, nullptr, KvFormat::Int8) != 0, "slot A state 0");
    need(qsa_state_init(g, max_cells, (uint8_t*) arena + first, a1, &a0, KvFormat::Int8) != 0, "slot A state 1");
    need(qsa_state_init(g, max_cells, (uint8_t*) arena + first + rest, b0, &a0, KvFormat::Int8) != 0, "slot B state 0");
    if (failures) return 1;

    const std::vector<int32_t> rope = qsa_kv_elastic_rope_pools();
    need(rope.size() == 1, "one rotary-table pool");
    const std::vector<int32_t> A{a0.kv_elastic, a1.kv_elastic}, B{b0.kv_elastic}, none;
    need(a0.kv_elastic >= 0 && a1.kv_elastic >= 0 && b0.kv_elastic >= 0, "every state has an elastic pool");
    need(std::find(A.begin(), A.end(), rope[0]) == A.end() && rope[0] != b0.kv_elastic, "the rope pool is no state's");
    need(qsa_kv_elastic_grow(max_cells + 64, [] { return (VmmChunk) 0; }, rope), "map the rotary tables whole");
    need(qsa_kv_elastic_cells(rope) >= max_cells, "the rotary tables cover the context");

    const int64_t a_init = qsa_kv_elastic_cells(A), b_init = qsa_kv_elastic_cells(B);
    need(a_init >= init && b_init >= init && a_init < max_cells, "both slots start at the initial cells");

    // a mark in each slot's first page
    need(cudaMemset(b0.k_q, 0x5A, 64) == cudaSuccess && cudaMemset(a0.k_q, 0x3C, 64) == cudaSuccess, "marks");

    // slot A grows; slot B is not touched
    const int64_t grown = 16384;
    need(qsa_kv_elastic_need(grown, A) > 0, "slot A needs chunks to grow");
    need(qsa_kv_elastic_need(b_init, B) == 0, "slot B needs nothing at its own cells");
    need(qsa_kv_elastic_grow(grown, [] { return (VmmChunk) 0; }, A), "grow slot A");
    need(qsa_kv_elastic_cells(A) >= grown, "slot A holds the grown cells");
    need(qsa_kv_elastic_need(grown, A) == 0, "slot A needs nothing more");
    need(qsa_kv_elastic_cells(B) == b_init, "slot B's cells unchanged by A's growth");
    // the grown region is mapped (a write there does not fault) and starts zeroed
    const uint64_t far = (uint64_t) ((grown - 1) / s.page_size) * page_bytes;
    need(byte_at(a1.k_q, far) == 0, "slot A's new cells are zeroed");
    need(cudaMemset((uint8_t*) a1.k_q + far, 0x77, 64) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess,
         "write into slot A's new cells");

    // an empty subset touches nothing
    need(qsa_kv_elastic_need(1 << 20, none) == 0, "an empty subset needs nothing");
    need(qsa_kv_elastic_cells(none) == std::numeric_limits<int64_t>::max(), "an empty subset bounds nothing");
    need(qsa_kv_elastic_shrink(0, [](VmmChunk) {}, none) == 0, "an empty subset gives nothing back");
    need(qsa_kv_elastic_cells(A) >= grown && qsa_kv_elastic_cells(B) == b_init, "the empty subset changed no pool");

    // the all-pools calls agree with the subsets
    need(qsa_kv_elastic_cells() == std::min({qsa_kv_elastic_cells(A), qsa_kv_elastic_cells(B), qsa_kv_elastic_cells(rope)}),
         "all-pools cells = the smallest subset's");

    // slot A shrinks: its chunks come back, slot B keeps its cells and bytes
    std::vector<VmmChunk> back;
    const int64_t gave = qsa_kv_elastic_shrink(2048, [&](VmmChunk h) { back.push_back(h); }, A);
    need(gave > 0 && (int64_t) back.size() == gave, "slot A gives chunks back");
    need(qsa_kv_elastic_cells(A) >= 2048 && qsa_kv_elastic_cells(A) < grown, "slot A shrank");
    need(qsa_kv_elastic_cells(B) == b_init, "slot B's cells unchanged by A's shrink");
    need(byte_at(b0.k_q, 0) == 0x5A, "slot B's bytes unchanged by A's shrink");
    need(byte_at(a0.k_q, 0) == 0x3C, "slot A's kept cells keep their bytes");
    need(qsa_kv_elastic_cells(rope) >= max_cells, "the rotary tables stay whole");

    // slot B grows from slot A's chunks
    size_t taken = 0;
    need(qsa_kv_elastic_grow(grown, [&]() -> VmmChunk {
             if (back.empty()) return 0;
             const VmmChunk h = back.back();
             back.pop_back();
             ++taken;
             return h;
         }, B), "grow slot B from A's chunks");
    need(taken > 0, "slot B took A's chunks");
    need(qsa_kv_elastic_cells(B) >= grown, "slot B holds the grown cells");
    need(byte_at(b0.k_q, 0) == 0x5A, "slot B's old cells keep their bytes");
    need(byte_at(b0.k_q, far) == 0, "slot B's new cells are zeroed (not A's old bytes)");
    need(qsa_kv_elastic_cells(A) < grown, "slot A's cells unchanged by B's growth");

    for (const VmmChunk h : back) vmm_chunk_free(h);
    qsa_state_free(a0);
    qsa_state_free(a1);
    qsa_state_free(b0);
    qsa_kv_elastic_release();
    cudaFree(arena);
    need(cudaDeviceSynchronize() == cudaSuccess, "no device fault");
    std::printf("kv_elastic_subset_test: %s (%d failures)\n", failures ? "FAILED" : "ok", failures);
    return failures ? 1 : 0;
}

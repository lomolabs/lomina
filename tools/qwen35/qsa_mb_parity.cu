// tools/qwen35/qsa_mb_parity.cu - the parity tool (Qwen4 QSA decode selection).  Runs the new kernels and the
// ones they replace on the same inputs and compares the outputs bit for bit:
//   L1 k_idx_score_mr against k_idx_score: every row's score array, byte for byte (unwritten entries keep a sentinel);
//      random FP16 keys and FP32 queries with zeros, -0, negatives and denormals, T = 1..8, H = 1..4, nv up to 65,536,
//      shuffled pages, one session (pos0) and batch rows (rcell / rpg / rslot), the engine's wave and small grids.
//   L2 k_idx_topk_mb against k_idx_select (prescored): every word of every row (both masks start from different garbage),
//      adversarial scores (all equal, all zero, ties across the cut, few distinct values, low-byte-only differences,
//      denormals, +inf, ramps, L1's scores), nv = n_top + 1, nv around the 2,048-block chunk bounds, nv not a multiple
//      of 64, 65,536 (262K), dense rows beside sparse ones, grids of 1 to 32 blocks a row; the barrier state must be
//      zero again after every launch.
//   L3 k_sel_pages against a host walk of the reference masks (one list for a window, or one a row), count <= cap.
// Build (the engine's nvcc flags): nvcc -O3 -DNDEBUG -std=c++20 --generate-code=arch=compute_86,code=[compute_86,sm_86]
//   -I include -I src/qwen35 tools/qwen35/qsa_mb_parity.cu -o qsa_mb_parity
// Run: qsa_mb_parity [seed]; exit 0 and "PASS" when every case matches.
#include "lamina/kernels/warp.cuh"
#include "q36_kernels.cuh"
#include "q4x_kernels.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

constexpr int kCtx = 262144, kBlk = 4, kTop = 512, kWords = (kCtx + 31) / 32, kPools = kCtx / kBlk + 1;
constexpr int kPagesSess = kCtx / q4x::kPoolPage, kSess = 3;
static std::mt19937_64 rng;
static long n_cases = 0, n_fail = 0;
static void check(bool ok, const char* what, const char* detail) {
    ++n_cases;
    if (!ok) { ++n_fail; std::printf("FAIL %s %s\n", what, detail); }
}
template <class T> T* dnew(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> void up(T* d, const std::vector<T>& h) { CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
static float uni() { return std::uniform_real_distribution<float>(0.f, 1.f)(rng); }
static __half hraw(uint16_t b) { __half_raw r; r.x = b; return __half(r); }
static __half rand_key() {
    const float u = uni();
    if (u < 0.04f) return hraw(u < 0.02f ? 0x0000 : 0x8000);                                  // +0, -0
    if (u < 0.08f) return hraw((uint16_t) ((rng() & 0x3ff) | 1 | (rng() & 1 ? 0x8000 : 0)));  // denormals
    return __float2half(std::normal_distribution<float>(0.f, 1.5f)(rng));
}
static float rand_q() {
    const float u = uni();
    if (u < 0.03f) return u < 0.015f ? 0.f : -0.f;
    if (u < 0.06f) { const uint32_t b = (uint32_t) (rng() & 0x7fffff) | 1u | (rng() & 1 ? 0x80000000u : 0u); float f; std::memcpy(&f, &b, 4); return f; }
    return std::normal_distribution<float>(0.f, 1.f)(rng);
}

int main(int argc, char** argv) {
    rng.seed(argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20261205);
    int dev = 0, sms = 0, per = 0, per_mr = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, q4x::k_idx_topk_mb, q4x::kTopkT, 0));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_mr, q4x::k_idx_score_mr, 256, 0));
    const int resident = sms * per, wave = sms * per_mr;
    std::printf("GPU %s: %d SMs, k_idx_topk_mb %d a SM (%d resident), k_idx_score_mr wave %d\n", prop.name, sms, per, resident, wave);
    // pools: kSess sessions' pages, each session's page table a random permutation of its own physical pages
    const size_t phys_pages = (size_t) kSess * kPagesSess, per_page = q4x::kPoolPage / kBlk;
    std::vector<__half> hk(phys_pages * per_page * q4x::kIdxDim);
    for (auto& v : hk) v = rand_key();
    __half* pooled = dnew<__half>(hk.size());
    up(pooled, hk);
    std::vector<int32_t> perm(phys_pages);
    for (size_t i = 0; i < phys_pages; ++i) perm[i] = (int32_t) i;
    std::shuffle(perm.begin(), perm.end(), rng);
    int32_t* pgs[kSess];
    for (int s = 0; s < kSess; ++s) {
        pgs[s] = dnew<int32_t>(kPagesSess);
        up(pgs[s], std::vector<int32_t>(perm.begin() + (size_t) s * kPagesSess, perm.begin() + (size_t) (s + 1) * kPagesSess));
    }
    const int32_t** d_rpg = (const int32_t**) dnew<int32_t*>(kSess);
    CK(cudaMemcpy(d_rpg, pgs, sizeof(pgs), cudaMemcpyHostToDevice));
    const int T8 = q4x::kSelMaxRows;
    float* qn = dnew<float>((size_t) T8 * 4 * q4x::kIdxDim);
    float* scA = dnew<float>((size_t) T8 * kPools);
    float* scB = dnew<float>((size_t) T8 * kPools);
    uint32_t* mA = dnew<uint32_t>((size_t) T8 * kWords);
    uint32_t* mB = dnew<uint32_t>((size_t) T8 * kWords);
    int32_t *d_pos0 = dnew<int32_t>(1), *d_rcell = dnew<int32_t>(T8), *d_rslot = dnew<int32_t>(T8);
    q4x::TopkSync* sync = dnew<q4x::TopkSync>(T8);
    CK(cudaMemset(sync, 0, T8 * sizeof(q4x::TopkSync)));
    int32_t *d_list = dnew<int32_t>((size_t) T8 * kPagesSess), *d_cnt = dnew<int32_t>(T8);
    const float ws = 1.0f / sqrtf((float) q4x::kIdxDim);
    char buf[256];
    // a window: T rows at pos0 + t (one session, rcell null) or batch rows (rcell / rslot set)
    struct Win { int T; std::vector<int> P; std::vector<int> slot; bool rows; };
    auto set_win = [&](const Win& w) {
        if (w.rows) { up(d_rcell, std::vector<int32_t>(w.P.begin(), w.P.end())); up(d_rslot, std::vector<int32_t>(w.slot.begin(), w.slot.end())); }
        else up(d_pos0, std::vector<int32_t>{w.P[0]});
    };
    auto pos_of = [&](const Win& w, int t) { return w.rows ? w.P[t] : w.P[0] + t; };

    // ---------------------------------------------------------------- L1
    auto l1 = [&](const Win& w, int H, int grid, const char* tag) {
        std::vector<float> hq((size_t) w.T * H * q4x::kIdxDim);
        for (auto& v : hq) v = rand_q();
        up(qn, hq);
        set_win(w);
        CK(cudaMemset(scA, 0xff, (size_t) T8 * kPools * 4));
        CK(cudaMemset(scB, 0xff, (size_t) T8 * kPools * 4));
        if (w.rows)
            q4x::k_idx_score<<<dim3((kPools + 63) / 64, w.T), 256>>>(qn, pooled, nullptr, scA, kPools, d_pos0, H, kBlk, kTop, ws, 0, d_rcell, d_rpg, d_rslot);
        else
            q4x::k_idx_score<<<dim3((kPools + 63) / 64, w.T), 256>>>(qn, pooled, pgs[0], scA, kPools, d_pos0, H, kBlk, kTop, ws);
        if (w.rows)
            q4x::k_idx_score_mr<<<grid, 256>>>(qn, pooled, nullptr, scB, kPools, d_pos0, w.T, H, kBlk, kTop, ws, d_rcell, d_rpg, d_rslot);
        else
            q4x::k_idx_score_mr<<<grid, 256>>>(qn, pooled, pgs[0], scB, kPools, d_pos0, w.T, H, kBlk, kTop, ws);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        const auto a = down(scA, (size_t) w.T * kPools), b = down(scB, (size_t) w.T * kPools);
        size_t diff = 0, first = SIZE_MAX, written = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            uint32_t x, y; std::memcpy(&x, &a[i], 4); std::memcpy(&y, &b[i], 4);
            if (x != y) { ++diff; first = std::min(first, i); }
            written += x != 0xffffffffu;
        }
        std::snprintf(buf, sizeof buf, "[%s T=%d H=%d grid=%d P0=%d] %zu scores written, %zu differ (first %ld)", tag, w.T, H, grid, w.P[0], written, diff, diff ? (long) first : -1L);
        check(diff == 0, "L1", buf);
        return written;
    };
    size_t l1_scores = 0;
    const int p0s[] = {100, 2047, 2051, 2054, 5000 * 4 + 1, 8191, 8192 * 4 + 2, 65535, 131071 + 3, kCtx - 8};
    for (int T = 1; T <= 8; ++T)
        for (int P0 : p0s) {
            Win w{T, {std::min(P0, kCtx - T)}, {}, false};
            l1_scores += l1(w, 4, wave, "pos0");
            if (T == 1 || T == 8) l1_scores += l1(w, 4, 7, "pos0-small-grid");
        }
    for (int H = 1; H <= 3; ++H) { Win w{4, {65535}, {}, false}; l1_scores += l1(w, H, wave, "pos0"); }
    {   // batch rows: sessions in runs (rows of a session share keys) and interleaved, positions far apart
        Win w{8, {262143, 262142, 1000, 1001, 70000, 2051, 131072, 99}, {0, 0, 1, 1, 2, 2, 0, 1}, true};
        l1_scores += l1(w, 4, wave, "rows-runs");
        l1_scores += l1(w, 4, 3, "rows-runs-small-grid");
        Win w2{6, {200000, 150000, 199999, 4000, 262143, 3000}, {0, 1, 0, 2, 1, 2}, true};
        l1_scores += l1(w2, 4, wave, "rows-interleaved");
    }
    std::printf("L1: %ld cases, %ld failures, %zu scores compared\n", n_cases, n_fail, l1_scores);
    const long l1_cases = n_cases, l1_fail = n_fail;

    // ---------------------------------------------------------------- L2 + L3
    auto host_list = [&](const std::vector<uint32_t>& m, const Win& w, int li) {
        std::vector<int32_t> out;
        const int r0 = w.rows ? li : 0, r1 = w.rows ? li + 1 : w.T;
        for (int p = 0; p < kPagesSess; ++p) {
            bool on = false;
            for (int t = r0; t < r1 && !on; ++t) {
                if (p * q4x::kPoolPage > pos_of(w, t)) continue;
                for (int k = p * 8; k < std::min(kWords, p * 8 + 8) && !on; ++k) on = m[(size_t) t * kWords + k] != 0u;
            }
            if (on) out.push_back(p);
        }
        return out;
    };
    long l2_words = 0, l3_lists = 0;
    auto l2 = [&](const Win& w, int A, const char* tag) {
        set_win(w);
        CK(cudaMemset(mA, 0xa5, (size_t) T8 * kWords * 4));
        CK(cudaMemset(mB, 0x5a, (size_t) T8 * kWords * 4));
        const int32_t* rc = w.rows ? d_rcell : nullptr;
        q4x::k_idx_select<<<w.T, 512>>>(qn, pooled, pgs[0], mA, kWords, d_pos0, 4, kBlk, kTop, ws, 0, scA, kPools, true, rc, w.rows ? d_rpg : nullptr, w.rows ? d_rslot : nullptr);
        q4x::k_idx_topk_mb<<<dim3(A, w.T), q4x::kTopkT>>>(scA, kPools, mB, kWords, d_pos0, kTop, sync, rc);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        const auto a = down(mA, (size_t) w.T * kWords), b = down(mB, (size_t) w.T * kWords);
        long diff = 0, first = -1;
        for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) { if (!diff) first = (long) i; ++diff; }
        const auto sy = down(sync, T8);
        bool clean = true;
        for (const auto& s : sy) {
            clean = clean && s.arrived == 0u && s.left == 0u;
            for (int i = 0; i < 4 * 256; ++i) clean = clean && (&s.hist[0][0])[i] == 0u;
        }
        std::snprintf(buf, sizeof buf, "[%s T=%d A=%d P=%d..] %ld words differ (first %ld), barrier state %s", tag, w.T, A, w.P[0], diff, first, clean ? "zero" : "NOT ZERO");
        check(diff == 0 && clean, "L2", buf);
        l2_words += (long) a.size();
        // L3 on the reference mask
        const int lists = w.rows ? w.T : 1, cap = std::min(kPagesSess, (w.rows ? 1 : w.T) * (kTop + 1));
        q4x::k_sel_pages<<<lists, 1024>>>(mA, kWords, d_pos0, w.T, rc, kPagesSess, cap, d_list, d_cnt, kPagesSess);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        const auto cnt = down(d_cnt, lists), lst = down(d_list, (size_t) lists * kPagesSess);
        for (int li = 0; li < lists; ++li) {
            const auto h = host_list(a, w, li);
            bool ok = cnt[li] == (int) h.size() && cnt[li] <= cap;
            for (int i = 0; ok && i < cnt[li]; ++i) ok = lst[(size_t) li * kPagesSess + i] == h[i];
            std::snprintf(buf, sizeof buf, "[%s list %d] count %d host %zu cap %d", tag, li, cnt[li], h.size(), cap);
            check(ok, "L3", buf);
            ++l3_lists;
        }
    };
    // score generators (keys >= +0, as the scorer's sum of relu terms)
    auto fill = [&](int kind, int T) {
        std::vector<float> s((size_t) T * kPools, 0.f);
        const float vals[4] = {0.f, 0.5f, 1.f, 2.f};
        for (int t = 0; t < T; ++t)
            for (int b = 0; b < kPools; ++b) {
                float& v = s[(size_t) t * kPools + b];
                switch (kind) {
                    case 0: v = 1.f; break;                                            // all equal
                    case 1: v = 0.f; break;                                            // all zero
                    case 2: v = vals[rng() & 3]; break;                                // ties across the cut
                    case 3: v = uni() * 10.f; break;                                   // distinct
                    case 4: v = (rng() % 400 == 0) ? uni() + 0.1f : 0.f; break;        // a few positive, the rest zero
                    case 5: { uint32_t bb = 0x3f800000u + (uint32_t) (rng() % 300); std::memcpy(&v, &bb, 4); } break;   // low bytes only
                    case 6: { uint32_t bb = (uint32_t) (rng() % 5000); std::memcpy(&v, &bb, 4); if (rng() % 97 == 0) v = INFINITY; } break;   // denormals, +inf
                    case 7: v = (float) (b % 1000); break;                             // ramps
                    case 8: v = (float) ((b * 7919) % 613); break;                     // many ties at every level
                }
            }
        return s;
    };
    const int nmax = std::min(32, resident / 8);
    // one-session windows (pos0): nv per row = (P0 + t + 1) / 4
    const int l2p[] = {2051, 2052, 2054, 2047 * 4 + 3, 2048 * 4, 2048 * 4 + 1, 2049 * 4 + 2, 4095 * 4 + 3, 4096 * 4 + 1, 5000 * 4 + 2, 65535 * 4 + 3, kCtx - 8, 100, 2040};
    for (int kind = 0; kind <= 8; ++kind) {
        const auto s = fill(kind, T8);
        up(scA, s);
        for (int P0 : l2p)
            for (int T : {1, 3, 8}) {
                Win w{T, {std::min(P0, kCtx - T)}, {}, false};
                for (int A : {1, 2, 5, 32, resident / T}) {
                    const int a = std::max(1, std::min({A, q4x::kTopkMaxCh, resident / T}));
                    std::snprintf(buf, sizeof buf, "pos0 kind=%d", kind);
                    l2(w, a, buf);
                }
            }
        // batch rows: very different nv in one launch (dense, n_top + 1, chunk bounds, 262K)
        Win w{8, {262143, 2051, 100, 8195, 8192 * 4 + 2, 131075, 2054, 65535 * 4 + 1}, {0, 1, 2, 0, 1, 2, 0, 1}, true};
        for (int A : {1, 3, 13, nmax}) { std::snprintf(buf, sizeof buf, "rows kind=%d", kind); l2(w, A, buf); }
    }
    // L1's scores into L2 (the engine's chain): realistic keys
    for (int P0 : {2054, 9000, 65535, 131071 + 2, kCtx - 8}) {
        Win w{8, {P0}, {}, false};
        std::vector<float> hq((size_t) 8 * 4 * q4x::kIdxDim);
        for (auto& v : hq) v = rand_q();
        up(qn, hq);
        set_win(w);
        CK(cudaMemset(scA, 0, (size_t) T8 * kPools * 4));
        q4x::k_idx_score_mr<<<wave, 256>>>(qn, pooled, pgs[0], scA, kPools, d_pos0, 8, 4, kBlk, kTop, ws);
        for (int A : {1, 7, nmax}) l2(w, A, "chain");
    }
    std::printf("L2: %ld cases, %ld failures, %ld mask words compared; L3: %ld lists\n", n_cases - l1_cases, n_fail - l1_fail, l2_words, l3_lists);
    std::printf("%s %ld cases, %ld failures\n", n_fail ? "FAIL" : "PASS", n_cases, n_fail);
    return n_fail ? 1 : 0;
}

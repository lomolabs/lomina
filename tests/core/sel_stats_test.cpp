// tests/core/sel_stats_test.cpp - LAMINA_KV_SEL_STATS's bookkeeping (core/sel_stats.hpp), CPU only.
//
//   1. Hand-checked counts of one two-row window (far, pair overlaps, window union, histograms).
//   2. The previous-window overlap: counted for the window right after, not across a gap (a new request), and the
//      memory survives take().
//   3. Random windows over several slots and layers against an independent std::set implementation, every field.
//   4. Outputs unchanged: a mock decode loop whose next token depends on the selections it reads (as the attention
//      does) runs with the counters off and on; the token stream's hash and every selection buffer's bytes must be the
//      same both ways (the counters only read).  The engine side (verify.cpp's in-graph copy after the attention,
//      generate.cpp's lines at BDONE) is checked on the GPU host: the T0 hashes with the switch on and off.
//   5. The printed lines are whole.
#include "lamina/core/sel_stats.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

using lamina::core::SelCounts;
using lamina::core::SelStats;

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}
bool same(const SelCounts& a, const SelCounts& b) {
    bool ok = a.rows == b.rows && a.sel == b.sel && a.far == b.far && a.pair_second == b.pair_second &&
              a.pair_inter == b.pair_inter && a.pair_far_second == b.pair_far_second &&
              a.pair_far_inter == b.pair_far_inter && a.win_far_union == b.win_far_union &&
              a.win_far_sum == b.win_far_sum && a.prev_windows == b.prev_windows && a.prev_far == b.prev_far &&
              a.prev_far_hit == b.prev_far_hit;
    for (int i = 0; i < lamina::core::kSelAbs; ++i) ok = ok && a.abs[i] == b.abs[i];
    for (int i = 0; i < lamina::core::kSelDist; ++i) ok = ok && a.dist[i] == b.dist[i];
    for (int i = 0; i < lamina::core::kSelCells; ++i) ok = ok && a.cells[i] == b.cells[i];
    return ok;
}

// the reference: the same definitions over std::set, written independently of sel_stats.hpp's merges
struct Ref {
    int64_t near, cap;
    int slots, layers;
    std::vector<SelCounts> c;
    std::vector<std::set<int32_t>> prev;
    std::vector<int64_t> pfirst, plast;
    Ref(int s, int l, int64_t n, int64_t cp)
        : near(n), cap(cp), slots(s), layers(l), c((size_t) (s * l)), prev((size_t) (s * l)),
          pfirst((size_t) (s * l), -1), plast((size_t) (s * l), -1) {}
    void window(int T, const int* rows, const int64_t* pos, const int32_t* sel, int stride) {
        for (int a = 0; a < T;) {
            int b = a + 1;
            while (b < T && rows[b] == rows[a]) ++b;
            const int slot = rows[a];
            if (slot >= 0 && slot < slots)
                for (int l = 0; l < layers; ++l) {
                    SelCounts& k = c[(size_t) (slot * layers + l)];
                    std::set<int32_t> uni, firstfar, lastS, lastF;
                    for (int t = a; t < b; ++t) {
                        const int64_t w = std::min<int64_t>(pos[t] + 1, cap);
                        std::set<int32_t> S, F;
                        for (int64_t i = 0; i < w; ++i) {
                            const int32_t id = sel[((size_t) l * stride + t) * cap + i];
                            S.insert(id);
                            if (id >= near) F.insert(id);
                            if (id < 4096) ++k.abs[0];
                            else ++k.abs[1 + std::min<int64_t>(9, 10 * (int64_t) id / (pos[t] + 1))];
                            const int64_t d = pos[t] - id;
                            ++k.dist[d < 1024 ? 0 : d < 4096 ? 1 : d < 16384 ? 2 : d < 65536 ? 3 : 4];
                            ++k.cells[id < 4096 ? 0 : id < 16384 ? 1 : id < 32768 ? 2 : id < 65536 ? 3 : id < 131072 ? 4 : 5];
                        }
                        ++k.rows;
                        k.sel += S.size();
                        k.far += F.size();
                        if (t > a) {
                            k.pair_second += S.size();
                            k.pair_far_second += F.size();
                            for (int32_t x : S) k.pair_inter += lastS.count(x);
                            for (int32_t x : F) k.pair_far_inter += lastF.count(x);
                        } else {
                            firstfar = F;
                        }
                        k.win_far_sum += F.size();
                        uni.insert(F.begin(), F.end());
                        lastS = S;
                        lastF = F;
                    }
                    k.win_far_union += uni.size();
                    const size_t i = (size_t) (slot * layers + l);
                    if (pfirst[i] >= 0 && pfirst[i] < pos[a] && pos[a] <= plast[i] + 1) {
                        ++k.prev_windows;
                        k.prev_far += firstfar.size();
                        for (int32_t x : firstfar) k.prev_far_hit += prev[i].count(x);
                    }
                    prev[i] = uni;
                    pfirst[i] = pos[a];
                    plast[i] = pos[b - 1];
                }
            a = b;
        }
    }
};

// a selection like the engine's: `w` distinct ascending ids in [0, pos], blocks of 4 cells with the tail block, some
// near the position, some old, from `rng`
std::vector<int32_t> pick(int64_t pos, int64_t cap, std::mt19937_64& rng) {
    const int64_t w = std::min<int64_t>(pos + 1, cap);
    std::set<int32_t> s;
    if (pos + 1 <= cap) {
        for (int64_t i = 0; i <= pos; ++i) s.insert((int32_t) i);
    } else {
        for (int64_t c = pos - pos % 4; c <= pos && (int64_t) s.size() < w; ++c) s.insert((int32_t) c);   // the tail
        while ((int64_t) s.size() < w) {
            const int64_t blk = (rng() & 1) ? (int64_t) (rng() % (uint64_t) (pos / 4)) : std::max<int64_t>(0, pos / 4 - 1 - (int64_t) (rng() % 64));
            for (int64_t c = blk * 4; c < blk * 4 + 4 && c <= pos && (int64_t) s.size() < w; ++c) s.insert((int32_t) c);
        }
    }
    return {s.begin(), s.end()};
}

}  // namespace

int main() {
    std::printf("sel_stats_test\n");
    // ---- 1. one window of slot 0, two rows (positions 100000, 100001), one layer, cap 8, near 50000
    {
        SelStats st(1, 1, 50000, 8);
        const int rows[2] = {0, 0};
        const int64_t pos[2] = {100000, 100001};
        const int32_t sel[2 * 8] = {
            10, 2000, 60000, 70000, 99000, 99996, 99999, 100000,           // row 0: far = 6 (60000 ..)
            10, 3000, 60000, 80000, 99000, 99996, 100000, 100001};         // row 1: far = 6
        st.add_window(2, rows, pos, sel, 2);
        const SelCounts c = st.take(0)[0];
        check(c.rows == 2 && c.sel == 16 && c.far == 12, "rows, selected and far ids");
        check(c.pair_second == 8 && c.pair_inter == 5, "pair overlap: 10, 60000, 99000, 99996, 100000 shared");
        check(c.pair_far_second == 6 && c.pair_far_inter == 4, "pair far overlap: 60000, 99000, 99996, 100000");
        check(c.win_far_sum == 12 && c.win_far_union == 8, "window union of the far ids: 8 of 12 reads");
        check(c.abs[0] == 4 && c.abs[1 + 5] == 2 && c.abs[1 + 6] == 1 && c.abs[1 + 7] == 1 && c.abs[1 + 8] == 0 &&
                  c.abs[1 + 9] == 8 && c.abs[1 + 0] == 0,
              "absolute histogram: 4 sinks (< 4096), 60000 x2 in decile 5, 70000 / 80000 in 6 / 7, the other 8 in 9");
        check(c.dist[0] == 8 && c.dist[1] == 0 && c.dist[2] == 0 && c.dist[3] == 4 && c.dist[4] == 4,
              "distance histogram: 8 within 1K, 4 at 16-64K (60000 x2, 70000, 80000), 4 beyond 64K (the sinks)");
        check(c.cells[0] == 4 && c.cells[1] == 0 && c.cells[2] == 0 && c.cells[3] == 2 && c.cells[4] == 10 && c.cells[5] == 0,
              "cell histogram: 4 below 4K, 60000 x2 in 32-64K, the other 10 in 64-128K");
        check(c.prev_windows == 0, "no previous window yet");
        check(st.take(0)[0].rows == 0, "take clears the counts");
    }
    // ---- 2. the previous window: right after counts, after a gap does not
    {
        SelStats st(2, 1, 0, 4);   // near 0: every id is far
        const int rows[2] = {1, 1};
        const int64_t p1[2] = {1000, 1001}, p2[2] = {1002, 1003}, p3[2] = {5000, 5001};
        const int32_t s1[2 * 4] = {1, 2, 3, 999, 1, 2, 3, 1000};
        const int32_t s2[2 * 4] = {1, 2, 500, 1002, 1, 2, 3, 1003};   // first row: 1, 2 hit (union 1, 2, 3, 999, 1000)
        const int32_t s3[2 * 4] = {1, 2, 3, 5000, 1, 2, 3, 5001};
        st.add_window(2, rows, p1, s1, 2);
        st.add_window(2, rows, p2, s2, 2);
        const SelCounts c = st.take(1)[0];
        check(c.prev_windows == 1 && c.prev_far == 4 && c.prev_far_hit == 2, "the window right after: 2 of 4 far ids hit");
        st.add_window(2, rows, p3, s3, 2);
        check(st.take(1)[0].prev_windows == 0, "after a gap in positions (a new request): not counted");
        check(st.take(0)[0].rows == 0, "another slot's counts are its own");
        const int bad[2] = {7, 7};
        st.add_window(2, bad, p1, s1, 2);
        check(st.take(0)[0].rows == 0 && st.take(1)[0].rows == 0, "a slot out of range is skipped");
    }
    // ---- 3. random windows against the reference
    {
        std::mt19937_64 rng(20261124);
        const int slots = 3, layers = 4, max_t = 8;
        const int64_t cap = 2051, near = 4096;
        SelStats st(slots, layers, near, cap);
        Ref ref(slots, layers, near, cap);
        std::vector<int64_t> at(slots);
        for (int s = 0; s < slots; ++s) at[(size_t) s] = 2000 + 70000 * s;   // one slot starts below the width
        for (int w = 0; w < 120; ++w) {
            int rows[8];
            int64_t pos[8];
            int T = 0;
            for (int s = 0; s < slots && T < max_t; ++s) {
                if (rng() % 4 == 0) continue;                         // the slot is not in this window
                const int k = 1 + (int) (rng() % 2);
                for (int j = 0; j < k && T < max_t; ++j) { rows[T] = s; pos[T] = at[(size_t) s] + j; ++T; }
                at[(size_t) s] += 1 + (int64_t) (rng() % 2);          // one or two kept
                if (rng() % 40 == 0) at[(size_t) s] += 30000;         // a new request further on
            }
            if (T == 0) continue;
            std::vector<int32_t> sel((size_t) layers * max_t * cap, -1);
            for (int l = 0; l < layers; ++l)
                for (int t = 0; t < T; ++t) {
                    const std::vector<int32_t> p = pick(pos[t], cap, rng);
                    std::copy(p.begin(), p.end(), sel.begin() + ((size_t) l * max_t + t) * cap);
                }
            st.add_window(T, rows, pos, sel.data(), max_t);
            ref.window(T, rows, pos, sel.data(), max_t);
        }
        bool ok = true;
        for (int s = 0; s < slots; ++s) {
            const std::vector<SelCounts> got = st.take(s);
            for (int l = 0; l < layers; ++l) ok = ok && same(got[(size_t) l], ref.c[(size_t) (s * layers + l)]);
        }
        check(ok, "120 random windows, 3 slots, 4 layers: every counter equals the std::set reference");
    }
    // ---- 4. outputs unchanged: a mock decode whose tokens depend on the selections it reads
    {
        const auto decode = [](bool counters, uint64_t& hash, bool& untouched) {
            std::mt19937_64 rng(7);
            const int layers = 3, max_t = 2;
            const int64_t cap = 64;
            SelStats st(1, layers, 300, cap);
            std::vector<int32_t> sel((size_t) layers * max_t * cap);
            int64_t pos = 500;
            uint64_t h = 1469598103934665603ull, tok = 1;
            untouched = true;
            for (int w = 0; w < 300; ++w) {
                const int rows[2] = {0, 0};
                const int64_t at[2] = {pos, pos + 1};
                for (int l = 0; l < layers; ++l)   // the "selection": from the state (token) and the position
                    for (int t = 0; t < 2; ++t) {
                        std::mt19937_64 r(tok * 1000003ull + (uint64_t) (l * 7 + t));
                        const std::vector<int32_t> p = pick(at[t], cap, r);
                        std::copy(p.begin(), p.end(), sel.begin() + ((size_t) l * max_t + t) * cap);
                    }
                // the "attention": the next tokens from the ids read
                uint64_t acc = tok;
                for (const int32_t id : sel) acc = acc * 1099511628211ull + (uint64_t) id;
                const std::vector<int32_t> before = sel;
                if (counters) st.add_window(2, rows, at, sel.data(), max_t);
                untouched = untouched && std::memcmp(before.data(), sel.data(), sel.size() * sizeof(int32_t)) == 0;
                const int keep = 1 + (int) (acc % 2);
                for (int k = 0; k < keep; ++k) {
                    tok = (acc >> (8 * k)) % 248000;
                    h = (h ^ tok) * 1099511628211ull;
                }
                pos += keep;
                (void) rng;
            }
            hash = h;
        };
        uint64_t h_off = 0, h_on = 0;
        bool u_off = false, u_on = false;
        decode(false, h_off, u_off);
        decode(true, h_on, u_on);
        std::printf("  token hash off %016llx on %016llx\n", (unsigned long long) h_off, (unsigned long long) h_on);
        check(h_off == h_on, "the same token stream with the counters on and off");
        check(u_on, "the counters leave every selection buffer byte as it was");
    }
    // ---- 5. the lines
    {
        SelStats st(1, 2, 4096, 8);
        const int rows[1] = {0};
        const int64_t pos[1] = {100000};
        const int32_t sel[2 * 8] = {0, 1, 2, 3, 99997, 99998, 99999, 100000, 50000, 50001, 50002, 50003, 99997, 99998, 99999, 100000};
        st.add_window(1, rows, pos, sel, 1);
        const std::string s = SelStats::lines(0, st.take(0), 4096);
        check(s.find("sel_stats near=4096 rows=1 layers=2") != std::string::npos && s.find("far_share=75.00%") != std::string::npos,
              "the totals line");
        check(s.find("sel_stats_layers") != std::string::npos && s.find(" L0=4.0,4.0,4.0,4.0,0.0,0.0,0.0,4.0 ") != std::string::npos &&
                  s.find(" L1=8.0,0.0,0.0,4.0,0.0,0.0,4.0,0.0\n") != std::string::npos,
              "the layers line, whole");
        check(SelStats::lines(0, st.take(0), 4096).empty(), "nothing counted: no lines");
    }
    if (g_fail) {
        std::printf("sel_stats_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("sel_stats_test OK\n");
    return 0;
}

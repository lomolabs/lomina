#pragma once
// LAMINA_KV_SEL_STATS=1 (diagnostics only, default off; docs/KV_TIERS.md "Selection counters"): what the decode
// windows' QSA selections read, per slot and QSA layer, for sizing the K/V tiers.  Pure bookkeeping and formatting (no
// CUDA, no engine types), so tests/core/sel_stats_test.cpp runs it anywhere.  The engine copies each layer's
// selections (the ids the attention reads) out of the window graph into pinned host memory and hands them here after
// the window; nothing here feeds back into a kernel, a selection, a schedule or a residency.  Unset, the engine creates
// none of this and captures no copy.
//
// Per row of a window (a slot's token or draft at position p, its selection of w = min(p + 1, cap) ascending ids):
//   far          ids at or past `near` (LAMINA_KV_NEAR_CELLS; 0 without the tiers: every id)
//   pair         consecutive rows of one slot in one window: |S_a & S_b| over |S_b|, the same for the far ids
//   union        per window and slot: the far ids of the union of its rows over the sum over its rows (what one gather
//                of the window's far rows would move, against what the rows read now)
//   prev         the window's first row against the union of the slot's previous window (only when that window was
//                the one right before: its first position below this one's, its last at most one below): far ids hit
//   abs          absolute position: [0] ids below 4,096 (the early "sink" cells), then [1 + d] for decile d of id/(p+1)
//                of the others
//   cells        absolute position in cells: < 4K, < 16K, < 32K, < 64K, < 128K, >= 128K (what a near tier of N cells
//                would hold)
//   dist         distance p - id: < 1K, < 4K, < 16K, < 64K, >= 64K (what a ring of the newest W cells would hold)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace lamina::core {

constexpr int kSelAbs = 11, kSelDist = 5, kSelCells = 6;
constexpr int64_t kSelSink = 4096;
constexpr int64_t kSelDistEdges[kSelDist - 1] = {1024, 4096, 16384, 65536};
constexpr int64_t kSelCellEdges[kSelCells - 1] = {4096, 16384, 32768, 65536, 131072};

struct SelCounts {
    uint64_t rows = 0, sel = 0, far = 0;
    uint64_t pair_second = 0, pair_inter = 0, pair_far_second = 0, pair_far_inter = 0;
    uint64_t win_far_union = 0, win_far_sum = 0;
    uint64_t prev_windows = 0, prev_far = 0, prev_far_hit = 0;
    uint64_t abs[kSelAbs] = {}, dist[kSelDist] = {}, cells[kSelCells] = {};
    void add(const SelCounts& o) {
        rows += o.rows; sel += o.sel; far += o.far;
        pair_second += o.pair_second; pair_inter += o.pair_inter;
        pair_far_second += o.pair_far_second; pair_far_inter += o.pair_far_inter;
        win_far_union += o.win_far_union; win_far_sum += o.win_far_sum;
        prev_windows += o.prev_windows; prev_far += o.prev_far; prev_far_hit += o.prev_far_hit;
        for (int i = 0; i < kSelAbs; ++i) abs[i] += o.abs[i];
        for (int i = 0; i < kSelDist; ++i) dist[i] += o.dist[i];
        for (int i = 0; i < kSelCells; ++i) cells[i] += o.cells[i];
    }
};

/// |a & b| of two ascending id lists.
inline uint64_t sel_intersection(const int32_t* a, size_t na, const int32_t* b, size_t nb) {
    uint64_t n = 0;
    size_t i = 0, j = 0;
    while (i < na && j < nb) {
        if (a[i] < b[j]) ++i;
        else if (b[j] < a[i]) ++j;
        else { ++n; ++i; ++j; }
    }
    return n;
}

class SelStats {
public:
    SelStats(int slots, int layers, int64_t near, int64_t cap)
        : layers_(std::max(layers, 1)), near_(std::max<int64_t>(near, 0)), cap_(std::max<int64_t>(cap, 1)),
          counts_((size_t) std::max(slots, 1) * (size_t) layers_), prev_((size_t) std::max(slots, 1) * (size_t) layers_) {}

    int layers() const { return layers_; }
    int slots() const { return (int) (counts_.size() / (size_t) layers_); }
    int64_t near() const { return near_; }

    /// One window of T rows: row t of slot rows[t] at position pos[t] (a slot's rows contiguous, positions ascending);
    /// its selection of layer l at sel + ((size_t) l * stride_rows + t) * cap, min(pos[t] + 1, cap) ascending ids.  The
    /// inputs are only read.  A row of a slot out of range is skipped.
    void add_window(int T, const int* rows, const int64_t* pos, const int32_t* sel, int stride_rows) {
        std::vector<int32_t> u, tmp;
        for (int a = 0; a < T;) {
            int b = a + 1;
            while (b < T && rows[b] == rows[a]) ++b;
            const int slot = rows[a];
            if (slot >= 0 && slot < slots())
                for (int l = 0; l < layers_; ++l) run(slot, l, a, b, pos, sel + (size_t) l * (size_t) stride_rows * (size_t) cap_, u, tmp);
            a = b;
        }
    }
    /// The slot's counts per QSA layer since the last take, which clears them (the previous-window memory stays).
    std::vector<SelCounts> take(int slot) {
        std::vector<SelCounts> out;
        if (slot < 0 || slot >= slots()) return out;
        for (int l = 0; l < layers_; ++l) {
            SelCounts& c = counts_[(size_t) slot * (size_t) layers_ + (size_t) l];
            out.push_back(c);
            c = SelCounts{};
        }
        return out;
    }
    /// Two lines for a slot's request: the totals over the layers, then each layer's far ids per row, ids below 4,096
    /// and distance buckets per row (empty when nothing was counted).
    static std::string lines(int slot, const std::vector<SelCounts>& per_layer, int64_t near) {
        SelCounts t;
        for (const SelCounts& c : per_layer) t.add(c);
        if (t.rows == 0) return "";
        const auto pct = [](uint64_t a, uint64_t b) { return b ? 100.0 * (double) a / (double) b : 0.0; };
        const double rows = (double) t.rows / (double) std::max<size_t>(per_layer.size(), 1);   // rows (per layer)
        std::string s;
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "lamina batch: slot %d sel_stats near=%lld rows=%.0f layers=%zu sel_per_row=%.1f far_per_row=%.1f "
                      "far_share=%.2f%% pair_overlap=%.2f%% pair_far_overlap=%.2f%% win_far_union=%.2f%% "
                      "prev_windows=%llu prev_far_hit=%.2f%%",
                      slot, (long long) near, rows, per_layer.size(), (double) t.sel / rows, (double) t.far / rows,
                      pct(t.far, t.sel), pct(t.pair_inter, t.pair_second), pct(t.pair_far_inter, t.pair_far_second),
                      pct(t.win_far_union, t.win_far_sum), (unsigned long long) t.prev_windows,
                      pct(t.prev_far_hit, t.prev_far));
        s += buf;
        s += " abs=";
        for (int i = 0; i < kSelAbs; ++i) {
            std::snprintf(buf, sizeof buf, "%s%.2f", i ? "," : "", pct(t.abs[i], t.sel));
            s += buf;
        }
        s += " cells=";
        for (int i = 0; i < kSelCells; ++i) {
            std::snprintf(buf, sizeof buf, "%s%.2f", i ? "," : "", pct(t.cells[i], t.sel));
            s += buf;
        }
        s += " dist=";
        for (int i = 0; i < kSelDist; ++i) {
            std::snprintf(buf, sizeof buf, "%s%.2f", i ? "," : "", pct(t.dist[i], t.sel));
            s += buf;
        }
        s += "\n";
        std::snprintf(buf, sizeof buf,
                      "lamina batch: slot %d sel_stats_layers far,<4K,<32K,d<1K,d<4K,d<16K,d<64K,d>=64K per row:", slot);
        s += buf;
        for (size_t l = 0; l < per_layer.size(); ++l) {
            const SelCounts& c = per_layer[l];
            const double r = c.rows ? (double) c.rows : 1.0;
            std::snprintf(buf, sizeof buf, " L%zu=%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f", l, (double) c.far / r,
                          (double) c.cells[0] / r, (double) (c.cells[0] + c.cells[1] + c.cells[2]) / r,
                          (double) c.dist[0] / r, (double) c.dist[1] / r, (double) c.dist[2] / r, (double) c.dist[3] / r,
                          (double) c.dist[4] / r);
            s += buf;
        }
        s += "\n";
        return s;
    }

private:
    struct Prev {
        std::vector<int32_t> far_union;
        int64_t first = -1, last = -1;
    };
    int layers_;
    int64_t near_, cap_;
    std::vector<SelCounts> counts_;   // [slot][layer]
    std::vector<Prev> prev_;          // [slot][layer]: the last window's far union and positions

    // rows [a, b) of one slot, layer l (its selections at lsel + t * cap)
    void run(int slot, int l, int a, int b, const int64_t* pos, const int32_t* lsel, std::vector<int32_t>& u,
             std::vector<int32_t>& tmp) {
        SelCounts& c = counts_[(size_t) slot * (size_t) layers_ + (size_t) l];
        Prev& pv = prev_[(size_t) slot * (size_t) layers_ + (size_t) l];
        u.clear();
        uint64_t far_sum = 0;
        const int32_t* first_far = nullptr;
        size_t first_nfar = 0;
        for (int t = a; t < b; ++t) {
            const int64_t p = pos[t];
            const size_t w = (size_t) std::max<int64_t>(0, std::min<int64_t>(p + 1, cap_));
            const int32_t* s = lsel + (size_t) t * (size_t) cap_;
            const size_t f0 = (size_t) (std::lower_bound(s, s + w, (int32_t) std::min<int64_t>(near_, INT32_MAX)) - s);
            const int32_t* f = s + f0;
            const size_t nf = w - f0;
            ++c.rows;
            c.sel += w;
            c.far += nf;
            for (size_t k = 0; k < w; ++k) {
                const int64_t id = s[k];
                if (id < kSelSink) ++c.abs[0];
                else ++c.abs[1 + std::min<int64_t>(9, (10 * id) / (p + 1))];
                const int64_t d = p - id;
                int bkt = 0;
                while (bkt < kSelDist - 1 && d >= kSelDistEdges[bkt]) ++bkt;
                ++c.dist[bkt];
                int cb = 0;
                while (cb < kSelCells - 1 && id >= kSelCellEdges[cb]) ++cb;
                ++c.cells[cb];
            }
            if (t > a) {   // against the slot's row before it in this window
                const int32_t* sp = lsel + (size_t) (t - 1) * (size_t) cap_;
                const size_t wp = (size_t) std::max<int64_t>(0, std::min<int64_t>(pos[t - 1] + 1, cap_));
                const size_t fp0 = (size_t) (std::lower_bound(sp, sp + wp, (int32_t) std::min<int64_t>(near_, INT32_MAX)) - sp);
                c.pair_second += w;
                c.pair_inter += sel_intersection(sp, wp, s, w);
                c.pair_far_second += nf;
                c.pair_far_inter += sel_intersection(sp + fp0, wp - fp0, f, nf);
            } else {
                first_far = f;
                first_nfar = nf;
            }
            far_sum += nf;
            tmp.resize(u.size() + nf);
            tmp.resize((size_t) (std::set_union(u.begin(), u.end(), f, f + nf, tmp.begin()) - tmp.begin()));
            u.swap(tmp);
        }
        c.win_far_union += u.size();
        c.win_far_sum += far_sum;
        // the previous window of this slot, when it was the one right before this one
        const int64_t first = pos[a], last = pos[b - 1];
        if (pv.first >= 0 && pv.first < first && first <= pv.last + 1) {
            ++c.prev_windows;
            c.prev_far += first_nfar;
            c.prev_far_hit += sel_intersection(pv.far_union.data(), pv.far_union.size(), first_far, first_nfar);
        }
        pv.far_union = u;
        pv.first = first;
        pv.last = last;
    }
};

}  // namespace lamina::core

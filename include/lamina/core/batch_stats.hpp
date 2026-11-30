#pragma once
// LAMINA_BATCH_STATS=1 (diagnostics only, default off; docs/FLASH_BATCH.md "Batch window counters"): what the batch
// decode loop measures about its verify windows, grouped by the number of active slots, and what the verifier's graph
// cache did.  Pure bookkeeping and formatting (no CUDA, no engine types), so tests/core/batch_stats_test.cpp runs it
// anywhere.  Nothing here feeds back into scheduling, routing, residency or arithmetic: the engine only adds figures
// and prints the lines to stderr when a request ends.  Unset, the engine creates none of these objects.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace lamina::core {

/// Who computed a routed (layer, expert) pair of a verify window's ring (ExpertDispatch::stat_nt's first index).
enum BatchDev : int { kDevCpu = 0, kDevVram = 1, kDevTier = 2, kDevPcie = 3, kBatchDevs = 4 };
/// Entries-per-expert buckets: index e = the pair served e of the ring's rows (1..8; a ring has at most 8 rows and a
/// row routes an expert at most once, so 8 is exact).  Index 0 is unused.
constexpr int kNtBuckets = 9;

/// Per device, how many distinct (layer, expert) pairs served 1..8 entries.
struct EntryHist {
    int64_t n[kBatchDevs][kNtBuckets] = {};
    void add(int dev, int entries) {
        if (dev < 0 || dev >= kBatchDevs || entries < 1) return;
        ++n[dev][std::min(entries, kNtBuckets - 1)];
    }
    int64_t groups(int dev) const {
        int64_t s = 0;
        for (int e = 1; e < kNtBuckets; ++e) s += n[dev][e];
        return s;
    }
    int64_t entries(int dev) const {
        int64_t s = 0;
        for (int e = 1; e < kNtBuckets; ++e) s += (int64_t) e * n[dev][e];
        return s;
    }
    void accumulate(const EntryHist& o, int64_t sign = 1) {
        for (int d = 0; d < kBatchDevs; ++d)
            for (int e = 0; e < kNtBuckets; ++e) n[d][e] += sign * o.n[d][e];
    }
};

/// One window, as ops.decode measures it (pool figures are the window's deltas).
struct BatchWindow {
    int slots = 0, rows = 0, groups = 1, cut = 0;
    double window_ms = 0, pool_ms = 0, wait_ms = 0;
    int64_t rings = 0, cpu_experts = 0;
    EntryHist hist;
    double busy_ms = 0, spin_ms = 0, phase_ms = 0;   // the pool's threads inside their drains, down parts waiting, phases
    int threads = 0;                                 // draining threads (workers and the host)
    int64_t parts = 0, stolen = 0, bytes = 0;        // NUMA-split parts, those from the other node's queue, expert bytes
};

/// Sums over the windows of one active-slot count, and what ran between them.
struct BatchBucket {
    int64_t windows = 0, rows = 0, split = 0, rings = 0, cpu_experts = 0;
    double window_ms = 0, pool_ms = 0, wait_ms = 0;
    EntryHist hist;
    double busy_ms = 0, spin_ms = 0, thread_phase_ms = 0;
    int64_t parts = 0, stolen = 0, bytes = 0;
    double gap_ms = 0, commit_ms = 0, draft_ms = 0;
    int64_t gaps = 0, commits = 0, drafts = 0;
};

class BatchStats {
public:
    static constexpr int kMaxSlots = 8;
    void add_window(const BatchWindow& w) {
        BatchBucket& b = at(w.slots);
        ++b.windows;
        b.rows += w.rows;
        b.split += w.groups == 2 ? 1 : 0;
        b.rings += w.rings;
        b.cpu_experts += w.cpu_experts;
        b.window_ms += w.window_ms;
        b.pool_ms += w.pool_ms;
        b.wait_ms += w.wait_ms;
        b.hist.accumulate(w.hist);
        b.busy_ms += w.busy_ms;
        b.spin_ms += w.spin_ms;
        b.thread_phase_ms += w.phase_ms * (double) w.threads;
        b.parts += w.parts;
        b.stolen += w.stolen;
        b.bytes += w.bytes;
        auto& l = layouts_[{w.slots, w.rows, w.groups == 2 ? w.cut : w.rows}];
        ++l.first;
        l.second += w.window_ms;
    }
    /// The host time from one window's end to the next one's start (its commit, the drafts, the scheduler), counted only
    /// when no prompt chunk ran in between; `slots` is the earlier window's active-slot count.  The drafts' time
    /// (add_draft) is taken over the same gaps; the line gives both per counted gap, the commit per commit.
    void add_gap(int slots, double ms) { BatchBucket& b = at(slots); b.gap_ms += ms; ++b.gaps; }
    void add_commit(int slots, double ms) { BatchBucket& b = at(slots); b.commit_ms += ms; ++b.commits; }
    void add_draft(int slots, double ms) { BatchBucket& b = at(slots); b.draft_ms += ms; ++b.drafts; }
    /// The figures since the last call (then cleared), one line per active-slot count that ran a window and one line
    /// of the most frequent layouts.  "" when no window ran.
    std::string take_lines() {
        std::string out;
        ++seq_;
        for (int s = 1; s <= kMaxSlots; ++s) {
            const BatchBucket& b = b_[s];
            if (b.windows == 0) continue;
            out += bucket_line(s, b);
        }
        if (!layouts_.empty()) {
            std::vector<std::pair<int64_t, std::array<int, 3>>> order;
            for (const auto& [k, v] : layouts_) order.push_back({v.first, k});
            std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            char head[64];
            std::snprintf(head, sizeof head, "lamina batch stats #%lld layouts:", (long long) seq_);
            out += head;
            const size_t shown = std::min<size_t>(order.size(), kShownLayouts);
            for (size_t i = 0; i < shown; ++i) {
                const auto& k = order[i].second;
                const auto& v = layouts_[k];
                char item[96];
                std::snprintf(item, sizeof item, " s%d T%d cut%d n=%lld %.2fms%s", k[0], k[1], k[2], (long long) v.first,
                              v.second / (double) v.first, i + 1 < shown ? ";" : "");
                out += item;
            }
            if (order.size() > shown) {
                char more[48];
                std::snprintf(more, sizeof more, " (+%zu more)", order.size() - shown);
                out += more;
            }
            out += "\n";
        }
        for (BatchBucket& b : b_) b = BatchBucket{};
        layouts_.clear();
        return out;
    }
    const BatchBucket& bucket(int slots) const { return b_[std::clamp(slots, 0, kMaxSlots)]; }
    int64_t seq() const { return seq_; }   // the number of take_lines calls so far

private:
    static constexpr size_t kShownLayouts = 12;
    BatchBucket& at(int slots) { return b_[std::clamp(slots, 0, kMaxSlots)]; }
    static std::string hist_text(const EntryHist& h, int dev) {
        std::string t;
        for (int e = 1; e < kNtBuckets; ++e) {
            char x[24];
            std::snprintf(x, sizeof x, "%s%lld", e == 1 ? "" : "/", (long long) h.n[dev][e]);
            t += x;
        }
        return t;
    }
    std::string bucket_line(int s, const BatchBucket& b) const {
        const double w = (double) b.windows;
        auto per = [](double a, double n) { return n > 0 ? a / n : 0.0; };
        char line[1024];
        std::snprintf(line, sizeof line,
            "lamina batch stats #%lld s=%d: windows=%lld rows/w=%.2f split=%.1f%% window=%.3f pool=%.3f wait=%.3f "
            "other=%.3f ms/w | gap=%.3f ms (%lld) commit=%.3f draft=%.3f ms/w | rings/w=%.1f cpu_experts/w=%.1f "
            "cpu_entries/expert=%.3f cpu_nt=%s | vram_groups/w=%.1f vram_entries/group=%.3f vram_nt=%s | "
            "tier_groups/w=%.1f tier_entries/group=%.3f tier_nt=%s | pcie_groups/w=%.1f | pool busy=%.1f%% "
            "spin=%.3f ms/w steal=%.1f%% %.1f GB/s (%.2f GB/s per busy thread)\n",
            (long long) seq_, s, (long long) b.windows, per((double) b.rows, w), 100.0 * per((double) b.split, w),
            per(b.window_ms, w), per(b.pool_ms, w), per(b.wait_ms, w), per(b.window_ms - b.pool_ms - b.wait_ms, w),
            per(b.gap_ms, (double) b.gaps), (long long) b.gaps, per(b.commit_ms, (double) b.commits),
            per(b.draft_ms, (double) b.gaps),
            per((double) b.rings, w), per((double) b.cpu_experts, w),
            per((double) b.hist.entries(kDevCpu), (double) b.hist.groups(kDevCpu)), hist_text(b.hist, kDevCpu).c_str(),
            per((double) b.hist.groups(kDevVram), w),
            per((double) b.hist.entries(kDevVram), (double) b.hist.groups(kDevVram)), hist_text(b.hist, kDevVram).c_str(),
            per((double) b.hist.groups(kDevTier), w),
            per((double) b.hist.entries(kDevTier), (double) b.hist.groups(kDevTier)), hist_text(b.hist, kDevTier).c_str(),
            per((double) b.hist.groups(kDevPcie), w), 100.0 * per(b.busy_ms, b.thread_phase_ms),
            per(b.spin_ms, w), 100.0 * per((double) b.stolen, (double) b.parts),
            per((double) b.bytes / 1e6, b.pool_ms),    // bytes per ms of pool time = GB/s
            per((double) b.bytes / 1e6, b.busy_ms));   // ... per ms a thread spent draining
        return line;
    }
    BatchBucket b_[kMaxSlots + 1];
    std::map<std::array<int, 3>, std::pair<int64_t, double>> layouts_;   // (slots, rows, cut) -> windows, window ms
    int64_t seq_ = 0;
};

/// When a window's host time before it counts as a decode gap (BatchStats::add_gap: the last window's commit, drafts,
/// the scheduler, this window's set-up): a window ended before it, no prompt work ran since (`prompt()`: a prompt chunk
/// started, or one goes on after a window inside it, LAMINA_PREFILL_YIELD_MS), and it is shorter than kIdleMs (a
/// longer one is a pause between requests).  `slots()`: the last window's active-slot count, which the gap, its drafts
/// and the commit after a window are filed under.
class BatchGapClock {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr double kIdleMs = 50.0;
    void prompt() { prompt_ = true; }
    /// at a window's start: the gap since the last window's end in ms when it counts, else -1
    double gap_ms(Clock::time_point start) const {
        if (prompt_ || end_ == Clock::time_point{}) return -1.0;
        const double ms = std::chrono::duration<double, std::milli>(start - end_).count();
        return ms < kIdleMs ? ms : -1.0;
    }
    /// a window of `slots` active slots ended at `end`
    void ended(Clock::time_point end, int slots) { end_ = end; slots_ = slots; prompt_ = false; }
    int slots() const { return slots_; }

private:
    Clock::time_point end_{};
    int slots_ = 0;
    bool prompt_ = true;
};

/// The verifier's slot-layout graph cache (Verifier::run_slot_rows, 24 entries), as LAMINA_BATCH_STATS sees it.
struct GraphLog {
    int64_t windows = 0;      // batch windows run
    int64_t misses = 0;       // ... whose layout the cache did not hold (each one captures a graph)
    int64_t recaptures = 0;   // ... of those, layouts the cache had held before (evicted since)
    int64_t evictions = 0;
    int64_t captures = 0;     // every capture (batch layouts and the single-stream graphs)
    double capture_ms = 0;    // capture, instantiate, upload and the sync after it
    int64_t free_min_mib = -1;   // the least free VRAM right after a capture, MiB (-1: none yet)
    std::set<std::vector<int>> seen;
    /// a batch window with layout `key` is about to run; `cached`: the cache holds its graph
    void will_run(const std::vector<int>& key, bool cached) {
        ++windows;
        if (!cached) {
            ++misses;
            if (seen.count(key) != 0) ++recaptures;
        }
        seen.insert(key);
    }
    void captured(double ms, int64_t free_mib) {
        ++captures;
        capture_ms += ms;
        if (free_mib >= 0 && (free_min_mib < 0 || free_mib < free_min_mib)) free_min_mib = free_mib;
    }
    std::string line(int64_t seq, size_t live) const {
        char out[320];
        std::snprintf(out, sizeof out,
                      "lamina batch stats #%lld graphs: windows=%lld misses=%lld recaptures=%lld evictions=%lld "
                      "captures=%lld capture=%.1f ms each live=%zu layouts_seen=%zu free_min_after_capture=%lld MiB\n",
                      (long long) seq, (long long) windows, (long long) misses, (long long) recaptures,
                      (long long) evictions, (long long) captures, captures > 0 ? capture_ms / (double) captures : 0.0,
                      live, seen.size(), (long long) free_min_mib);
        return out;
    }
};

}  // namespace lamina::core

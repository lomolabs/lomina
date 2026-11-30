// tests/core/batch_stats_test.cpp - LAMINA_BATCH_STATS's bookkeeping (core/batch_stats.hpp), CPU only: the buckets
// by active-slot count, the entries-per-expert histograms, the layout table, the graph-cache log, and that every
// printed line is whole (no truncation).  The engine side (generate.cpp, verify.cpp, expert_source.cpp, pool.cpp) only
// adds figures to these; that wiring is checked on the GPU host (docs/FLASH_BATCH.md "Batch window counters").
#include "lamina/core/batch_rows.hpp"
#include "lamina/core/batch_stats.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using lamina::core::BatchStats;
using lamina::core::BatchWindow;
using lamina::core::EntryHist;
using lamina::core::GraphLog;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

bool has(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

// every line ends with its last field and a newline (snprintf did not cut it)
bool whole_lines(const std::string& s) {
    size_t at = 0;
    while (at < s.size()) {
        const size_t nl = s.find('\n', at);
        if (nl == std::string::npos) return false;
        const std::string line = s.substr(at, nl - at);
        if (line.rfind("lamina batch stats #", 0) != 0) return false;
        if (line.find(" s=") != std::string::npos && line.size() < 4) return false;
        if (line.find(" s=") != std::string::npos && line.compare(line.size() - 12, 12, "busy thread)") != 0) return false;
        at = nl + 1;
    }
    return true;
}

BatchWindow window4(double ms) {
    BatchWindow w;
    w.slots = 4;
    w.rows = 8;
    w.groups = 2;
    w.cut = 4;
    w.window_ms = ms;
    w.pool_ms = 40.0;
    w.wait_ms = 4.0;
    w.rings = 96;
    w.cpu_experts = 800;
    // 800 CPU pairs: 720 served one row, 80 two rows -> 880 entries; 300 VRAM pairs, 100 of them two rows
    for (int i = 0; i < 720; ++i) w.hist.add(lamina::core::kDevCpu, 1);
    for (int i = 0; i < 80; ++i) w.hist.add(lamina::core::kDevCpu, 2);
    for (int i = 0; i < 200; ++i) w.hist.add(lamina::core::kDevVram, 1);
    for (int i = 0; i < 100; ++i) w.hist.add(lamina::core::kDevVram, 2);
    w.hist.add(lamina::core::kDevTier, 3);
    w.busy_ms = 0.75 * 40.0 * 16;
    w.spin_ms = 0.2;
    w.phase_ms = 40.0;
    w.threads = 16;
    w.parts = 1000;
    w.stolen = 100;
    w.bytes = (int64_t) 800 * 4428800;
    return w;
}

}  // namespace

int main() {
    std::printf("batch_stats_test\n");
    {
        EntryHist h;
        h.add(0, 1);
        h.add(0, 2);
        h.add(0, 12);   // past 8: the last bucket
        h.add(1, 0);    // no entries: ignored
        h.add(7, 1);    // no such device: ignored
        check(h.groups(0) == 3 && h.entries(0) == 1 + 2 + 8 && h.groups(1) == 0, "entries-per-expert buckets");
        EntryHist d = h;
        d.accumulate(h, -1);
        check(d.groups(0) == 0 && d.entries(0) == 0, "a histogram's difference");
    }
    {
        BatchStats st;
        check(st.take_lines().empty(), "no window: no lines");
        st.add_window(window4(46.0));
        st.add_window(window4(48.0));
        BatchWindow w2;
        w2.slots = 2;
        w2.rows = 4;
        w2.groups = 2;
        w2.cut = 2;
        w2.window_ms = 31.0;
        w2.pool_ms = 25.0;
        w2.wait_ms = 4.5;
        st.add_window(w2);
        st.add_gap(4, 4.0);
        st.add_gap(4, 6.0);
        st.add_commit(4, 1.0);
        st.add_commit(4, 1.0);
        st.add_draft(4, 0.5);   // per slot: four drafts in each of the two windows
        for (int i = 0; i < 7; ++i) st.add_draft(4, 0.5);
        const lamina::core::BatchBucket& b = st.bucket(4);
        check(b.windows == 2 && b.rows == 16 && b.split == 2 && b.rings == 192 && b.cpu_experts == 1600,
              "the four-slot bucket's sums");
        check(b.hist.groups(lamina::core::kDevCpu) == 1600 && b.hist.entries(lamina::core::kDevCpu) == 1760,
              "the four-slot bucket's CPU histogram");
        const std::string s = st.take_lines();
        std::printf("%s", s.c_str());
        check(has(s, "s=4: windows=2 rows/w=8.00 split=100.0% window=47.000 pool=40.000 wait=4.000 other=3.000 ms/w"),
              "the four-slot line's window split");
        check(has(s, "gap=5.000 ms (2) commit=1.000 draft=2.000 ms/w"), "the four-slot line's gaps, commits and drafts");
        check(has(s, "cpu_experts/w=800.0 cpu_entries/expert=1.100 cpu_nt=1440/160/0/0/0/0/0/0"),
              "rows per CPU expert (histogram totals over the bucket)");
        check(has(s, "vram_groups/w=300.0 vram_entries/group=1.333 vram_nt=400/200/0/0/0/0/0/0"),
              "entries per GPU expert");
        check(has(s, "tier_groups/w=1.0 tier_entries/group=3.000"), "the GPU tier's entries");
        check(has(s, "pool busy=75.0% spin=0.200 ms/w steal=10.0% 88.6 GB/s (7.38 GB/s per busy thread)"), "the pool's utilisation and rate");
        check(has(s, "s=2: windows=1 rows/w=4.00"), "the two-slot line");
        check(has(s, "layouts: s4 T8 cut4 n=2 47.00ms; s2 T4 cut2 n=1 31.00ms"), "the layout table, most frequent first");
        check(whole_lines(s), "every line whole");
        check(st.take_lines().empty() && st.bucket(4).windows == 0, "taken lines clear the figures");
        check(st.seq() == 3, "a sequence number per take");
    }
    {   // the cut each 3- and 4-slot layout gets (LAMINA_BATCH_SPLIT_MULTI=1) keys the layout table as the engine does
        BatchStats st;
        int layouts = 0;
        for (int mask = 1; mask < 16; ++mask) {
            std::vector<int> ids;
            for (int b = 0; b < 4; ++b)
                if (mask >> b & 1) ids.push_back(b);
            if (ids.size() < 3) continue;
            for (int rm = 0; rm < (1 << ids.size()); ++rm) {
                std::vector<int> slots;
                for (size_t i = 0; i < ids.size(); ++i)
                    for (int k = 0; k < ((rm >> i & 1) ? 2 : 1); ++k) slots.push_back(ids[i]);
                BatchWindow w;
                w.slots = (int) ids.size();
                w.rows = (int) slots.size();
                w.groups = lamina::core::batch_split_groups(slots.data(), w.rows, true, true, &w.cut);
                w.window_ms = 1.0;
                st.add_window(w);
                ++layouts;
            }
        }
        const std::string s = st.take_lines();
        check(layouts == 48 && has(s, "s=4: windows=16") && has(s, "s=3: windows=32") && has(s, "(+"),
              "every 3-4-slot layout of one or two rows a slot");
        check(whole_lines(s), "every line whole (many layouts)");
    }
    {
        GraphLog g;
        const std::vector<int> a = {0, 0, 1, 1, 2, 2, 3, 3}, b = {0, 0, 1, 1, 2, 2}, c = {1, 1, 2, 2, 3, 3};
        g.will_run(a, false);   // first time: captured
        g.will_run(a, true);
        g.will_run(b, false);
        g.will_run(c, false);
        ++g.evictions;          // the cache let `a` go
        g.will_run(a, false);   // captured again
        g.captured(30.0, 1500);
        g.captured(40.0, 1400);
        check(g.windows == 5 && g.misses == 4 && g.recaptures == 1 && g.seen.size() == 3, "misses and re-captures");
        const std::string l = g.line(7, 24);
        std::printf("%s", l.c_str());
        check(has(l, "#7 graphs: windows=5 misses=4 recaptures=1 evictions=1 captures=2 capture=35.0 ms each live=24 "
                     "layouts_seen=3 free_min_after_capture=1400 MiB"), "the graph line");
    }
    std::printf("batch_stats_test: %s\n", g_fail == 0 ? "OK" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
